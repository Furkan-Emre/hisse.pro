"""Interactive Telegram market assistant with webhook and long-polling modes."""

from __future__ import annotations

import json
import hmac
import logging
import os
import queue
import re
import secrets
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from urllib.parse import urlparse

import requests
from flask import Flask, jsonify, request

from market_engine import (
    COMMODITY_FOREX_ASSETS,
    analyze_asset,
    has_market_asset_intent,
    resolve_asset,
    scan_market,
)

LOGGER = logging.getLogger("telegram_asistan")
API_BASE = "https://api.telegram.org/bot{token}/{method}"
DISCLAIMER = "Tahminler deneysel analizdir; yatırım tavsiyesi veya getiri garantisi değildir."
MARKETS = {
    "kripto": "Kripto",
    "bist": "BIST",
    "abd": "ABD",
    "emtia": "Emtia/Döviz",
}
PERIODS = {"5m": "5m", "15m": "15m", "1h": "1h"}
DEFAULT_PREFERENCES = {
    "participation": True,
    "markets": ["kripto", "bist", "abd", "emtia"],
    "interval": "15m",
}

app = Flask(__name__)
_updates: queue.Queue[dict[str, Any]] = queue.Queue()
_preferences: dict[str, dict[str, Any]] = {}
_seen_updates: set[int] = set()
_seen_order: deque[int] = deque()
_seen_lock = threading.Lock()
_preferences_lock = threading.Lock()
_update_workers = ThreadPoolExecutor(max_workers=2, thread_name_prefix="telegram-request")
_WEBHOOK_SECRET = os.getenv("WEBHOOK_SECRET", "").strip() or secrets.token_urlsafe(32)


def _token() -> str:
    return os.getenv("TG_TOKEN", "").strip()


def _telegram_api(method: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    token = _token()
    if not token:
        raise RuntimeError("TG_TOKEN ortam değişkeni tanımlı değil.")
    try:
        response = requests.post(
            API_BASE.format(token=token, method=method),
            json=payload or {},
            timeout=40 if method == "getUpdates" else 20,
        )
        response.raise_for_status()
        result = response.json()
    except requests.RequestException:
        LOGGER.error("Telegram API request failed (%s).", method)
        raise RuntimeError(f"Telegram API request failed ({method}).") from None
    if not isinstance(result, dict) or not result.get("ok"):
        description = result.get("description", "Telegram API isteği reddedildi.") if isinstance(result, dict) else "Geçersiz Telegram API yanıtı."
        raise RuntimeError(f"{method}: {description}")
    return result


def _send_message(
    chat_id: int | str,
    text: str,
    reply_markup: dict[str, Any] | None = None,
) -> None:
    payload: dict[str, Any] = {"chat_id": chat_id, "text": text}
    if reply_markup:
        payload["reply_markup"] = reply_markup
    _telegram_api("sendMessage", payload)


def _answer_callback(callback_id: str, text: str = "") -> None:
    _telegram_api("answerCallbackQuery", {"callback_query_id": callback_id, "text": text})


def _preferences_for(user_id: int | str) -> dict[str, Any]:
    key = str(user_id)
    with _preferences_lock:
        if key not in _preferences:
            _preferences[key] = {
                "participation": DEFAULT_PREFERENCES["participation"],
                "markets": list(DEFAULT_PREFERENCES["markets"]),
                "interval": DEFAULT_PREFERENCES["interval"],
            }
        return _preferences[key]


def _market_label(preferences: dict[str, Any]) -> str:
    return ", ".join(MARKETS[key] for key in preferences["markets"]) or "Seçilmedi"


def _menu_keyboard() -> dict[str, Any]:
    return {
        "inline_keyboard": [
            [{"text": "🚀 Hemen Fırsat Tara", "callback_data": "scan"}],
            [{"text": "🥇 Altın / Gümüş / Döviz", "callback_data": "commodities"}],
            [{"text": "🕌 Katılım Modu: AÇIK/KAPALI", "callback_data": "participation"}],
            [{"text": "⚙️ Piyasa & Periyot Ayarla", "callback_data": "settings"}],
            [{"text": "❓ Nasıl Sorarım?", "callback_data": "help"}],
        ]
    }


def _settings_keyboard(preferences: dict[str, Any]) -> dict[str, Any]:
    rows = []
    market_row = []
    for key, label in MARKETS.items():
        marker = "✅" if key in preferences["markets"] else "▫️"
        market_row.append({"text": f"{marker} {label}", "callback_data": f"market:{key}"})
        if len(market_row) == 2:
            rows.append(market_row)
            market_row = []
    if market_row:
        rows.append(market_row)
    rows.append(
        [
            {
                "text": f"{'✅' if preferences['interval'] == period else '▫️'} {period}",
                "callback_data": f"interval:{period}",
            }
            for period in PERIODS
        ]
    )
    rows.append([{"text": "⬅️ Menü", "callback_data": "menu"}])
    return {"inline_keyboard": rows}


def _welcome(user_id: int | str) -> str:
    preferences = _preferences_for(user_id)
    katilim = "Açık" if preferences["participation"] else "Kapalı"
    return (
        "Merhaba! Ben hisse.pro piyasa asistanıyım. 📊\n"
        f"Seçili piyasalar: {_market_label(preferences)}\n"
        f"Periyot: {preferences['interval']} | Katılım filtresi: {katilim}\n\n"
        "Bir varlığı doğal dille sorabilir veya aşağıdaki menüyü kullanabilirsin."
    )


def _help_text() -> str:
    return (
        "Şöyle sorabilirsin:\n"
        "• /bak THYAO - BIST hissesi\n"
        "• /bak NVDA - ABD hissesi\n"
        "• /bak BTC veya /bak AVAXUSDT - kripto\n"
        "• /bak gram altın, gümüş, petrol, dolar, eurusd\n"
        "• /tara kripto | bist | abd | emtia | hepsi\n\n"
        "Komutsuz da yazabilirsin: “THYAO nasıl?”, “gram altın ne durumda?” "
        "veya “bana fırlayacak coin bul”.\n\n"
        "Piyasa listeleri ve katılım filtresi aday taramasıdır; resmi uygunluk teyidi değildir."
    )


def _normalize_chat_text(text: str) -> str:
    translation = str.maketrans(
        {"ı": "i", "İ": "i", "ğ": "g", "Ğ": "g", "ü": "u", "Ü": "u",
         "ş": "s", "Ş": "s", "ö": "o", "Ö": "o", "ç": "c", "Ç": "c"}
    )
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9? ]+", " ", text.translate(translation).casefold())).strip()


_SMALLTALK_MESSAGES = {
    "naber", "ne haber", "selam", "merhaba", "nasilsin", "gunaydin",
    "iyi gunler", "iyi aksamlar", "iyi geceler", "tesekkurler",
    "tesekkur ederim", "sagol", "sag ol", "saol", "eyvallah",
    "kimsin", "sen kimsin", "ne yapabilirsin", "ne ise yariyorsun",
    "yardim", "help", "hello", "hi", "hey", "thanks", "good morning",
    "good evening", "what can you do", "ok", "okay", "evet", "hayir",
    "harika", "super", "mukemmel", "anladim", "naber nasilsin",
    "ne dusunuyorsun",
}
_SMALLTALK_WORDS = {
    word for phrase in _SMALLTALK_MESSAGES for word in phrase.split()
} | {"kardesim", "cok", "ya"}
_CHAT_FILLER_WORDS = {
    "a", "acaba", "and", "bana", "ben", "bir", "bugun", "can", "canim",
    "de", "da", "dersin", "eder", "ederim", "ediyorsun", "gecer", "gibi",
    "demek", "how", "i", "icin", "ile", "is", "it", "iyi", "konusunda",
    "mi", "misin", "misiniz", "mu", "musun", "my", "nasilsin", "ne", "neden",
    "nedir", "neydi", "nasil", "hangi", "hisseyi", "alayim", "almaliyim",
    "olur", "onerirsin", "please", "secilir", "sen", "sence", "simdi", "su",
    "thanks", "the", "today", "what", "you", "yapilir", "yapiyor", "et",
    "eder", "calisir", "isler", "duser", "yukselir", "dusunuyorsun", "bu",
}
_GENERAL_CHAT_TOPICS = {
    "hava", "weather", "hayat", "life", "matematik", "tarih", "history",
    "ekonomi", "economy", "finans", "finance", "borsa", "piyasa", "piyasalar",
    "market", "markets", "stock", "stocks", "hisse", "hissesi", "hisseler",
    "coin", "kripto", "yatirim", "investment", "investing",
    "dunya", "universe", "yardim", "help", "yapay", "zeka",
}


def _is_smalltalk_or_general_question(text: str) -> bool:
    normalized = _normalize_chat_text(text)
    plain_text = normalized.replace("?", "").strip()
    if plain_text in _SMALLTALK_MESSAGES:
        return True
    if has_market_asset_intent(text):
        return False

    words = plain_text.split()
    if words and all(word in _SMALLTALK_WORDS for word in words):
        return True
    meaningful = [
        word for word in words
        if word not in _CHAT_FILLER_WORDS and word not in _GENERAL_CHAT_TOPICS
    ]
    if not meaningful:
        return True
    if "?" in normalized:
        if len(meaningful) == 1 and meaningful[0] not in _GENERAL_CHAT_TOPICS:
            return False
        return True
    return len(words) >= 4


def _built_in_chat_reply() -> str:
    return (
        "Merhaba! Ben hisse.pro piyasa asistanıyım. 😊\n"
        "Şunları sorabilirsin:\n"
        "• “THYAO nasıl?” veya “NVDA analizi”\n"
        "• “Bitcoin ne durumda?” veya “bana fırsat tara”\n"
        "• “Gram altın”, “dolar” ya da “gümüş”"
    )


def _format_price(value: float) -> str:
    return f"{value:,.6g}"


def _format_analysis(
    result: dict[str, Any],
    participation_mode: bool = False,
) -> str:
    vwap = _format_price(result["vwap"]) if result["vwap"] is not None else "Veri yok"
    squeeze = "Evet 🚀" if result["bb_squeeze"] else "Hayır"
    footer = DISCLAIMER
    if participation_mode:
        footer += "\nKatılım listeleri aday taramasıdır; resmi/bağlayıcı uygunluk teyidi değildir."
    if result.get("participation_warning"):
        footer += "\n⚠️ Not: Bu varlık Katılım aday listesinde bulunmamaktadır."
    return (
        f"📊 {result['display_name']} ({result['market']})\n"
        f"💵 Fiyat: {_format_price(result['price'])} | 24s: {result['change_24h_pct']:+.2f}%\n"
        f"🤖 AI yükseliş olasılığı: {result['ai_probability']:.1f}% | Fırsat skoru: {result['score']}/100\n"
        f"📈 EMA9/21: {_format_price(result['ema9'])} / {_format_price(result['ema21'])} | "
        f"RSI(14): {result['rsi']:.1f} | MACD: {_format_price(result['macd'])}\n"
        f"⚖️ VWAP: {vwap} | Hacim/MA20: {result['volume_ratio']:.2f}x | "
        f"BB sıkışması: {squeeze}\n"
        f"🛟 Destek: {_format_price(result['support'])} | Direnç: {_format_price(result['resistance'])}\n"
        f"🎯 TP: {_format_price(result['take_profit'])} | SL: {_format_price(result['stop_loss'])}\n"
        f"Sinyal: {result['signal']}\n\n{footer}"
    )


def _format_scan(results: list[dict[str, Any]], errors: list[str], title: str) -> str:
    if not results:
        return f"{title}\n\nŞu an raporlanabilir canlı fırsat bulunamadı. " + (
            f"{len(errors)} varlıkta veri alınamadı." if errors else "Daha sonra tekrar deneyebilirsin."
        )
    lines = [f"🚀 {title} | İlk {min(5, len(results))} fırsat"]
    for index, result in enumerate(results[:5], start=1):
        lines.extend(
            [
                "",
                f"{index}. {result['display_name']} ({result['market']}) {result['signal']}",
                f"Fiyat {_format_price(result['price'])} | 24s {result['change_24h_pct']:+.2f}% | Skor {result['score']}/100",
                f"AI {result['ai_probability']:.1f}% | Hacim {result['volume_ratio']:.2f}x | "
                f"TP {_format_price(result['take_profit'])} | SL {_format_price(result['stop_loss'])}",
            ]
        )
    if errors:
        lines.append(f"\nNot: {len(errors)} varlıkta veri alınamadı.")
    lines.extend(["", DISCLAIMER])
    return "\n".join(lines)


def _built_in_financial_reply(question: str, market_context: str) -> str:
    """Provide a useful Turkish response when the optional Gemini service is unavailable."""
    try:
        context = json.loads(market_context) if market_context else None
        if isinstance(context, dict) and {
            "display_name", "market", "price", "symbol", "score", "ai_probability",
            "change_24h_pct", "ema9", "ema21", "rsi", "macd", "vwap",
            "volume_ratio", "bb_squeeze", "support", "resistance",
            "take_profit", "stop_loss", "signal",
        } <= context.keys():
            return _format_analysis(context)
        if isinstance(context, list) and context:
            results = [
                result for result in context
                if isinstance(result, dict) and {
                    "display_name", "market", "price", "symbol", "score",
                    "ai_probability", "change_24h_pct", "volume_ratio",
                    "take_profit", "stop_loss", "signal",
                } <= result.keys()
            ]
            if results:
                return _format_scan(results, [], "Canlı piyasa özeti")
    except Exception:
        LOGGER.exception("Built-in financial response could not format market context.")
    return (
        "Şu anda gelişmiş sohbet modeline erişemiyorum. Finansal değerlendirmede "
        "güncel fiyatı, işlem hacmini, trendi ve risk seviyesini birlikte kontrol et; "
        "tek bir göstergeye dayanarak karar verme. Belirli bir varlığın canlı teknik "
        f"analizi için sembolünü yazabilirsin. (Sorun: {question[:120]})\n\n{DISCLAIMER}"
    )


def _gemini_reply(question: str, market_context: str) -> str | None:
    if not os.getenv("GEMINI_API_KEY", "").strip():
        return None
    try:
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        from google import genai

        client = genai.Client(api_key=api_key)
        model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
        prompt = (
            "Sen samimi, doğal Türkçe konuşan ve temkinli bir piyasa bilgi asistanısın. "
            "Selamlaşma ve genel sohbette sıcak, doğrudan yanıt ver. "
            "Yalnızca aşağıdaki canlı piyasa bağlamındaki sayıları veri olarak kullan; "
            "olmayan fiyatı, haberi veya kesinliği uydurma. Kişiye al/sat talimatı verme, "
            "belirsizlikleri ve bunun yatırım tavsiyesi olmadığını kısaca belirt.\n\n"
            f"Kullanıcı mesajı: {question}\n\n"
            f"Canlı piyasa bağlamı:\n{market_context or 'Bu soru için canlı varlık verisi alınmadı.'}"
        )
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config={"max_output_tokens": 450},
        )
        text = (response.text or "").strip()
        if text and "yatırım tavsiyesi" not in text.casefold() and "yatirim tavsiyesi" not in text.casefold():
            text = f"{text}\n\n{DISCLAIMER}"
        return text or None
    except Exception:
        LOGGER.exception("Optional Gemini response generation failed.")
        return _built_in_financial_reply(question, market_context)


def _analyze_message(text: str, preferences: dict[str, Any]) -> tuple[str, str]:
    api_key = os.getenv("TWELVE_DATA_API_KEY")
    try:
        result = analyze_asset(
            text,
            interval=preferences["interval"],
            participation_mode=preferences["participation"],
            twelve_data_api_key=api_key,
        )
    except Exception as error:
        LOGGER.info("Could not analyze user query: %s", error)
        return (
            f"Varlık analizi tamamlanamadı: {error}\n"
            "Örnek: /bak THYAO, /bak NVDA, /bak BTC veya /bak gram altın.",
            "",
        )
    return _format_analysis(result, preferences["participation"]), json.dumps(
        {key: value for key, value in result.items() if key != "last_candle"},
        ensure_ascii=False,
        default=str,
    )


def _run_scan(
    requested_markets: list[str],
    preferences: dict[str, Any],
    title: str,
) -> tuple[str, str]:
    if not requested_markets:
        return "Önce ⚙️ Piyasa & Periyot Ayarla menüsünden en az bir piyasa seç.", ""
    try:
        results, errors = scan_market(
            requested_markets,
            interval=preferences["interval"],
            participation_mode=preferences["participation"],
            twelve_data_api_key=os.getenv("TWELVE_DATA_API_KEY"),
        )
    except Exception:
        LOGGER.exception("Market scan could not be completed.")
        return "Tarama şu anda tamamlanamadı. Biraz sonra tekrar deneyebilirsin.", ""
    message = _format_scan(results, errors, title)
    context = json.dumps(results[:5], ensure_ascii=False, default=str)
    return message, context


def _selected_markets(preferences: dict[str, Any]) -> list[str]:
    return [MARKETS[key] for key in preferences["markets"]]


def _markets_from_command(argument: str, preferences: dict[str, Any]) -> list[str]:
    value = argument.strip().casefold()
    if value in {"hepsi", "tümü", "tum", "all"}:
        return list(MARKETS.values())
    if not value:
        return _selected_markets(preferences)
    for key, label in MARKETS.items():
        if value in {key, label.casefold(), label.casefold().replace("ö", "o").replace("ı", "i")}:
            return [label]
    return []


def _commodity_summary(preferences: dict[str, Any]) -> tuple[str, str]:
    assets = ["gram altın", "gümüş", "petrol", "dolar", "euro"]
    reports = []
    results = []
    for name in assets:
        try:
            result = analyze_asset(
                name,
                interval=preferences["interval"],
                participation_mode=preferences["participation"],
                twelve_data_api_key=os.getenv("TWELVE_DATA_API_KEY"),
            )
            results.append(result)
            reports.append(
                f"• {result['display_name']}: {_format_price(result['price'])} "
                f"({result['change_24h_pct']:+.2f}%), AI %{result['ai_probability']:.1f}"
            )
        except Exception as error:
            LOGGER.info("Could not include %s in commodity summary: %s", name, error)
    if not reports:
        return "Emtia/döviz fiyatları şu anda alınamadı; lütfen daha sonra tekrar dene.", ""
    message = "🥇 Emtia / Döviz özeti\n" + "\n".join(reports) + f"\n\n{DISCLAIMER}"
    return message, json.dumps(results, ensure_ascii=False, default=str)


def _process_user_message(chat_id: int | str, user_id: int | str, text: str) -> None:
    preferences = _preferences_for(user_id)
    stripped = text.strip()
    command, _, argument = stripped.partition(" ")
    command = command.split("@", 1)[0].casefold()

    if command in {"/start", "/menu"}:
        _send_message(chat_id, _welcome(user_id), _menu_keyboard())
        return
    if command in {"/help", "/yardim"}:
        _send_message(chat_id, _help_text())
        return
    if command == "/tara":
        markets = _markets_from_command(argument, preferences)
        if not markets:
            _send_message(chat_id, "Kullanım: /tara [kripto|bist|abd|emtia|hepsi]")
            return
        _send_message(chat_id, "Tarama başladı. Canlı veriler hazırlanıyor…")
        report, context = _run_scan(markets, preferences, f"{', '.join(markets)} taraması")
        response = _gemini_reply(stripped, context) or report
        _send_message(chat_id, response)
        return
    if command == "/bak":
        if not argument.strip():
            _send_message(chat_id, "Kullanım: /bak <sembol veya varlık adı>")
            return
        report, context = _analyze_message(argument.strip(), preferences)
        _send_message(chat_id, _gemini_reply(stripped, context) or report)
        return

    normalized = stripped.casefold()
    scan_words = ("firsat tara", "fırsat tara", "piyasalari tara", "piyasaları tara", "piyasalari analiz", "fırsat bul")
    if any(word in normalized for word in scan_words):
        report, context = _run_scan(
            _selected_markets(preferences), preferences, "Seçili piyasalar taraması"
        )
        _send_message(chat_id, _gemini_reply(stripped, context) or report)
        return
    if any(word in normalized for word in ("firlayacak coin", "fırlayacak coin", "iyi coin bul", "coin bul")):
        report, context = _run_scan(["Kripto"], preferences, "Kripto fırsat taraması")
        _send_message(chat_id, _gemini_reply(stripped, context) or report)
        return
    if any(word in normalized for word in ("emtia ozeti", "emtia özeti", "doviz ozeti", "döviz özeti", "altin gumus doviz", "altın gümüş döviz")):
        report, context = _commodity_summary(preferences)
        _send_message(chat_id, _gemini_reply(stripped, context) or report)
        return

    if _is_smalltalk_or_general_question(stripped):
        _send_message(
            chat_id,
            _gemini_reply(stripped, "") or _built_in_chat_reply(),
        )
        return

    try:
        resolved = resolve_asset(stripped)
    except Exception as error:
        LOGGER.info("Could not resolve free-form request: %s", error)
        resolved = None
    if resolved:
        report, context = _analyze_message(stripped, preferences)
        _send_message(chat_id, _gemini_reply(stripped, context) or report)
        return

    answer = _gemini_reply(stripped, "")
    if answer:
        _send_message(chat_id, answer)
    else:
        _send_message(
            chat_id,
            "Bir piyasa varlığını yazabilir misin? Örnek: “THYAO nasıl?”, "
            "“gram altın ne durumda?” veya /bak BTC. Genel soru için GEMINI_API_KEY ekleyebilirsin.",
        )


def _edit_settings_message(
    chat_id: int | str,
    message_id: int,
    user_id: int | str,
) -> None:
    preferences = _preferences_for(user_id)
    text = (
        "⚙️ Piyasa & Periyot Ayarları\n"
        f"Seçili piyasalar: {_market_label(preferences)}\n"
        f"Periyot: {preferences['interval']}\n"
        f"Katılım filtresi: {'Açık' if preferences['participation'] else 'Kapalı'}"
    )
    _telegram_api(
        "editMessageText",
        {
            "chat_id": chat_id,
            "message_id": message_id,
            "text": text,
            "reply_markup": _settings_keyboard(preferences),
        },
    )


def _handle_callback(callback: dict[str, Any]) -> None:
    callback_id = callback.get("id")
    sender = callback.get("from", {})
    user_id = sender.get("id")
    message = callback.get("message", {})
    chat = message.get("chat", {})
    chat_id = chat.get("id")
    if callback_id:
        _answer_callback(str(callback_id))
    if user_id is None or chat_id is None:
        return
    preferences = _preferences_for(user_id)
    action = str(callback.get("data", ""))
    if action == "menu":
        _send_message(chat_id, _welcome(user_id), _menu_keyboard())
    elif action == "help":
        _send_message(chat_id, _help_text())
    elif action == "participation":
        preferences["participation"] = not preferences["participation"]
        _send_message(
            chat_id,
            f"Katılım hassasiyet filtresi {'açık' if preferences['participation'] else 'kapalı'}. "
            "Bu filtre resmi uygunluk teyidi değildir.",
            _menu_keyboard(),
        )
    elif action == "settings":
        _edit_settings_message(chat_id, int(message["message_id"]), user_id)
    elif action == "scan":
        _send_message(chat_id, "Tarama başladı. Canlı veriler hazırlanıyor…")
        report, context = _run_scan(
            _selected_markets(preferences), preferences, "Seçili piyasalar taraması"
        )
        _send_message(chat_id, _gemini_reply("Seçili piyasalar için en iyi fırsatları tara.", context) or report)
    elif action == "commodities":
        report, context = _commodity_summary(preferences)
        _send_message(chat_id, _gemini_reply("Altın, gümüş ve döviz özetini ver.", context) or report)
    elif action.startswith("market:"):
        key = action.split(":", 1)[1]
        if key in MARKETS:
            selected = preferences["markets"]
            if key in selected:
                selected.remove(key)
            else:
                selected.append(key)
        _edit_settings_message(chat_id, int(message["message_id"]), user_id)
    elif action.startswith("interval:"):
        period = action.split(":", 1)[1]
        if period in PERIODS:
            preferences["interval"] = period
        _edit_settings_message(chat_id, int(message["message_id"]), user_id)


def _authorized(chat_id: int | str, user_id: int | str) -> bool:
    allowed = os.getenv("ALLOWED_CHAT_ID", "").strip()
    return not allowed or allowed in {str(chat_id), str(user_id)}


def process_update(update: dict[str, Any]) -> None:
    callback = update.get("callback_query")
    if isinstance(callback, dict):
        sender = callback.get("from", {})
        message = callback.get("message", {})
        chat_id = message.get("chat", {}).get("id")
        user_id = sender.get("id")
        if chat_id is not None and user_id is not None and _authorized(chat_id, user_id):
            _handle_callback(callback)
        elif callback.get("id"):
            _answer_callback(str(callback["id"]), "Bu bot bu sohbet için etkin değil.")
        return

    message = update.get("message")
    if not isinstance(message, dict) or not isinstance(message.get("text"), str):
        return
    chat_id = message.get("chat", {}).get("id")
    user_id = message.get("from", {}).get("id")
    if chat_id is None or user_id is None:
        return
    if not _authorized(chat_id, user_id):
        return
    try:
        _process_user_message(chat_id, user_id, message["text"])
    except Exception:
        LOGGER.exception("Could not process a Telegram message.")
        _send_message(chat_id, "İsteğini işlerken bir hata oluştu. Lütfen tekrar dene.")


def _remember_update(update: dict[str, Any]) -> bool:
    update_id = update.get("update_id")
    if not isinstance(update_id, int):
        return True
    with _seen_lock:
        if update_id in _seen_updates:
            return False
        _seen_updates.add(update_id)
        _seen_order.append(update_id)
        while len(_seen_order) > 2000:
            _seen_updates.discard(_seen_order.popleft())
    return True


def _process_queued_update(update: dict[str, Any]) -> None:
    try:
        process_update(update)
    except Exception:
        LOGGER.exception("Telegram update failed.")
    finally:
        _updates.task_done()


def _worker() -> None:
    while True:
        update = _updates.get()
        _update_workers.submit(_process_queued_update, update)


def _enqueue_update(update: dict[str, Any]) -> None:
    if _remember_update(update):
        _updates.put(update)


@app.get("/")
def root() -> tuple[str, int]:
    return "Bot Aktif", 200


@app.get("/health")
def health() -> tuple[str, int]:
    return "Bot Aktif", 200


@app.post("/")
@app.post("/webhook")
def webhook() -> tuple[Any, int]:
    supplied_secret = request.headers.get("X-Telegram-Bot-Api-Secret-Token", "")
    if not hmac.compare_digest(supplied_secret, _WEBHOOK_SECRET):
        return jsonify({"ok": False}), 403
    update = request.get_json(silent=True)
    if isinstance(update, dict):
        _enqueue_update(update)
    return jsonify({"ok": True}), 200


def _webhook_endpoint(value: str) -> str:
    parsed = urlparse(value.strip())
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError("WEBHOOK_URL Telegram için geçerli bir https URL olmalıdır.")
    path = parsed.path.rstrip("/")
    if not path:
        path = "/webhook"
    return parsed._replace(path=path, query="", fragment="").geturl()


def _run_polling() -> None:
    try:
        _telegram_api("deleteWebhook", {"drop_pending_updates": False})
    except Exception:
        LOGGER.exception("Could not clear the old Telegram webhook before polling.")
        raise
    offset: int | None = None
    while True:
        params: dict[str, Any] = {"timeout": 30, "allowed_updates": ["message", "callback_query"]}
        if offset is not None:
            params["offset"] = offset
        try:
            updates = _telegram_api("getUpdates", params).get("result", [])
            for update in updates:
                if isinstance(update, dict):
                    _enqueue_update(update)
                    if isinstance(update.get("update_id"), int):
                        offset = update["update_id"] + 1
        except KeyboardInterrupt:
            raise
        except Exception:
            LOGGER.exception("Long polling request failed; retrying shortly.")
            time.sleep(3)


def main() -> int:
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if not _token():
        LOGGER.error("TG_TOKEN ortam değişkeni tanımlanmalıdır.")
        return 2
    threading.Thread(target=_worker, name="telegram-update-worker", daemon=True).start()
    webhook_url = (
        os.getenv("WEBHOOK_URL") or os.getenv("RENDER_EXTERNAL_URL") or ""
    ).strip()
    if webhook_url:
        try:
            endpoint = _webhook_endpoint(webhook_url)
            _telegram_api(
                "setWebhook",
                {
                    "url": endpoint,
                    "secret_token": _WEBHOOK_SECRET,
                    "allowed_updates": ["message", "callback_query"],
                    "drop_pending_updates": False,
                },
            )
        except Exception:
            LOGGER.exception("Could not configure Telegram webhook.")
            return 1
        port = int(os.getenv("PORT", "10000"))
        LOGGER.info("Starting webhook server on port %d.", port)
        app.run(
            host="0.0.0.0",
            port=int(os.getenv("PORT", "10000")),
            threaded=True,
            use_reloader=False,
        )
        return 0
    LOGGER.info("Starting Telegram long polling.")
    try:
        _run_polling()
    except KeyboardInterrupt:
        LOGGER.info("Telegram polling stopped.")
    except Exception:
        LOGGER.exception("Telegram polling could not be started.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
