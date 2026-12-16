"""Multi-market technical scanner and optional Streamlit dashboard.

Signals are experimental estimates, not investment advice or a Shariah ruling.
"""

from __future__ import annotations

import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from sklearn.ensemble import RandomForestClassifier

LOGGER = logging.getLogger(__name__)
BINANCE_BASE_URL = "https://data-api.binance.vision"
TELEGRAM_URL = "https://api.telegram.org/bot{token}/sendMessage"
INTERVALS = {"5m Scalping": "5m", "15m Gün İçi": "15m", "30m Momentum": "30m"}
FEATURE_COLUMNS = [
    "ema_gap",
    "rsi",
    "macd_hist",
    "vwap_gap",
    "volume_ratio",
    "atr_pct",
    "bb_width",
    "return_1",
    "return_3",
]

# These are candidate universes, not official or continuously updated index constituents.
BIST_STANDARD = """
THYAO ASELS BIMAS TUPRS AKBNK GARAN ISCTR YKBNK KCHOL SAHOL EREGL FROTO TOASO
TTRAK SISE TCELL TTKOM ENKAI ARCLK VESTL PGSUS GUBRF PETKM KOZAL KOZAA OYAKC
DOAS ALARK MGROS SOKM ULKER CCOLA TAVHL EKGYO SASA HEKTS KONTR ASTOR CWENE KLSER
MIATK KRDMD ISDMR AGHOL TKFEN GENIL MPARK LOGO ECILC TRGYO AKSEN AKSA CEMTS
ALBRK VAKBN HALKB TSKB ISMEN AEFES BRISA CIMSA EGEEN JANTS KARSN KCAER
"""
BIST_KATILIM_CANDIDATES = """
THYAO ASELS BIMAS TUPRS FROTO TOASO TTRAK SISE TCELL ENKAI PGSUS GUBRF
PETKM KOZAL KOZAA OYAKC DOAS ALARK MGROS SOKM ULKER CCOLA TAVHL EKGYO
KONTR ASTOR CWENE KLSER MIATK KRDMD ISDMR AGHOL GENIL MPARK LOGO ECILC
TRGYO AKSEN AKSA CEMTS AEFES BRISA CIMSA EGEEN JANTS KARSN KCAER
"""
US_STANDARD = """
AAPL MSFT NVDA AMZN GOOGL META AVGO TSLA JPM V XOM LLY UNH WMT MA COST
ORCL HD PG JNJ ABBV KO BAC CRM NFLX AMD CVX MRK PEP TMO ACN MCD CSCO
LIN ADBE DIS WFC QCOM TXN CAT GE IBM NOW INTU AMAT AMGN ISRG PM GS
"""
US_SHARIAH_CANDIDATES = """
AAPL MSFT NVDA GOOGL AMZN META AVGO TSLA ORCL COST WMT PG JNJ ABBV KO
PEP CRM NFLX AMD QCOM TXN AMAT AMGN ISRG LIN ADBE DIS CSCO ACN CAT GE
IBM INTU NOW TMO MRK MCD NKE ADI MU LRCX KLAC PANW SNPS CDNS
"""
STABLECOIN_BASES = {
    "USDT", "USDC", "FDUSD", "TUSD", "USDP", "DAI", "BUSD", "USDE",
    "UST", "USTC", "EUR", "EURT", "AEUR", "XUSD", "PYUSD", "USD1",
}
LEVERAGED_SUFFIXES = ("UP", "DOWN", "BULL", "BEAR")
PARTICIPATION_CRYPTO_EXCLUSIONS = {
    "AAVE", "COMP", "MKR", "SNX", "YFI", "LEND", "PENDLE", "ENA",
    "DOGE", "SHIB", "PEPE", "FLOKI", "BONK", "WIF", "MEME", "BOME",
    "TURBO", "1000SATS", "ORDI", "LUNC", "USTC",
}
MEME_NAME_TERMS = ("INU", "DOGE", "SHIB", "PEPE", "FLOKI", "BONK", "MEME")


@dataclass(frozen=True)
class Asset:
    market: str
    symbol: str

    @property
    def display_symbol(self) -> str:
        return self.symbol


def _symbols(source: str) -> list[str]:
    return source.split()


def get_crypto_universe(participation_mode: bool, limit: int = 45) -> list[Asset]:
    """Return the largest eligible USDT spot markets by 24-hour quote volume."""
    response = requests.get(f"{BINANCE_BASE_URL}/api/v3/ticker/24hr", timeout=15)
    response.raise_for_status()
    tickers = response.json()
    if not isinstance(tickers, list):
        raise RuntimeError("Binance returned an unexpected ticker response.")

    eligible: list[tuple[float, str]] = []
    for ticker in tickers:
        symbol = str(ticker.get("symbol", ""))
        if not symbol.endswith("USDT"):
            continue
        base = symbol[:-4]
        if base in STABLECOIN_BASES or any(base.endswith(suffix) for suffix in LEVERAGED_SUFFIXES):
            continue
        if participation_mode and (
            base in PARTICIPATION_CRYPTO_EXCLUSIONS
            or any(term in base for term in MEME_NAME_TERMS)
        ):
            continue
        try:
            quote_volume = float(ticker.get("quoteVolume", 0))
        except (TypeError, ValueError):
            continue
        if quote_volume > 0:
            eligible.append((quote_volume, symbol))

    eligible.sort(reverse=True)
    return [Asset("Kripto", symbol) for _, symbol in eligible[:limit]]


def get_equity_universe(markets: list[str], participation_mode: bool) -> list[Asset]:
    assets: list[Asset] = []
    if "BIST" in markets:
        symbols = BIST_KATILIM_CANDIDATES if participation_mode else BIST_STANDARD
        assets.extend(Asset("BIST", f"{symbol}.IS") for symbol in _symbols(symbols))
    if "ABD" in markets:
        symbols = US_SHARIAH_CANDIDATES if participation_mode else US_STANDARD
        assets.extend(Asset("ABD", symbol) for symbol in _symbols(symbols))
    return assets


def _normalise_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Flatten yfinance's single- or multi-level column index to OHLCV names."""
    if isinstance(frame.columns, pd.MultiIndex):
        flattened: list[str] = []
        for column in frame.columns:
            parts = [str(part) for part in column if str(part) not in ("", "None")]
            match = next(
                (part for part in parts if part.lower() in {"open", "high", "low", "close", "volume"}),
                parts[0] if parts else "",
            )
            flattened.append(match.title())
        frame.columns = flattened
    else:
        frame.columns = [str(column).title() for column in frame.columns]

    # yfinance may return duplicate OHLC names in unusual MultiIndex layouts.
    frame = frame.loc[:, ~frame.columns.duplicated(keep="first")]
    required = ["Open", "High", "Low", "Close", "Volume"]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Market data is missing columns: {', '.join(missing)}")
    result = frame[required].copy()
    for column in required:
        result[column] = pd.to_numeric(result[column], errors="coerce")
    result = result.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
    result.index = pd.to_datetime(result.index, utc=True, errors="coerce")
    result = result.loc[~result.index.isna()].sort_index()
    return result[~result.index.duplicated(keep="last")]


def fetch_market_data(
    asset: Asset,
    interval: str,
    twelve_data_api_key: str | None = None,
) -> pd.DataFrame:
    if asset.market == "Kripto":
        response = requests.get(
            f"{BINANCE_BASE_URL}/api/v3/klines",
            params={"symbol": asset.symbol, "interval": interval, "limit": 300},
            timeout=15,
        )
        response.raise_for_status()
        rows = response.json()
        if not rows:
            raise ValueError("Binance returned no candles.")
        frame = pd.DataFrame(
            rows,
            columns=[
                "Open time", "Open", "High", "Low", "Close", "Volume",
                "Close time", "Quote volume", "Trades", "Taker base",
                "Taker quote", "Ignore",
            ],
        )
        frame.index = pd.to_datetime(frame.pop("Open time"), unit="ms", utc=True)
        return _normalise_columns(frame)

    if twelve_data_api_key:
        params: dict[str, Any] = {
            "symbol": asset.symbol.removesuffix(".IS"),
            "interval": interval,
            "outputsize": 500,
            "apikey": twelve_data_api_key,
            "format": "JSON",
        }
        if asset.market == "BIST":
            params["exchange"] = "BIST"
        try:
            response = requests.get(
                "https://api.twelvedata.com/time_series", params=params, timeout=20
            )
            response.raise_for_status()
            payload = response.json()
            if payload.get("status") == "error" or not payload.get("values"):
                raise ValueError(str(payload.get("message", "TwelveData returned no candles.")))
            frame = pd.DataFrame(payload["values"])
            frame.index = pd.to_datetime(frame.pop("datetime"), utc=True, errors="coerce")
            return _normalise_columns(frame)
        except (requests.RequestException, ValueError, KeyError) as error:
            LOGGER.warning(
                "TwelveData failed for %s (%s); using yfinance",
                asset.symbol,
                type(error).__name__,
            )

    frame = yf.download(
        asset.symbol,
        period="60d",
        interval=interval,
        auto_adjust=False,
        progress=False,
        threads=False,
    )
    if frame is None or frame.empty:
        raise ValueError(f"No price history returned for {asset.symbol}.")
    return _normalise_columns(frame)


def add_indicators(data: pd.DataFrame) -> pd.DataFrame:
    frame = data.copy()
    close, high, low, volume = frame["Close"], frame["High"], frame["Low"], frame["Volume"]
    frame["EMA9"] = close.ewm(span=9, adjust=False).mean()
    frame["EMA21"] = close.ewm(span=21, adjust=False).mean()

    delta = close.diff()
    gains = delta.clip(lower=0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    losses = -delta.clip(upper=0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    relative_strength = gains / losses.replace(0, np.nan)
    frame["RSI"] = (100 - (100 / (1 + relative_strength))).fillna(50)

    frame["MACD"] = close.ewm(span=12, adjust=False).mean() - close.ewm(
        span=26, adjust=False
    ).mean()
    frame["MACD_signal"] = frame["MACD"].ewm(span=9, adjust=False).mean()
    frame["MACD_hist"] = frame["MACD"] - frame["MACD_signal"]
    frame["rsi"] = frame["RSI"]
    frame["macd_hist"] = frame["MACD_hist"]

    typical_price = (high + low + close) / 3
    session_dates = pd.Series(frame.index.date, index=frame.index)
    cumulative_pv = (typical_price * volume).groupby(session_dates).cumsum()
    cumulative_volume = volume.groupby(session_dates).cumsum().replace(0, np.nan)
    frame["VWAP"] = cumulative_pv / cumulative_volume

    volume_average = volume.rolling(20, min_periods=5).mean()
    frame["Volume_Ratio"] = (volume / volume_average.replace(0, np.nan)).fillna(0)
    previous_close = close.shift(1)
    true_range = pd.concat(
        [high - low, (high - previous_close).abs(), (low - previous_close).abs()],
        axis=1,
    ).max(axis=1)
    frame["ATR"] = true_range.rolling(14, min_periods=14).mean()

    frame["BB_Middle"] = close.rolling(20, min_periods=20).mean()
    standard_deviation = close.rolling(20, min_periods=20).std()
    frame["BB_Upper"] = frame["BB_Middle"] + 2 * standard_deviation
    frame["BB_Lower"] = frame["BB_Middle"] - 2 * standard_deviation
    frame["BB_Width"] = (
        (frame["BB_Upper"] - frame["BB_Lower"]) / frame["BB_Middle"].replace(0, np.nan)
    )
    width_cutoff = frame["BB_Width"].rolling(50, min_periods=20).quantile(0.2)
    frame["BB_Squeeze"] = frame["BB_Width"] <= width_cutoff

    frame["ema_gap"] = (frame["EMA9"] - frame["EMA21"]) / close.replace(0, np.nan)
    frame["vwap_gap"] = (close - frame["VWAP"]) / frame["VWAP"].replace(0, np.nan)
    frame["volume_ratio"] = frame["Volume_Ratio"]
    frame["atr_pct"] = frame["ATR"] / close.replace(0, np.nan)
    frame["bb_width"] = frame["BB_Width"]
    frame["return_1"] = close.pct_change()
    frame["return_3"] = close.pct_change(3)
    return frame


def predict_up_probability(frame: pd.DataFrame) -> float:
    """Estimate the chance that the close three candles ahead exceeds the latest close."""
    usable = frame[FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan).dropna()
    if len(usable) < 70:
        return 50.0
    target = (frame["Close"].shift(-3) > frame["Close"]).astype(int)
    training = usable.join(target.rename("target"), how="inner").iloc[:-3]
    training = training.dropna(subset=["target"])
    if len(training) < 60 or training["target"].nunique() < 2:
        return 50.0
    model = RandomForestClassifier(
        n_estimators=120,
        max_depth=6,
        min_samples_leaf=4,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=1,
    )
    model.fit(training[FEATURE_COLUMNS], training["target"].astype(int))
    probability_by_class = dict(
        zip(model.classes_, model.predict_proba(usable.iloc[[-1]])[0])
    )
    return float(probability_by_class.get(1, 0.5) * 100)


def score_opportunity(frame: pd.DataFrame, ai_probability: float) -> tuple[int, bool]:
    latest = frame.iloc[-1]
    score = 0
    score += 20 if latest["Close"] > latest["EMA21"] else 0
    score += 15 if latest["EMA9"] > latest["EMA21"] else 0
    score += 15 if latest["Close"] > latest["VWAP"] else 0
    score += 15 if 45 <= latest["RSI"] <= 68 else (7 if 38 <= latest["RSI"] < 45 else 0)
    score += 10 if latest["MACD_hist"] > 0 else 0
    score += 15 if latest["Volume_Ratio"] >= 1.4 else (8 if latest["Volume_Ratio"] >= 1 else 0)
    score += 10 if ai_probability >= 58 else 0
    score = min(100, max(0, int(score)))
    rocket = bool(
        pd.notna(latest["BB_Squeeze"])
        and latest["BB_Squeeze"]
        and latest["Close"] > latest["VWAP"]
        and latest["Volume_Ratio"] >= 1.4
        and ai_probability >= 58
    )
    return score, rocket


def analyze_asset(
    asset: Asset,
    interval: str,
    twelve_data_api_key: str | None = None,
) -> dict[str, Any]:
    data = add_indicators(fetch_market_data(asset, interval, twelve_data_api_key))
    if len(data) < 30:
        raise ValueError(f"Not enough candle history for {asset.symbol}.")
    latest = data.iloc[-1]
    ai_probability = predict_up_probability(data)
    score, rocket = score_opportunity(data, ai_probability)
    close = float(latest["Close"])
    atr = float(latest["ATR"]) if pd.notna(latest["ATR"]) else 0.0
    stop_loss = close - 1.5 * atr
    take_profit = close + 2 * (close - stop_loss)
    return {
        "market": asset.market,
        "symbol": asset.display_symbol,
        "price": close,
        "ai_probability": ai_probability,
        "volume_ratio": float(latest["Volume_Ratio"]),
        "score": score,
        "rocket": rocket,
        "signal": "🚀 FIRLAYABİLİR" if rocket else ("İzle" if score >= 50 else "Bekle"),
        "stop_loss": stop_loss,
        "take_profit": take_profit,
        "last_candle": data.index[-1],
        "data": data,
    }


def scan_assets(
    assets: list[Asset],
    interval: str,
    twelve_data_api_key: str | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    results: list[dict[str, Any]] = []
    errors: list[str] = []
    with ThreadPoolExecutor(max_workers=10) as executor:
        futures = {
            executor.submit(analyze_asset, asset, interval, twelve_data_api_key): asset
            for asset in assets
        }
        for future in as_completed(futures):
            asset = futures[future]
            try:
                results.append(future.result())
            except Exception as error:
                LOGGER.warning("Could not scan %s: %s", asset.symbol, error)
                errors.append(f"{asset.symbol}: {error}")
    results.sort(key=lambda result: (result["score"], result["ai_probability"]), reverse=True)
    return results, errors


def send_telegram_message(token: str, chat_id: str, text: str) -> None:
    response = requests.post(
        TELEGRAM_URL.format(token=token),
        json={"chat_id": chat_id, "text": text, "parse_mode": "Markdown"},
        timeout=15,
    )
    response.raise_for_status()
    payload = response.json()
    if not payload.get("ok"):
        raise RuntimeError(f"Telegram rejected the message: {payload.get('description', 'unknown error')}")


def _markdown_escape(value: str) -> str:
    return re.sub(r"([_*`\[])", r"\\\1", value)


def format_alert_message(results: list[dict[str, Any]]) -> str:
    lines = ["*Günlük Tarama — En Güçlü Fırsatlar*"]
    for rank, result in enumerate(results, start=1):
        signal = " 🚀 FIRLAYABİLİR" if result["rocket"] else ""
        lines.extend(
            [
                "",
                f"*{rank}. {_markdown_escape(result['symbol'])}* ({result['market']}){signal}",
                f"Fiyat: `{result['price']:.6g}` | Skor: *{result['score']}/100*",
                f"AI yükseliş olasılığı: *{result['ai_probability']:.1f}%* | Hacim: *{result['volume_ratio']:.2f}x*",
                f"TP: `{result['take_profit']:.6g}` | SL: `{result['stop_loss']:.6g}`",
            ]
        )
    lines.extend(["", "_Model tahminleri kesin değildir; yatırım tavsiyesi değildir._"])
    return "\n".join(lines)


def run_bot() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    token = os.getenv("TG_TOKEN", "").strip()
    chat_id = os.getenv("TG_CHAT_ID", "").strip()
    if not token or not chat_id:
        LOGGER.error("TG_TOKEN and TG_CHAT_ID environment variables are required.")
        return 2
    markets = ["BIST", "ABD"]
    try:
        assets = get_crypto_universe(participation_mode=True)
        assets.extend(get_equity_universe(markets, participation_mode=True))
    except (requests.RequestException, RuntimeError) as error:
        LOGGER.exception("Could not load the scan universe: %s", error)
        return 1

    results, errors = scan_assets(assets, interval="15m", twelve_data_api_key=os.getenv("TWELVE_DATA_API_KEY"))
    now = datetime.now(timezone.utc)
    fresh_results = []
    for result in results:
        if result["market"] != "Kripto":
            age_minutes = (now - result["last_candle"].to_pydatetime()).total_seconds() / 60
            if age_minutes > 60:
                continue
        fresh_results.append(result)

    alerts = [
        result for result in fresh_results if result["score"] >= 74 or result["rocket"]
    ][:3]
    LOGGER.info(
        "Scanned %d assets; %d usable; %d errors; %d alerts.",
        len(assets), len(fresh_results), len(errors), len(alerts),
    )
    if not alerts:
        LOGGER.info("No qualifying fresh signals; no Telegram message sent.")
        return 0
    try:
        send_telegram_message(token, chat_id, format_alert_message(alerts))
    except (requests.RequestException, RuntimeError, ValueError) as error:
        LOGGER.exception("Telegram notification failed: %s", error)
        return 1
    LOGGER.info("Telegram alert sent.")
    return 0


def run_app() -> None:
    import streamlit as st
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    from datetime import timedelta

    st.set_page_config(page_title="AI Fırsat Tarayıcı", page_icon="📈", layout="wide")
    st.title("📈 Çoklu Piyasa AI Fırsat Tarayıcı")
    st.caption(
        "Deneysel teknik analizdir; yatırım tavsiyesi veya kesin getiri vaadi değildir. "
        "Katılım listeleri resmi/bağlayıcı helal uygunluk teyidi değildir."
    )
    if "scanner_config" not in st.session_state:
        with st.form("initial_preferences"):
            st.subheader("Tarama tercihleri")
            selected_markets = st.multiselect(
                "Piyasalar", ["Kripto", "BIST", "ABD"], default=["Kripto", "BIST", "ABD"]
            )
            participation = st.radio(
                "Katılım Endeksi / helal hassasiyet filtresi", ["Evet", "Hayır"], horizontal=True
            )
            selected_interval = st.selectbox("İşlem hızı", list(INTERVALS))
            st.text_input("Telegram Bot Token (opsiyonel)", type="password", key="initial_tg_token")
            st.text_input("Telegram Chat ID (opsiyonel)", key="initial_tg_chat_id")
            submitted = st.form_submit_button("Tercihleri kaydet ve devam et", type="primary")
        if submitted:
            if not selected_markets:
                st.error("En az bir piyasa seçin.")
                return
            st.session_state["scanner_config"] = {
                "markets": selected_markets,
                "participation": participation == "Evet",
                "interval_label": selected_interval,
                "telegram_token": st.session_state.get("initial_tg_token", ""),
                "telegram_chat_id": st.session_state.get("initial_tg_chat_id", ""),
            }
            st.rerun()
        return

    config = st.session_state["scanner_config"]
    with st.sidebar:
        st.header("Tarama ayarları")
        config["markets"] = st.multiselect(
            "Piyasalar", ["Kripto", "BIST", "ABD"], default=config["markets"], key="markets"
        )
        config["participation"] = st.toggle(
            "Katılım / helal hassasiyet filtresi", value=config["participation"]
        )
        config["interval_label"] = st.selectbox(
            "İşlem hızı", list(INTERVALS), index=list(INTERVALS).index(config["interval_label"])
        )
        auto_scan = st.toggle("Canlı Otomatik Tarama", value=False)
        refresh_seconds = st.number_input(
            "Tarama aralığı (saniye)", min_value=30, max_value=3600, value=300, step=30
        )
        config["telegram_token"] = st.text_input(
            "Telegram Bot Token", type="password", value=config["telegram_token"]
        )
        config["telegram_chat_id"] = st.text_input(
            "Telegram Chat ID", value=config["telegram_chat_id"]
        )
        twelve_data_key = st.text_input(
            "TwelveData API key (opsiyonel)", type="password", value=os.getenv("TWELVE_DATA_API_KEY", "")
        )
        test_telegram = st.button("Telegram test mesajı")
        manual_scan = st.button("Şimdi tara", type="primary")

    if test_telegram:
        if not config["telegram_token"] or not config["telegram_chat_id"]:
            st.sidebar.error("Test için Telegram Token ve Chat ID girin.")
        else:
            try:
                send_telegram_message(
                    config["telegram_token"], config["telegram_chat_id"],
                    "✅ AI Fırsat Tarayıcı Telegram bağlantı testi.",
                )
                st.sidebar.success("Test mesajı gönderildi.")
            except (requests.RequestException, RuntimeError, ValueError) as error:
                st.sidebar.error(f"Telegram gönderilemedi: {error}")

    @st.fragment(run_every=timedelta(seconds=int(refresh_seconds)) if auto_scan else None)
    def dashboard() -> None:
        should_scan = manual_scan or "scan_results" not in st.session_state
        if auto_scan and "last_scan_epoch" in st.session_state:
            should_scan = should_scan or (
                datetime.now().timestamp() - st.session_state["last_scan_epoch"] >= refresh_seconds
            )
        if should_scan:
            if not config["markets"]:
                st.warning("Tarama için en az bir piyasa seçin.")
                return
            try:
                with st.spinner("Piyasalar taranıyor..."):
                    assets: list[Asset] = []
                    if "Kripto" in config["markets"]:
                        assets.extend(get_crypto_universe(config["participation"]))
                    assets.extend(
                        get_equity_universe(
                            [market for market in config["markets"] if market != "Kripto"],
                            config["participation"],
                        )
                    )
                    results, errors = scan_assets(
                        assets,
                        INTERVALS[config["interval_label"]],
                        twelve_data_api_key=twelve_data_key or None,
                    )
                st.session_state["scan_results"] = results
                st.session_state["scan_errors"] = errors
                st.session_state["last_scan_epoch"] = datetime.now().timestamp()
                st.session_state["alert_sent_at"] = st.session_state.get("alert_sent_at", {})
                if config["telegram_token"] and config["telegram_chat_id"]:
                    now = datetime.now().timestamp()
                    eligible = [
                        result for result in results
                        if result["score"] >= 74 or result["rocket"]
                    ]
                    fresh = [
                        result for result in eligible
                        if now - st.session_state["alert_sent_at"].get(result["symbol"], 0) >= 1800
                    ]
                    for result in fresh:
                        try:
                            send_telegram_message(
                                config["telegram_token"], config["telegram_chat_id"],
                                format_alert_message([result]),
                            )
                            st.session_state["alert_sent_at"][result["symbol"]] = now
                        except (requests.RequestException, RuntimeError, ValueError) as error:
                            LOGGER.warning("Telegram alert failed for %s: %s", result["symbol"], error)
                            st.warning(f"{result['symbol']} için Telegram bildirimi gönderilemedi: {error}")
            except (requests.RequestException, RuntimeError, ValueError) as error:
                st.error(f"Tarama başlatılamadı: {error}")
                return

        results = st.session_state.get("scan_results", [])
        errors = st.session_state.get("scan_errors", [])
        last_scan = st.session_state.get("last_scan_epoch")
        if last_scan:
            st.caption(f"Son tarama: {datetime.fromtimestamp(last_scan).astimezone():%Y-%m-%d %H:%M:%S}")
        if errors:
            st.warning(f"{len(errors)} varlık taranamadı; ilk hata: {errors[0]}")
        if not results:
            st.info("Henüz sonuç yok. Tarama başlatın veya otomatik taramayı etkinleştirin.")
            return

        table = pd.DataFrame(
            [
                {
                    "Piyasa": result["market"],
                    "Varlık": result["symbol"],
                    "Fiyat": result["price"],
                    "Fırsat Skoru": result["score"],
                    "AI yükseliş olasılığı (%)": round(result["ai_probability"], 1),
                    "Hacim / MA20": round(result["volume_ratio"], 2),
                    "Sinyal": result["signal"],
                    "TP": result["take_profit"],
                    "SL": result["stop_loss"],
                }
                for result in results
            ]
        )
        st.dataframe(
            table,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Fırsat Skoru": st.column_config.ProgressColumn(
                    "Fırsat Skoru", min_value=0, max_value=100, format="%d"
                )
            },
        )
        chart_options = {
            f"{result['market']} · {result['symbol']} · {result['score']}/100": result
            for result in results
        }
        selected_chart = st.selectbox("Grafiğini görüntüle", list(chart_options))
        chart_result = chart_options[selected_chart]
        data = chart_result["data"].tail(120)
        chart = make_subplots(specs=[[{"secondary_y": True}]])
        chart.add_trace(
            go.Candlestick(
                x=data.index, open=data["Open"], high=data["High"], low=data["Low"],
                close=data["Close"], name="Fiyat",
            ),
            secondary_y=False,
        )
        for column, label, color in [
            ("VWAP", "VWAP", "#f1c40f"),
            ("BB_Upper", "BB üst", "#8e44ad"),
            ("BB_Lower", "BB alt", "#8e44ad"),
        ]:
            chart.add_trace(
                go.Scatter(x=data.index, y=data[column], name=label, line={"color": color, "width": 1}),
                secondary_y=False,
            )
        chart.add_hline(
            y=chart_result["take_profit"], line_dash="dash", line_color="#2ecc71",
            annotation_text="Take-Profit", secondary_y=False,
        )
        chart.add_hline(
            y=chart_result["stop_loss"], line_dash="dash", line_color="#e74c3c",
            annotation_text="Stop-Loss", secondary_y=False,
        )
        chart.update_layout(
            template="plotly_dark", height=560, xaxis_rangeslider_visible=False,
            margin={"l": 10, "r": 10, "t": 35, "b": 10},
        )
        st.plotly_chart(chart, use_container_width=True)

    dashboard()


if __name__ == "__main__":
    run_app()
