"""Market resolution, live data retrieval, technical analysis, and scanning."""

from __future__ import annotations

import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import requests
import yfinance as yf

from ai_firsat_tam_surum import (
    Asset,
    BIST_KATILIM_CANDIDATES,
    PARTICIPATION_CRYPTO_EXCLUSIONS,
    US_SHARIAH_CANDIDATES,
    _normalise_columns,
    _symbols,
    add_indicators,
    fetch_market_data,
    get_crypto_universe,
    predict_up_probability,
    score_opportunity,
)

LOGGER = logging.getLogger(__name__)
BINANCE_BASE_URL = "https://data-api.binance.vision"
GRAM_ALTIN_DIVISOR = 31.1035

# These are broad candidate universes; membership and Shariah status must be verified.
BIST_100_SYMBOLS = _symbols(
    """
    THYAO ASELS BIMAS TUPRS AKBNK GARAN ISCTR YKBNK KCHOL SAHOL EREGL FROTO TOASO
    TTRAK SISE TCELL TTKOM ENKAI ARCLK VESTL PGSUS GUBRF PETKM KOZAL KOZAA OYAKC
    DOAS ALARK MGROS SOKM ULKER CCOLA TAVHL EKGYO SASA HEKTS KONTR ASTOR CWENE KLSER
    MIATK KRDMD ISDMR AGHOL TKFEN GENIL MPARK LOGO ECILC TRGYO AKSEN AKSA CEMTS
    ALBRK VAKBN HALKB TSKB ISMEN AEFES BRISA CIMSA EGEEN JANTS KARSN KCAER
    ANSGR ANHYT AYGAZ BAGFS BERA BRSAN DEVA EFORC ENJSA GWIND KAREL KATMR
    KERVT KMPUR KONYA MAVI ODAS OTKAR SARKY SELEC SKBNK TMSN TRCAS ZOREN
    AKFGY AKFYE AKSA AKSEN ALCTL ANELE ARDYZ AYDEM BAGFS BIZIM BLOKZ
    BOBET BORLS DAGI DESA DGNMO EDATA EGPRO EKSUN EMKEL ESCAR EUPWR
    FENER GENIL GESAN GLYHO GOKNR GOLTS GSDHO HTTBT IPEKE ISFIN ISGYO
    KLGYO KLSER KORDS KRONT KUYAS LIDER LILAK OBASE ONCSM OZKGY QUAGR
    RALYH RYGYO SAYAS SMRTG TATEN TATGD TEZOL TKFEN TUKAS VAKKO
    """
)
BIST_100_SYMBOLS = list(dict.fromkeys(BIST_100_SYMBOLS))[:100]
BIST_PARTICIPATION_SYMBOLS = _symbols(BIST_KATILIM_CANDIDATES)

US_SP_NASDAQ_SYMBOLS = _symbols(
    """
    AAPL MSFT NVDA AMZN GOOGL META AVGO TSLA JPM V XOM LLY UNH WMT MA COST
    ORCL HD PG JNJ ABBV KO BAC CRM NFLX AMD CVX MRK PEP TMO ACN MCD CSCO
    LIN ADBE DIS WFC QCOM TXN CAT GE IBM NOW INTU AMAT AMGN ISRG PM GS
    PLTR PANW MU LRCX KLAC SNPS CDNS ADI ARM ANET CRWD APP SHOP UBER ABNB
    CEG VRT DELL SMCI COIN HOOD MSTR MARA RIVN LCID NEE DUK SO T
    CHTR CMCSA TMUS VZ LOW TJX UPS FDX HON RTX LMT NOC DE BA
    COP SLB EOG OXY PXD SCHW BLK C SBUX CMG MDLZ KHC KDP CL EL
    CVS CI HUM ISRG SYK BSX MDT REGN VRTX GILD ZTS MRNA BMY PFE
    ADP PAYX PYPL SQ FIS FI MSCI SPGI ICE CME CBOE
    """
)
US_PARTICIPATION_SYMBOLS = _symbols(US_SHARIAH_CANDIDATES) + _symbols(
    """
    PLTR PANW MU LRCX KLAC ADI ARM ANET CRWD SHOP UBER ABNB CEG VRT DELL
    NEE DUK SO HON RTX LMT DE CAT GE IBM NOW INTU AMAT AMGN ISRG LIN
    SNPS CDNS REGN VRTX GILD ZTS NKE SBUX ADP PAYX
    """
)

COMMODITY_FOREX_ASSETS: dict[str, tuple[str, str]] = {
    "Altın (ons)": ("Emtia/Döviz", "GC=F"),
    "Gümüş": ("Emtia/Döviz", "SI=F"),
    "Petrol (WTI)": ("Emtia/Döviz", "CL=F"),
    "Doğalgaz": ("Emtia/Döviz", "NG=F"),
    "Dolar/TL": ("Emtia/Döviz", "USDTRY=X"),
    "Euro/TL": ("Emtia/Döviz", "EURTRY=X"),
    "Euro/Dolar": ("Emtia/Döviz", "EURUSD=X"),
    "Sterlin/TL": ("Emtia/Döviz", "GBPTRY=X"),
    "Dolar/JPY": ("Emtia/Döviz", "JPY=X"),
    "Sterlin/Dolar": ("Emtia/Döviz", "GBPUSD=X"),
    "Dolar/İsviçre Frangı": ("Emtia/Döviz", "USDCHF=X"),
    "Avustralya Doları/ABD Doları": ("Emtia/Döviz", "AUDUSD=X"),
    "Yeni Zelanda Doları/ABD Doları": ("Emtia/Döviz", "NZDUSD=X"),
    "Dolar/Kanada Doları": ("Emtia/Döviz", "USDCAD=X"),
    "Euro/Sterlin": ("Emtia/Döviz", "EURGBP=X"),
    "Euro/Yen": ("Emtia/Döviz", "EURJPY=X"),
    "Sterlin/Yen": ("Emtia/Döviz", "GBPJPY=X"),
    "Gram Altın (TL/g)": ("Emtia/Döviz", "GRAM_ALTIN"),
    "BIST 100": ("Endeks", "XU100.IS"),
    "S&P 500": ("Endeks", "^GSPC"),
    "Nasdaq Composite": ("Endeks", "^IXIC"),
    "Nasdaq 100": ("Endeks", "^NDX"),
    "Dow Jones": ("Endeks", "^DJI"),
    "DAX": ("Endeks", "^GDAXI"),
    "FTSE 100": ("Endeks", "^FTSE"),
}

_ALIASES: dict[str, str] = {
    "altin": "Altın (ons)",
    "ons altin": "Altın (ons)",
    "altin ons": "Altın (ons)",
    "altin onsu": "Altın (ons)",
    "gold": "Altın (ons)",
    "xau": "Altın (ons)",
    "xauusd": "Altın (ons)",
    "gram altin": "Gram Altın (TL/g)",
    "gram": "Gram Altın (TL/g)",
    "gramgold": "Gram Altın (TL/g)",
    "gumus": "Gümüş",
    "gumus ons": "Gümüş",
    "silver": "Gümüş",
    "xag": "Gümüş",
    "petrol": "Petrol (WTI)",
    "ham petrol": "Petrol (WTI)",
    "oil": "Petrol (WTI)",
    "wti": "Petrol (WTI)",
    "dogalgaz": "Doğalgaz",
    "dogal gaz": "Doğalgaz",
    "natural gas": "Doğalgaz",
    "dolar": "Dolar/TL",
    "dolar tl": "Dolar/TL",
    "usdtry": "Dolar/TL",
    "usd try": "Dolar/TL",
    "euro": "Euro/TL",
    "avro": "Euro/TL",
    "euro tl": "Euro/TL",
    "eurtry": "Euro/TL",
    "eurusd": "Euro/Dolar",
    "euro dolar": "Euro/Dolar",
    "euro usd": "Euro/Dolar",
    "sterlin": "Sterlin/TL",
    "gbptry": "Sterlin/TL",
    "jpy": "Dolar/JPY",
    "gbpusd": "Sterlin/Dolar",
    "sterlin dolar": "Sterlin/Dolar",
    "usdchf": "Dolar/İsviçre Frangı",
    "audusd": "Avustralya Doları/ABD Doları",
    "nzdusd": "Yeni Zelanda Doları/ABD Doları",
    "usdcad": "Dolar/Kanada Doları",
    "eurgbp": "Euro/Sterlin",
    "eurjpy": "Euro/Yen",
    "gbpjpy": "Sterlin/Yen",
    "bist100": "BIST 100",
    "bist 100": "BIST 100",
    "xu100": "BIST 100",
    "endeks": "BIST 100",
    "sp500": "S&P 500",
    "s&p500": "S&P 500",
    "s&p 500": "S&P 500",
    "s and p 500": "S&P 500",
    "nasdaq": "Nasdaq Composite",
    "nasdaq composite": "Nasdaq Composite",
    "nasdaq100": "Nasdaq 100",
    "nasdaq 100": "Nasdaq 100",
    "dow": "Dow Jones",
    "dow jones": "Dow Jones",
    "dax": "DAX",
    "ftse": "FTSE 100",
}
_CRYPTO_NAME_ALIASES = {
    "bitcoin": "BTC",
    "btc": "BTC",
    "ethereum": "ETH",
    "ether": "ETH",
    "eth": "ETH",
    "solana": "SOL",
    "sol": "SOL",
    "binance coin": "BNB",
    "bnb": "BNB",
    "ripple": "XRP",
    "xrp": "XRP",
    "cardano": "ADA",
    "ada": "ADA",
    "dogecoin": "DOGE",
    "doge": "DOGE",
    "avalanche": "AVAX",
    "avax": "AVAX",
    "shiba inu": "SHIB",
    "shiba": "SHIB",
    "pepe": "PEPE",
    "toncoin": "TON",
    "ton": "TON",
    "tron": "TRX",
    "trx": "TRX",
    "chainlink": "LINK",
    "link": "LINK",
    "polkadot": "DOT",
    "dot": "DOT",
    "litecoin": "LTC",
    "ltc": "LTC",
    "sui": "SUI",
}
_CRYPTO_QUOTES = ("USDT", "USDC", "FDUSD", "BTC", "ETH", "BNB", "TRY", "EUR")
_NAME_QUERY_STOP_WORDS = {
    "nasil", "ne", "durumda", "alinir", "mi", "mı", "olur", "bugun", "bugün",
    "fiyati", "fiyatı", "analiz", "hisse", "hissesi", "coin", "fiyat", "nedir",
    "bak", "lutfen", "lütfen", "please", "stock", "share", "price",
}
_BINANCE_CACHE: list[dict[str, Any]] = []
_BINANCE_CACHE_AT = 0.0
_BINANCE_LOCK = threading.Lock()
_BIST_LOOKUP = set(BIST_100_SYMBOLS) | set(BIST_PARTICIPATION_SYMBOLS)
_PARTICIPATION_CRYPTO = set(PARTICIPATION_CRYPTO_EXCLUSIONS)


@dataclass(frozen=True)
class ResolvedAsset:
    market: str
    symbol: str
    display_name: str
    data_symbol: str
    is_crypto: bool = False
    is_gram_gold: bool = False


def _normalize_query(value: str) -> str:
    translation = str.maketrans(
        {"ı": "i", "İ": "i", "ğ": "g", "Ğ": "g", "ü": "u", "Ü": "u",
         "ş": "s", "Ş": "s", "ö": "o", "Ö": "o", "ç": "c", "Ç": "c"}
    )
    value = value.translate(translation).casefold().replace("₺", " tl ")
    value = re.sub(r"[^a-z0-9.^=+$ ]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def _binance_tickers() -> list[dict[str, Any]]:
    global _BINANCE_CACHE, _BINANCE_CACHE_AT
    now = time.monotonic()
    if _BINANCE_CACHE and now - _BINANCE_CACHE_AT < 30:
        return _BINANCE_CACHE
    with _BINANCE_LOCK:
        now = time.monotonic()
        if _BINANCE_CACHE and now - _BINANCE_CACHE_AT < 30:
            return _BINANCE_CACHE
        response = requests.get(f"{BINANCE_BASE_URL}/api/v3/ticker/24hr", timeout=15)
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, list):
            raise RuntimeError("Binance returned an unexpected ticker response.")
        _BINANCE_CACHE = payload
        _BINANCE_CACHE_AT = now
        return _BINANCE_CACHE


def _crypto_symbol(query: str, tickers: list[dict[str, Any]]) -> str | None:
    candidate = re.sub(r"[^A-Z0-9]", "", query.upper())
    available = {str(item.get("symbol", "")) for item in tickers}
    if candidate in available:
        return candidate
    if not candidate:
        return None
    for quote in _CRYPTO_QUOTES:
        if candidate.endswith(quote) and len(candidate) > len(quote):
            return None
    pair = f"{candidate}USDT"
    return pair if pair in available else None


def _extract_symbol(text: str) -> str:
    skip = {
        "NASIL", "DURUMDA", "NE", "OLUR", "ALINIR", "MI", "Mİ", "BANA",
        "ANALIZ", "ANALİZ", "BAK", "LUTFEN", "LÜTFEN", "HISSE", "HİSSE",
        "COIN", "KRIPTO", "KRİPTO", "HANGI", "HANGİ", "FIRLAYACAK",
    }
    candidates = re.findall(r"(?<!\w)[A-Za-z][A-Za-z0-9.^=]{0,14}(?!\w)", text)
    for candidate in candidates:
        if candidate.upper() in skip:
            continue
        if candidate.isupper() or any(char.isdigit() for char in candidate) or any(
            char in candidate for char in ".^="
        ):
            return candidate
    return ""


def _search_company_name(query: str) -> ResolvedAsset | None:
    if not query:
        return None
    try:
        search = yf.Search(
            query,
            max_results=5,
            news_count=0,
            lists_count=0,
            timeout=10,
            raise_errors=False,
        )
        quotes = getattr(search, "quotes", [])
    except Exception as error:
        LOGGER.debug("Yahoo symbol search failed (%s).", type(error).__name__)
        return None
    for quote in quotes:
        symbol = str(quote.get("symbol", "")).strip()
        quote_type = str(quote.get("quoteType", "")).upper()
        if not symbol or quote_type not in {"EQUITY", "ETF", "INDEX", "CURRENCY", "FUTURE"}:
            continue
        market = "BIST" if symbol.upper().endswith(".IS") else (
            "Endeks" if quote_type == "INDEX" else "ABD"
        )
        return ResolvedAsset(market, symbol, quote.get("shortname") or symbol, symbol)
    return None


def resolve_asset(query: str) -> ResolvedAsset:
    """Resolve a natural-language name, Binance pair, or equity ticker."""
    normalized = _normalize_query(query)
    if not normalized:
        raise ValueError("Bir varlık adı veya sembolü belirtin.")

    canonical = _ALIASES.get(normalized)
    if canonical is None:
        for alias in sorted(_ALIASES, key=len, reverse=True):
            if re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", normalized):
                canonical = _ALIASES[alias]
                break
    if canonical:
        market, symbol = COMMODITY_FOREX_ASSETS[canonical]
        return ResolvedAsset(
            market, symbol, canonical, symbol, is_gram_gold=symbol == "GRAM_ALTIN"
        )

    symbol_candidate = _extract_symbol(query)
    if not symbol_candidate:
        company_query = " ".join(
            word for word in normalized.split() if word not in _NAME_QUERY_STOP_WORDS
        )
        crypto_name = _CRYPTO_NAME_ALIASES.get(company_query)
        if crypto_name:
            symbol_candidate = crypto_name
        else:
            company = _search_company_name(company_query)
            if company:
                return company

    raw_symbol = symbol_candidate or query.strip()
    symbol = raw_symbol.strip().upper()
    for name, (market, mapped_symbol) in COMMODITY_FOREX_ASSETS.items():
        if symbol == mapped_symbol:
            return ResolvedAsset(
                market, symbol, name, mapped_symbol,
                is_gram_gold=mapped_symbol == "GRAM_ALTIN",
            )
    if symbol.endswith(".IS"):
        bare = symbol[:-3]
        return ResolvedAsset("BIST", symbol, bare, symbol)
    if symbol.endswith("=X"):
        return ResolvedAsset("Emtia/Döviz", symbol, symbol, symbol)
    if symbol.startswith("^"):
        return ResolvedAsset("Endeks", symbol, symbol, symbol)

    tickers = _binance_tickers()
    crypto = _crypto_symbol(symbol, tickers)
    if crypto:
        base = next((crypto[:-len(quote)] for quote in _CRYPTO_QUOTES if crypto.endswith(quote)), crypto)
        return ResolvedAsset("Kripto", crypto, base, crypto, is_crypto=True)

    compact = re.sub(r"[^A-Z0-9]", "", symbol)
    if compact in _BIST_LOOKUP:
        return ResolvedAsset("BIST", f"{compact}.IS", compact, f"{compact}.IS")

    # Unknown bare tickers are checked against BIST before being treated as US/global.
    if re.fullmatch(r"[A-Z0-9]{2,6}", compact):
        try:
            bist_history = yf.Ticker(f"{compact}.IS").history(period="5d", interval="1d")
        except Exception:
            bist_history = pd.DataFrame()
        if bist_history is not None and not bist_history.empty:
            return ResolvedAsset("BIST", f"{compact}.IS", compact, f"{compact}.IS")

    global_symbol = symbol if any(char in symbol for char in ".^=") else compact
    return ResolvedAsset("ABD", global_symbol, global_symbol, global_symbol)


def _fetch_gram_gold(interval: str, api_key: str | None) -> pd.DataFrame:
    gold = fetch_market_data(Asset("Emtia/Döviz", "GC=F"), interval, api_key)
    fx = fetch_market_data(Asset("Emtia/Döviz", "USDTRY=X"), interval, api_key)
    gold = gold.add_suffix("_gold")
    fx = fx.add_suffix("_fx")
    joined = gold.join(fx, how="inner")
    if joined.empty:
        raise ValueError("Gram altın için ons ve USD/TRY fiyatları eşleştirilemedi.")
    divisor = GRAM_ALTIN_DIVISOR
    result = pd.DataFrame(index=joined.index)
    result["Open"] = joined["Open_gold"] * joined["Open_fx"] / divisor
    result["High"] = joined["High_gold"] * joined["High_fx"] / divisor
    result["Low"] = joined["Low_gold"] * joined["Low_fx"] / divisor
    result["Close"] = joined["Close_gold"] * joined["Close_fx"] / divisor
    result["Volume"] = joined["Volume_gold"]
    return result.dropna(subset=["Open", "High", "Low", "Close"])


def _interval_for_provider(interval: str) -> str:
    return {"1h": "60m", "60m": "60m", "5m": "5m", "15m": "15m"}.get(interval, interval)


def _get_24h_change(asset: ResolvedAsset, latest_price: float, crypto_ticker: dict[str, Any] | None) -> float:
    if crypto_ticker:
        try:
            return float(crypto_ticker["priceChangePercent"])
        except (KeyError, TypeError, ValueError):
            pass
    try:
        daily = yf.Ticker(asset.data_symbol).history(period="5d", interval="1d")
        if daily is not None and len(daily) >= 2:
            daily = _normalise_columns(daily)
            prior_close = float(daily["Close"].iloc[-2])
            if prior_close:
                return (latest_price / prior_close - 1) * 100
    except Exception as error:
        LOGGER.debug("Could not retrieve previous close for %s: %s", asset.symbol, error)
    return 0.0


def analyze_asset(
    query: str | ResolvedAsset,
    interval: str = "15m",
    participation_mode: bool = False,
    twelve_data_api_key: str | None = None,
) -> dict[str, Any]:
    asset = query if isinstance(query, ResolvedAsset) else resolve_asset(query)
    if participation_mode and asset.market == "BIST":
        symbol = asset.symbol.removesuffix(".IS").upper()
        if symbol not in set(BIST_PARTICIPATION_SYMBOLS):
            raise ValueError(f"{symbol} katılım filtresindeki BIST aday listesinde değil.")
    if participation_mode and asset.market == "ABD":
        if asset.symbol.upper() not in set(US_PARTICIPATION_SYMBOLS):
            raise ValueError(f"{asset.symbol} katılım filtresindeki ABD aday listesinde değil.")
    if participation_mode and asset.is_crypto:
        base = asset.symbol.removesuffix("USDT")
        if base in _PARTICIPATION_CRYPTO or any(
            keyword in base for keyword in ("DOGE", "SHIB", "PEPE", "FLOKI", "BONK", "MEME")
        ):
            raise ValueError(f"{asset.display_name} katılım filtresindeki aday listesinde yer almıyor.")

    candle_interval = _interval_for_provider(interval)
    candles = (
        _fetch_gram_gold(candle_interval, twelve_data_api_key)
        if asset.is_gram_gold
        else fetch_market_data(
            Asset(asset.market, asset.data_symbol), candle_interval, twelve_data_api_key
        )
    )
    if candles is None or candles.empty:
        raise ValueError(f"{asset.display_name} için fiyat geçmişi bulunamadı.")

    frame = add_indicators(candles)
    if len(frame) < 30:
        raise ValueError(f"{asset.display_name} analizi için yeterli mum verisi yok.")
    latest = frame.iloc[-1]
    close = float(latest["Close"])
    if not np.isfinite(close) or close <= 0:
        raise ValueError(f"{asset.display_name} için geçerli fiyat alınamadı.")
    ai_probability = predict_up_probability(frame)
    score, rocket = score_opportunity(frame, ai_probability)
    atr = float(latest["ATR"]) if pd.notna(latest["ATR"]) else close * 0.01
    crypto_ticker = None
    if asset.is_crypto:
        crypto_ticker = next(
            (row for row in _binance_tickers() if row.get("symbol") == asset.data_symbol),
            None,
        )
        if crypto_ticker and crypto_ticker.get("lastPrice"):
            close = float(crypto_ticker["lastPrice"])
        change_24h = _get_24h_change(asset, close, crypto_ticker)
        if asset.is_gram_gold or change_24h == 0:
            candles_per_day = {"5m": 288, "15m": 96, "60m": 24, "1h": 24}.get(
                interval, 24
            )
            if len(frame) > candles_per_day:
                previous_close = float(frame["Close"].iloc[-candles_per_day - 1])
                if previous_close:
                    change_24h = (close / previous_close - 1) * 100
    support = close - 1.5 * atr
    resistance = close + 1.5 * atr
    stop_loss = close - 1.5 * atr
    take_profit = close + 3 * atr
    vwap = float(latest["VWAP"]) if pd.notna(latest["VWAP"]) else None
    return {
        "market": asset.market,
        "symbol": asset.symbol,
        "display_name": asset.display_name,
        "price": close,
        "change_24h_pct": change_24h,
        "ema9": float(latest["EMA9"]),
        "ema21": float(latest["EMA21"]),
        "rsi": float(latest["RSI"]),
        "macd": float(latest["MACD"]),
        "macd_signal": float(latest["MACD_signal"]),
        "vwap": vwap,
        "volume_ratio": float(latest["Volume_Ratio"]),
        "bb_squeeze": bool(pd.notna(latest["BB_Squeeze"]) and latest["BB_Squeeze"]),
        "support": support,
        "resistance": resistance,
        "atr": atr,
        "stop_loss": stop_loss,
        "take_profit": take_profit,
        "ai_probability": ai_probability,
        "score": score,
        "rocket": rocket,
        "signal": "🚀 FIRLAYABİLİR" if rocket else ("İzle" if score >= 50 else "Bekle"),
        "last_candle": frame.index[-1],
    }


def _universe(market: str, participation_mode: bool) -> list[Asset]:
    market = market.casefold()
    if market in {"kripto", "crypto"}:
        return get_crypto_universe(participation_mode, limit=80)
    if market in {"bist", "hepsi"}:
        symbols = BIST_PARTICIPATION_SYMBOLS if participation_mode else BIST_100_SYMBOLS
        return [Asset("BIST", f"{symbol}.IS") for symbol in dict.fromkeys(symbols)]
    if market in {"abd", "us"}:
        symbols = US_PARTICIPATION_SYMBOLS if participation_mode else US_SP_NASDAQ_SYMBOLS
        return [Asset("ABD", symbol) for symbol in dict.fromkeys(symbols)]
    if market in {"emtia", "emtia/döviz", "emtia/doviz", "forex"}:
        return [
            Asset(asset_market, symbol)
            for name, (asset_market, symbol) in COMMODITY_FOREX_ASSETS.items()
            if name != "Gram Altın (TL/g)"
        ] + [Asset("Emtia/Döviz", "GRAM_ALTIN")]
    raise ValueError(f"Bilinmeyen piyasa: {market}")


def scan_market(
    markets: list[str],
    interval: str = "15m",
    participation_mode: bool = False,
    twelve_data_api_key: str | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Scan selected universes concurrently and return ranked results and errors."""
    assets_by_key: dict[tuple[str, str], Asset] = {}
    for market in markets:
        for asset in _universe(market, participation_mode):
            assets_by_key[(asset.market, asset.symbol)] = asset
    results: list[dict[str, Any]] = []
    errors: list[str] = []
    with ThreadPoolExecutor(max_workers=10) as executor:
        futures = {
            executor.submit(
                analyze_asset,
                ResolvedAsset(
                    market=asset.market,
                    symbol=asset.symbol,
                    display_name=asset.symbol,
                    data_symbol=asset.symbol,
                    is_crypto=asset.market == "Kripto",
                    is_gram_gold=asset.symbol == "GRAM_ALTIN",
                ),
                interval,
                participation_mode,
                twelve_data_api_key,
            ): asset
            for asset in assets_by_key.values()
        }
        for future in as_completed(futures):
            asset = futures[future]
            try:
                results.append(future.result())
            except Exception as error:
                LOGGER.info("Skipping %s after scan error: %s", asset.symbol, error)
                errors.append(f"{asset.symbol}: {error}")
    results.sort(key=lambda result: (result["score"], result["ai_probability"]), reverse=True)
    return results, errors
