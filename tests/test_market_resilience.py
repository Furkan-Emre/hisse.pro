import os
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import requests

import market_engine
import telegram_asistan
from ai_firsat_tam_surum import Asset


def _candles(rows=120):
    index = pd.date_range("2026-01-01", periods=rows, freq="15min", tz="UTC")
    close = 100 + np.linspace(0, 5, rows)
    return pd.DataFrame(
        {
            "Open": close - 0.1,
            "High": close + 1,
            "Low": close - 1,
            "Close": close,
            "Volume": np.arange(rows) + 100,
        },
        index=index,
    )


class TelegramChatIntentTests(unittest.TestCase):
    def test_naber_uses_chat_response_without_resolving_a_symbol(self):
        with (
            patch.dict(os.environ, {}, clear=True),
            patch.object(telegram_asistan, "resolve_asset") as resolve,
            patch.object(telegram_asistan, "_send_message") as send,
        ):
            telegram_asistan._process_user_message(10, 20, "naber")

        resolve.assert_not_called()
        self.assertIn("Merhaba!", send.call_args.args[1])

    def test_greetings_and_general_questions_are_routed_to_gemini(self):
        for text in ("naber nasılsın?", "Hisse nasıl seçilir?"):
            with (
                patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}, clear=True),
                patch.object(telegram_asistan, "resolve_asset") as resolve,
                patch.object(telegram_asistan, "_gemini_reply", return_value="Gemini cevabı") as gemini,
                patch.object(telegram_asistan, "_send_message") as send,
            ):
                telegram_asistan._process_user_message(10, 22, text)

            resolve.assert_not_called()
            gemini.assert_called_once_with(text, "")
            self.assertEqual(send.call_args.args[1], "Gemini cevabı")

    def test_general_question_uses_chat_response_without_symbol_lookup(self):
        with (
            patch.dict(os.environ, {}, clear=True),
            patch.object(telegram_asistan, "resolve_asset") as resolve,
            patch.object(telegram_asistan, "_send_message") as send,
        ):
            telegram_asistan._process_user_message(10, 21, "Hisse nasıl seçilir?")

        resolve.assert_not_called()
        self.assertIn("Merhaba!", send.call_args.args[1])

    def test_single_asset_in_participation_mode_is_analyzed_with_warning(self):
        asset = market_engine.ResolvedAsset("ABD", "UNLISTED", "UNLISTED", "UNLISTED")
        with (
            patch.object(market_engine, "fetch_market_data", return_value=_candles()),
            patch.object(market_engine, "_get_24h_change", return_value=1.2),
            patch.object(market_engine, "predict_up_probability", return_value=61.0),
            patch.object(market_engine, "score_opportunity", return_value=(70, False)),
        ):
            result = market_engine.analyze_asset(asset, participation_mode=True)

        self.assertTrue(result["participation_warning"])
        message = telegram_asistan._format_analysis(result, participation_mode=True)
        self.assertIn("Katılım aday listesinde bulunmamaktadır", message)


class MarketDataFallbackTests(unittest.TestCase):
    def test_yahoo_chart_tries_backup_host_and_parses_ohlcv(self):
        timestamps = [1767225600, 1767226500]
        payload = {
            "chart": {
                "result": [
                    {
                        "timestamp": timestamps,
                        "indicators": {
                            "quote": [
                                {
                                    "open": [10, 11],
                                    "high": [12, 13],
                                    "low": [9, 10],
                                    "close": [11, 12],
                                    "volume": [100, 200],
                                }
                            ]
                        },
                    }
                ],
                "error": None,
            }
        }
        response = unittest.mock.Mock()
        response.json.return_value = payload
        response.raise_for_status.return_value = None
        with (
            patch.object(
                market_engine.requests,
                "get",
                side_effect=[requests.ConnectionError("query1 unavailable"), response],
            ) as get,
        ):
            frame = market_engine._fetch_yahoo_chart(Asset("ABD", "TEST"), "15m")

        self.assertEqual(len(frame), 2)
        self.assertEqual(float(frame["Close"].iloc[-1]), 12)
        self.assertEqual(
            get.call_args_list[0].kwargs["params"],
            {"interval": "15m", "range": "5d"},
        )
        self.assertIn("Chrome", get.call_args_list[0].kwargs["headers"]["User-Agent"])
        self.assertIn("query2.finance.yahoo.com", get.call_args_list[1].args[0])

    def test_dollar_uses_binance_usdttry_after_yahoo_failure(self):
        with (
            patch.object(
                market_engine, "_fetch_yahoo_chart", side_effect=RuntimeError("Yahoo blocked")
            ),
            patch.object(market_engine, "_fetch_binance_klines", return_value=_candles()) as klines,
            patch.object(market_engine, "_fetch_binance_live_price", return_value=40.5),
            patch.object(market_engine, "_legacy_fetch_market_data") as yfinance,
        ):
            frame = market_engine.fetch_market_data(Asset("Emtia/Döviz", "USDTRY=X"), "15m")

        klines.assert_called_once_with("USDTTRY", "15m")
        yfinance.assert_not_called()
        self.assertEqual(float(frame["Close"].iloc[-1]), 40.5)

    def test_gram_gold_uses_binance_paxg_and_usdttry_cross(self):
        with (
            patch.object(
                market_engine, "_fetch_yahoo_chart", side_effect=RuntimeError("Yahoo blocked")
            ),
            patch.object(
                market_engine, "_fetch_binance_klines",
                side_effect=[_candles(), _candles()],
            ) as klines,
            patch.object(
                market_engine, "_fetch_binance_live_price",
                side_effect=[2000.0, 30.0],
            ),
            patch.object(market_engine, "_legacy_fetch_market_data") as yfinance,
        ):
            frame = market_engine._fetch_gram_gold("15m", None)

        self.assertEqual(
            [call.args[0] for call in klines.call_args_list],
            ["PAXGUSDT", "USDTTRY"],
        )
        yfinance.assert_not_called()
        self.assertAlmostEqual(
            float(frame["Close"].iloc[-1]),
            2000.0 * 30.0 / market_engine.GRAM_ALTIN_DIVISOR,
        )

    def test_twelve_data_is_attempted_before_yahoo_chart(self):
        with (
            patch.object(market_engine, "_fetch_twelve_data", return_value=_candles()) as twelve,
            patch.object(market_engine, "_fetch_yahoo_chart") as yahoo,
        ):
            frame = market_engine.fetch_market_data(
                Asset("BIST", "THYAO.IS"), "15m", "test-api-key"
            )

        self.assertFalse(frame.empty)
        twelve.assert_called_once()
        yahoo.assert_not_called()

    def test_yfinance_is_last_resort_after_yahoo_endpoints_fail(self):
        with (
            patch.object(
                market_engine, "_fetch_yahoo_chart", side_effect=RuntimeError("Yahoo blocked")
            ),
            patch.object(
                market_engine, "_legacy_fetch_market_data", return_value=_candles()
            ) as yfinance,
        ):
            frame = market_engine.fetch_market_data(Asset("ABD", "AAPL"), "1h")

        self.assertFalse(frame.empty)
        yfinance.assert_called_once_with(Asset("ABD", "AAPL"), "1h", None)


if __name__ == "__main__":
    unittest.main()
