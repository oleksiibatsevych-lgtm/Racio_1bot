import unittest
from datetime import datetime
from unittest.mock import Mock, patch

import bot
import manual_queue
import telegram_views as views


class FakeTime:
    def __init__(self, start):
        self.now = float(start)

    def clock(self):
        return self.now

    def wait(self, event, seconds):
        self.now += seconds


class QueueTests(unittest.TestCase):
    def run_queue(self, results, wait_min=5, start=600 + 130):
        fake = FakeTime(start)
        queue = manual_queue.ManualQueue(clock=fake.clock, wait=fake.wait)
        calls, done, waits = [], [], []

        def attempt():
            calls.append(fake.now)
            return (len(calls) >= results, "text")

        queue.run("k", wait_min, attempt, waits.append, lambda *a: done.append(a))
        self.assertFalse(queue.active("k"))
        return calls, done, waits

    def test_immediate_signal_does_not_wait(self):
        calls, done, waits = self.run_queue(1)
        self.assertEqual((len(calls), waits, done), (1, [], [(True, "text", False)]))

    def test_waits_for_candle_closes_until_next_5m(self):
        calls, done, waits = self.run_queue(10**9)
        self.assertEqual(waits, [900])
        self.assertIn(905.0, calls)
        self.assertLessEqual(calls[-1], 900 + 25)
        self.assertEqual(done, [(False, "text", True)])

    def test_zero_wait_means_single_attempt(self):
        calls, done, waits = self.run_queue(10**9, wait_min=0)
        self.assertEqual((len(calls), waits), (1, []))

    def test_cancel_stops_waiting(self):
        queue = manual_queue.ManualQueue(clock=lambda: 730.0, wait=lambda event, seconds: queue.cancel("k"))
        done = Mock()
        queue.run("k", 5, lambda: (False, ""), lambda ts: None, done)
        done.assert_not_called()


class CardTests(unittest.TestCase):
    def test_no_strategy_names_and_big_expiry(self):
        cand = {"strategy": "REV_RSI14", "signal": "CALL", "suggested_exp": 15, "exp_mode": "DYN",
                "agreeing_strategies": ["REV_RSI14", "REV_BB3"], "opposing_strategies": []}
        text = views.signal_card("EUR/USD", cand, 1.2, datetime(2026, 1, 2, 12, 0))
        self.assertNotIn("REV_", text)
        self.assertIn("ЕКСПІРАЦІЯ: 15 ХВИЛИН", text)
        self.assertIn(views.big_digits(15), text)
        self.assertIn("2 за", text)


class ToggleTests(unittest.TestCase):
    def test_every_toggle_has_a_button_and_is_saved(self):
        store = {}
        db = Mock()
        db.get_all_bot_settings.side_effect = lambda: dict(store)
        db.set_bot_setting.side_effect = lambda k, v: store.__setitem__(k, v)
        with patch.object(bot, "database", db), patch.object(bot, "require_admin", lambda u: True), \
                patch.object(bot, "InlineKeyboardMarkup", lambda rows: rows), \
                patch.object(bot, "InlineKeyboardButton", lambda text, callback_data: (text, callback_data)):
            data = [b[1] for row in bot.toggles_keyboard() for b in row]
            for key in bot.TOGGLES:
                self.assertIn(f"tgl|{key}", data)
                before = bot._get_runtime_settings()[key]
                update = Mock()
                update.callback_query.data = f"tgl|{key}"
                bot.handle_callback(update, None)
                self.assertEqual(bot._get_runtime_settings()[key], not before)
            for value in (0, 15, 5):
                update = Mock()
                update.callback_query.data = f"set_queue|{value}"
                bot.handle_callback(update, None)
                self.assertEqual(bot._get_runtime_settings()["queue_wait"], value)

    def test_news_toggle_off_skips_calendar(self):
        with patch.object(bot, "is_high_impact_news_time", Mock(return_value=(True, "x"))):
            self.assertFalse(bot._news_block("EUR/USD", {"news_filter": False, "news_blackout_mins": 15})[0])
            self.assertTrue(bot._news_block("EUR/USD", {"news_filter": True, "news_blackout_mins": 15})[0])


class ManualScanFlowTests(unittest.TestCase):
    def test_scan_button_edits_message_with_result(self):
        with patch.object(bot, "bot", Mock()) as tg, patch.object(bot, "_get_runtime_settings", lambda: {"queue_wait": 0, "timezone": "UTC"}), \
                patch.object(bot, "analyze_single_pair_report", Mock(return_value="✅ готово")):
            bot._run_manual_scan(1, 2, "EUR/USD")
            self.assertEqual(tg.edit_message_text.call_args.kwargs["text"], "✅ готово")


if __name__ == "__main__":
    unittest.main()
