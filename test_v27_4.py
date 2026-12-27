import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bot  # noqa: E402


class V274(unittest.TestCase):
    def test_best_exp_min_reaches_live(self):
        raw = json.dumps({"items": [["EUR/USD", "X"]], "best_exp_min": {"EUR/USD|X": 45}})
        with mock.patch.object(bot.database, "get_all_bot_settings", return_value={"approved_segments": raw}):
            self.assertEqual(bot._approved_info()["best_exp_min"], {"EUR/USD|X": 45})

    def test_threshold(self):
        self.assertEqual(bot.AUTO_DISABLE_WR_THRESHOLD, 0.48)

    def test_toggles_restore(self):
        key = next(iter(bot.strategies_status))
        old = bot.strategies_status[key]
        with mock.patch.object(bot.database, "get_bot_setting", return_value=json.dumps({key: not old})):
            bot._restore_strategies_status()
        self.assertEqual(bot.strategies_status[key], not old)
        bot.strategies_status[key] = old

    def test_migration(self):
        key = next(iter(bot.strategies_status))
        db = bot.database
        with mock.patch.object(db, "get_bot_setting", return_value=None), \
             mock.patch.object(db, "get_all_bot_settings", return_value={}), \
             mock.patch.object(db, "set_bot_setting") as setting, \
             mock.patch.object(db, "migrate_auto_disable_threshold", return_value=[("PAIR", "EUR/USD", key)]) as mig:
            bot._migrate_auto_disable_48()
        mig.assert_called_once_with(0.48, approved_pairs=None)
        setting.assert_any_call("wr_threshold", "0.48")
        setting.assert_any_call("auto_disable_48_applied", "1")


if __name__ == "__main__":
    unittest.main()
