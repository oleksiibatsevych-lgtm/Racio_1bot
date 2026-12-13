# -*- coding: utf-8 -*-
import unittest

import numpy as np
import pandas as pd

import pipeline_backtest as pb
from strategy_engine import generate_all_candidates, load_all_strategy_config


def _walk(seed, days=12):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-01-05", periods=days * 1440, freq="1min")
    idx = idx[idx.weekday < 5]
    n = len(idx)
    path = 1.1 + np.cumsum(rng.normal(0, 0.00008 / np.sqrt(12), (n, 12)).ravel()).reshape(n, 12)
    o = np.r_[1.1, path[:-1, -1]]
    return pd.DataFrame({"open": o, "close": path[:, -1], "high": np.maximum(o, path.max(1)), "low": np.minimum(o, path.min(1)), "volume": 1.0}, index=idx)


class PipelineTests(unittest.TestCase):
    def test_candidates_match_live_generator(self):
        status = load_all_strategy_config("strategies_config.json")
        df = _walk(3)
        data = pb.PairData("EUR/USD", df, status)
        times = data.fresh_times()
        self.assertGreater(len(times), 50)
        frames = {"1m": df}
        for name, m in pb.TIMEFRAMES[1:]:
            frames[name] = pb._resample(df, m)
        for ts in np.random.default_rng(1).choice(times[len(times) // 2:], 25, replace=False):
            now = pb._ts(int(ts) + pb.SCAN_LAG_SEC)
            cut = {k: f[f.index + pd.Timedelta(minutes=m) <= now].tail(1500) for (k, m), f in zip(pb.TIMEFRAMES, [frames[k] for k, _ in pb.TIMEFRAMES])}
            live = {(c["strategy"], c["signal"]) for c in generate_all_candidates("EUR/USD", cut, now, dict(status))}
            mine = {(c["strategy"], c["signal"]) for c in data.candidates_at(int(ts))}
            self.assertEqual(live, mine)

    def test_selection_needs_new_data_edge(self):
        rng = np.random.default_rng(5)
        trades = [{"t": i * 600, "pair": "EUR/USD", "strategy": f"S{i % 40}", "tf": "5m", "signal": "CALL", "exp": 10,
                   "win": bool(rng.random() < 0.5), "win_ideal": True} for i in range(6000)]
        sel = pb.select_segments(trades, 0.85)
        self.assertFalse(sel["passed"] and sel["approved"] == [])
        wins, total = sel["honest"]
        if total:
            self.assertLess(wins / total, 0.62)

    def test_delay_price_between_open_and_close(self):
        df = _walk(4, 3)
        d = pb.PairData("EUR/USD", df, {"regime_filter": True})
        self.assertAlmostEqual(d.price(10, 0), d.open1[10])
        self.assertAlmostEqual(d.price(10, 60), d.close1[10])


    def test_best_expiry_selection(self):
        trades = [
            {"t": i * 600, "pair": "EUR/USD", "strategy": "CORE_MR_5M", "tf": "5m", "signal": "CALL", "exp": 10,
             "win": True, "win_ideal": True, "win_dyn": (i % 5 != 0), "win_fix": (i % 2 == 0)}
            for i in range(40)
        ]
        sel = pb.select_segments(trades, 0.85)
        self.assertEqual(sel["best_expiry"].get("EUR/USD|CORE_MR_5M"), "DYN")


if __name__ == "__main__":
    unittest.main()
