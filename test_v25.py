# -*- coding: utf-8 -*-
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import calibration  # noqa: E402
import pipeline_backtest as pb  # noqa: E402
from tools.causality_check import check  # noqa: E402


def _trades(pair, strat, t_start, n, wins, step=3600):
    out = []
    for i in range(n):
        w = ((i + 1) * wins) // n > (i * wins) // n  # рівномірно розкидані перемоги (без довгих стріків)
        out.append({"t": t_start + i * step, "pair": pair, "strategy": strat, "tf": "5m", "signal": "CALL", "exp": 5,
                    "htf_regime": "TREND", "win": w, "win_dyn": w, "win_fix": w, "exp_map": {5: w}})
    return out


class OutcomeCost(unittest.TestCase):
    def test_tie_is_none(self):
        self.assertIsNone(pb._outcome("CALL", 1.0, 1.0))

    def test_cost_flips_marginal_win(self):
        self.assertTrue(pb._outcome("CALL", 1.0000, 1.00004, 0.0))
        self.assertFalse(pb._outcome("CALL", 1.0000, 1.00004, 0.00006))
        self.assertFalse(pb._outcome("PUT", 1.0000, 0.99996, 0.00006))
        self.assertTrue(pb._outcome("PUT", 1.0000, 0.9990, 0.00006))

    def test_pip_size(self):
        self.assertEqual(pb.pip_size("USD/JPY"), 0.01)
        self.assertEqual(pb.pip_size("EUR/USD"), 0.0001)


class BlindSelection(unittest.TestCase):
    def _split(self, trades):
        t0 = min(x["t"] for x in trades)
        t1 = max(x["t"] for x in trades)
        return t0, t1

    def test_oos_only_edge_is_not_approved(self):
        day = 86400
        base = 1_700_000_000
        # train: 45% WR (відсіюється), OOS: 90% WR. Старий код схвалював за повною вибіркою.
        tr = _trades("EUR/USD", "S_TRAIN_BAD", base, 60, 27, step=int(day * 0.8))
        oo = _trades("EUR/USD", "S_TRAIN_BAD", base + 80 * day, 40, 36, step=day // 2)
        # шумовий сегмент, щоб діапазон часу був широким
        sel = pb.select_segments(tr + oo, payout=0.85, wf_mode=True, bt_tier="v24")
        row = [r for r in sel["pair_rows"] if r["strategy"] == "S_TRAIN_BAD"][0]
        self.assertFalse(row["approved"], row)
        self.assertLess(row["sel_wr"], 50.0)

    def test_train_edge_is_approved_and_oos_reported(self):
        day = 86400
        base = 1_700_000_000
        tr = _trades("EUR/USD", "S_GOOD", base, 60, 39, step=int(day * 0.8))
        oo = _trades("EUR/USD", "S_GOOD", base + 80 * day, 40, 22, step=day // 2)
        sel = pb.select_segments(tr + oo, payout=0.85, wf_mode=True, bt_tier="v24")
        row = [r for r in sel["pair_rows"] if r["strategy"] == "S_GOOD"][0]
        self.assertTrue(row["approved"], row)
        self.assertGreater(row["oos_total"], 0)
        self.assertTrue(sel["blind_oos"])


class Calibration(unittest.TestCase):
    def test_break_even(self):
        self.assertAlmostEqual(calibration.break_even(0.85), 0.5405, places=3)

    def test_monotonic_flag(self):
        rows = [{"confidence": 50, "result": "WIN"}] * 15 + [{"confidence": 50, "result": "LOSS"}] * 15 \
            + [{"confidence": 80, "result": "WIN"}] * 10 + [{"confidence": 80, "result": "LOSS"}] * 20
        cal = calibration.build_calibration(rows)
        self.assertFalse(cal["monotonic"])
        self.assertIn("не", calibration.format_calibration(cal))


class Causality(unittest.TestCase):
    def test_sample_strategies_do_not_repaint(self):
        import strategy_engine as se
        keys = set(list(se.STRATEGIES_META)[:12])
        checked, bad, _ = check(keys, n_bars=700, cuts=3)
        self.assertEqual(bad, {}, bad)


if __name__ == "__main__":
    unittest.main()
