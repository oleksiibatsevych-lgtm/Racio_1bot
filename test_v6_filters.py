# -*- coding: utf-8 -*-
"""Тести нових модулів v6.1: Anti-Tilt, Meta-ML, S/R live-фільтр, family-cap конфлюенс, purged walk-forward."""
import unittest

import numpy as np
import pandas as pd

import meta_filter as mf
import sr_levels
import strategy_engine as se
from quality_gate import AntiTiltGuard


class AntiTiltTests(unittest.TestCase):
    def rows(self, results, start_id=100):
        return [{"id": start_id - i, "result": r} for i, r in enumerate(results)]

    def test_pause_after_streak_and_no_retrigger_on_same_streak(self):
        g = AntiTiltGuard(max_loss_streak=3, pause_minutes=10)
        fetch = lambda n: self.rows(["LOSS", "LOSS", "LOSS", "WIN"])[:n]
        ok, reason = g.check(fetch, now_ts=1000.0)
        self.assertFalse(ok)
        self.assertTrue(reason.startswith("Anti-Tilt:"))
        ok, reason = g.check(fetch, now_ts=1100.0)
        self.assertFalse(ok)
        self.assertIn("пауза", reason)
        self.assertTrue(g.status(now_ts=1100.0)["paused"])
        ok, _ = g.check(fetch, now_ts=1000.0 + 601)
        self.assertTrue(ok, "та сама серія не має блокувати вдруге")
        fetch2 = lambda n: self.rows(["LOSS", "LOSS", "LOSS"], start_id=105)[:n]
        ok, _ = g.check(fetch2, now_ts=2000.0)
        self.assertFalse(ok, "нова серія має спрацювати")

    def test_win_breaks_streak_and_empty_ok(self):
        g = AntiTiltGuard(max_loss_streak=3, pause_minutes=10)
        self.assertTrue(g.check(lambda n: self.rows(["LOSS", "WIN", "LOSS", "LOSS"])[:n], now_ts=1.0)[0])
        self.assertTrue(g.check(lambda n: [], now_ts=1.0)[0])
        g.reset()
        self.assertFalse(g.status()["paused"])


class MetaFilterTests(unittest.TestCase):
    def make_rows(self, n, seed=1, signal=True):
        rng = np.random.default_rng(seed)
        rows = []
        for i in range(n):
            rsi = float(rng.uniform(10, 90))
            p_win = 0.75 if (rsi < 30 or rsi > 70) else 0.40
            win = rng.random() < p_win
            rows.append({"rsi": rsi, "adx": float(rng.uniform(10, 40)), "volatility_ratio": 1.0, "score": 2, "hour": int(rng.integers(0, 24)),
                         "expiration_mins": 15, "primary_tf": "5m", "signal_type": "CALL" if rng.random() < 0.5 else "PUT",
                         "divergence": "RANGE", "result": "WIN" if win else "LOSS"})
        return rows

    def test_features_shape_and_nan_safe(self):
        x = mf.row_to_features({"rsi": None, "adx": float("nan"), "primary_tf": "1h", "hour": 25})
        self.assertEqual(len(x), mf.NUM_FEATURES)
        self.assertTrue(all(np.isfinite(x)))

    def test_inactive_until_enough_trades(self):
        f = mf.MetaFilter(lambda n: self.make_rows(30), min_trades=120, min_prob=0.55)
        ok, prob, reason = f.evaluate({"rsi": 50, "adx": 20, "signal": "CALL", "tf": "5m"}, 10)
        self.assertTrue(ok)
        self.assertIsNone(prob)
        self.assertIn("30/120", f.status()["reason"] if f.status()["samples"] else reason)

    def test_learns_signal_and_rejects_weak_setups(self):
        rows = self.make_rows(900, seed=3)
        f = mf.MetaFilter(lambda n: rows, min_trades=120, min_prob=0.55)
        st = f.status(break_even=0.5405)
        self.assertTrue(st["active"], st)
        strong = {"rsi": 15, "adx": 25, "vol_ratio": 1.0, "confirmations": 2, "suggested_exp": 15, "tf": "5m", "signal": "CALL", "regime": "RANGE"}
        weak = dict(strong, rsi=50)
        ok_s, p_s, _ = f.evaluate(strong, 12)
        ok_w, p_w, _ = f.evaluate(weak, 12)
        self.assertGreater(p_s, p_w)
        self.assertTrue(ok_s)
        self.assertFalse(ok_w)

    def test_fetch_error_does_not_break(self):
        def boom(n):
            raise RuntimeError("db down")
        f = mf.MetaFilter(boom)
        self.assertTrue(f.evaluate({"signal": "CALL"}, 1)[0])


class SrLiveFilterTests(unittest.TestCase):
    def plan(self, res=None, sup=None):
        return {"ok": True, "ref_price": 1.1000, "local_support": {"price": sup} if sup else None, "local_resistance": {"price": res} if res else None,
                "global_support": None, "global_resistance": None}

    def test_veto_call_under_resistance_and_pass_breakout(self):
        cand = {"signal": "CALL", "atr": 0.0010, "current_price": 1.1000, "strategy": "REV_RSI14", "regime": "ANY"}
        ok, note = sr_levels.check_sr_live_filter(self.plan(res=1.10020), cand, 1.1000)
        self.assertFalse(ok)
        self.assertIn("вето", note)
        brk = dict(cand, strategy="DONCH_BRK_5M", regime="BREAKOUT")
        self.assertTrue(sr_levels.check_sr_live_filter(self.plan(res=1.10020), brk, 1.1000)[0])

    def test_veto_put_over_support_and_boost_notes(self):
        cand = {"signal": "PUT", "atr": 0.0010, "current_price": 1.1000, "strategy": "REV_BB3", "regime": "ANY"}
        ok, note = sr_levels.check_sr_live_filter(self.plan(sup=1.09980), cand, 1.1000)
        self.assertFalse(ok)
        call = dict(cand, signal="CALL")
        ok, note = sr_levels.check_sr_live_filter(self.plan(sup=1.09960), call, 1.1000)
        self.assertTrue(ok)
        self.assertIn("підтримка", note)

    def test_no_data_passes(self):
        self.assertEqual(sr_levels.check_sr_live_filter({"ok": False}, {"signal": "CALL"}, 1.0), (True, ""))
        self.assertEqual(sr_levels.check_sr_live_filter(None, {"signal": "CALL"}, 1.0), (True, ""))


def _cand(strategy, signal, adx=20.0, chop=50.0, weight=None):
    meta = se.STRATEGIES_META[strategy]
    return {"pair": "EUR/USD", "tf": meta["tf"], "tf_minutes": meta["tf_min"], "strategy": strategy, "category": meta["category"], "signal": signal,
            "adx": adx, "chop": chop, "weight": weight if weight is not None else meta["weight"], "priority": meta["priority"],
            "confirmations": 0, "regime": meta["regime"], "suggested_exp": meta["exp"], "tf_minutes_": meta["tf_min"], "vol_ratio": 1.0}


class ConfluenceTests(unittest.TestCase):
    def test_family_cap_limits_same_category_stack(self):
        mean_keys = [k for k, m in se.STRATEGIES_META.items() if m["category"] == "V2_MR"][:6]
        cands = [_cand(k, "CALL") for k in mean_keys]
        no_cap = se.resolve_confluence(cands, "CONC", 1.0, "FIX", family_cap=0, regime_weighting=False)[0][0]
        capped = se.resolve_confluence(cands, "CONC", 1.0, "FIX", family_cap=2.2, regime_weighting=False)[0][0]
        self.assertGreater(no_cap["confluence_score"], capped["confluence_score"])
        self.assertLessEqual(capped["confluence_score"], 2.2 + 1e-6)

    def test_diversity_beats_single_family(self):
        mean = [k for k, m in se.STRATEGIES_META.items() if m["category"] == "V2_MR"][:4]
        trend = [k for k, m in se.STRATEGIES_META.items() if m["regime"] == "TREND"][:2]
        same = se.resolve_confluence([_cand(k, "CALL") for k in mean], "CONC", 0.5, "FIX", family_cap=2.2, regime_weighting=False)[0][0]
        mixed = se.resolve_confluence([_cand(k, "CALL") for k in mean[:2] + trend], "CONC", 0.5, "FIX", family_cap=2.2, regime_weighting=False)[0][0]
        self.assertGreater(mixed["confluence_score"], same["confluence_score"] - 0.6)
        self.assertEqual(sorted(mixed["agreeing_categories"]), sorted({"V2_MR"} | {se.STRATEGIES_META[k]["category"] for k in trend}))

    def test_regime_weighting_demotes_reversion_in_strong_trend(self):
        rev = _cand("REV_RSI14", "CALL", adx=35.0, chop=35.0)
        trend_key = [k for k, m in se.STRATEGIES_META.items() if m["regime"] == "TREND"][0]
        trd = _cand(trend_key, "PUT", adx=35.0, chop=35.0)
        res, _ = se.resolve_confluence([rev, trd], "CONC", 0.1, "FIX", family_cap=2.2, regime_weighting=True)
        self.assertEqual(res[0]["signal"], "PUT")
        self.assertEqual(res[0]["regime_context"], "TREND")

    def test_tie_threshold_ind_and_empty(self):
        a = _cand("REV_RSI14", "CALL")
        b = _cand("REV_BB3", "PUT", weight=a["weight"])
        self.assertEqual(se.resolve_confluence([], "CONC")[0], [])
        res, reason = se.resolve_confluence([a, b], "CONC", 1.0, "FIX", family_cap=2.2, regime_weighting=False)
        self.assertEqual(res, [])
        self.assertIn("Конфлікт", reason)
        self.assertEqual(len(se.resolve_confluence([a, b], "IND", 1.0, "FIX")[0]), 2)


class WalkForwardTests(unittest.TestCase):
    def test_embargo_and_folds(self):
        import backtest as bt
        base = pd.Timestamp("2026-01-05 10:00")
        trades = [{"entry_time": base + pd.Timedelta(minutes=5 * i), "win": (i % 3 != 0)} for i in range(200)]
        folds = bt.compute_walk_forward_summary(trades, payout=0.85, embargo_min=60)
        self.assertEqual([f["frac_pct"] for f in folds], [60, 75])
        cut60 = trades[int(199 * 0.6)]["entry_time"] + pd.Timedelta(minutes=60)
        expected = sum(1 for t in trades if t["entry_time"] >= cut60)
        self.assertEqual(folds[0]["total"], expected)
        no_emb = bt.compute_walk_forward_summary(trades, payout=0.85, embargo_min=0)
        self.assertGreater(no_emb[0]["total"], folds[0]["total"])
        self.assertTrue(folds[0]["beats_be"])
        self.assertEqual(bt.compute_walk_forward_summary(trades[:20], 0.85), [])


if __name__ == "__main__":
    unittest.main()
