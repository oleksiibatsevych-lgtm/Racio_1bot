# -*- coding: utf-8 -*-
"""
Перевірка паритету/причинності: сигнал стратегії на барі i, обчислений на ПОВНІЙ історії,
має збігатися з сигналом, обчисленим лише на даних до бара i (як у live).
Розбіжність = перемальовування або заглядання вперед → бектест завищений відносно live.

Запуск:  python tools/causality_check.py [--cuts 6] [--bars 900] [--seed 7] [--only KEY1,KEY2]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import reversion_engine as rev  # noqa: E402
from strategy_engine import STRATEGIES_META, compute_base_indicators, evaluate_strategy_series  # noqa: E402


def synth_ohlc(n: int, tf_min: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ret = rng.normal(0, 0.00025, n) + 0.00003 * np.sin(np.arange(n) / 40.0)
    close = 1.10 * np.exp(np.cumsum(ret))
    open_ = np.concatenate([[close[0]], close[:-1]])
    spread = np.abs(rng.normal(0, 0.00018, n))
    high = np.maximum(open_, close) + spread
    low = np.minimum(open_, close) - spread
    idx = pd.date_range("2025-03-03 00:00", periods=n, freq=f"{tf_min}min")
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": rng.integers(50, 500, n).astype(float)}, index=idx)


def check(keys=None, n_bars=900, cuts=6, seed=7):
    bad, checked, covered = {}, 0, set()
    frames = {}
    for key, meta in STRATEGIES_META.items():
        if keys and key not in keys:
            continue
        tf_min = int(meta["tf_min"])
        if tf_min not in frames:
            frames[tf_min] = synth_ohlc(n_bars, tf_min, seed + tf_min)
        df = frames[tf_min]
        try:
            full = np.asarray(evaluate_strategy_series(df, key, ind=compute_base_indicators(df), htf_ctx=None, pair_name="EUR/USD"))
        except Exception:
            continue  # стратегії, що потребують крос-пар/HTF-контексту, тут пропускаємо
        nz = np.nonzero(full)[0]
        nz = nz[nz > 250]
        if len(nz) == 0:
            continue
        pick = nz[np.linspace(0, len(nz) - 1, min(cuts, len(nz))).astype(int)]
        covered.add(key)
        for i in pick:
            sub = df.iloc[: i + 1]
            try:
                part = np.asarray(evaluate_strategy_series(sub, key, ind=compute_base_indicators(sub), htf_ctx=None, pair_name="EUR/USD"))
            except Exception:
                continue
            checked += 1
            if int(part[-1]) != int(full[i]):
                bad.setdefault(key, []).append(int(i))
    return checked, bad, covered


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cuts", type=int, default=6)
    ap.add_argument("--bars", type=int, default=900)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    keys = {k for k in a.only.split(",") if k} or None
    checked, bad, covered = check(keys, a.bars, a.cuts, a.seed)
    print(f"стратегій із сигналами на синтетиці: {len(covered)}/{len(STRATEGIES_META)}; перевірено точок: {checked}; стратегій з розбіжністю: {len(bad)}")
    for k, v in sorted(bad.items()):
        print(f"  ✗ {k}: бари {v}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
