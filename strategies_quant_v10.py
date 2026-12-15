# -*- coding: utf-8 -*-
"""Однопарні стратегії V10: Garman-Klass Compression (§4) та 2 верифіковані стратегії Сорокіна."""
import numpy as np
import pandas as pd

V10_CATEGORIES = {
    "V10_QNT": "🚀 V10: Garman-Klass і Sorokin",
}

V10_META = {
    "QNT_GK_EXP_5M": {
        "title": "Garman-Klass Expansion 5m",
        "category": "V10_QNT",
        "tf": "5m",
        "tf_min": 5,
        "exp": 5,
        "htf": None,
        "regime": "BREAKOUT",
        "priority": 91,
        "weight": 1.20,
    },
    "SOROKIN_COMP_BRK_5M": {
        "title": "Sorokin Compression Brk 5m",
        "category": "V10_QNT",
        "tf": "5m",
        "tf_min": 5,
        "exp": 5,
        "htf": 15,
        "regime": "BREAKOUT",
        "priority": 92,
        "weight": 1.20,
    },
    "SOROKIN_SR_FLIP_5M": {
        "title": "Sorokin S/R Flip 5m",
        "category": "V10_QNT",
        "tf": "5m",
        "tf_min": 5,
        "exp": 5,
        "htf": 60,
        "regime": "PA",
        "priority": 91,
        "weight": 1.20,
    },
}


def _eval_gk_expansion(df: pd.DataFrame, ind: dict) -> np.ndarray:
    o, h, l, c = ind["o"], ind["h"], ind["l"], ind["c"]
    n = len(c)
    if n < 120:
        return np.zeros(n, dtype=np.int8)

    hl = np.log(np.maximum(h, 1e-9) / np.maximum(l, 1e-9))
    co = np.log(np.maximum(c, 1e-9) / np.maximum(o, 1e-9))
    gk_bar = 0.5 * (hl ** 2) - (2.0 * np.log(2.0) - 1.0) * (co ** 2)
    gk = np.sqrt(np.maximum(pd.Series(gk_bar).rolling(12, min_periods=12).mean().to_numpy(float), 0.0))
    pct = pd.Series(gk).rolling(500, min_periods=100).rank(pct=True).to_numpy(float) * 100.0

    low_vol = (pct < 15.0).astype(float)
    comp6 = pd.Series(low_vol).rolling(6, min_periods=6).sum().shift(1).to_numpy(float) >= 6.0
    hi12 = pd.Series(h).rolling(12, min_periods=12).max().shift(1).to_numpy(float)
    lo12 = pd.Series(l).rolling(12, min_periods=12).min().shift(1).to_numpy(float)
    dt_idx = pd.DatetimeIndex(ind["index"])
    utc_h = (dt_idx.tz_localize("UTC") if dt_idx.tz is None else dt_idx.tz_convert("UTC")).hour
    sess_ok = np.asarray((utc_h >= 7) & (utc_h < 21), dtype=bool)

    out = np.zeros(n, dtype=np.int8)
    call_m = sess_ok & comp6 & (c > hi12) & (c > o)
    put_m = sess_ok & comp6 & (c < lo12) & (c < o)
    out[call_m & ~put_m] = 1
    out[put_m & ~call_m] = -1
    return out


def _eval_sorokin_comp_brk(ind: dict, htf_trend: np.ndarray) -> np.ndarray:
    o, h, l, c, atr = ind["o"], ind["h"], ind["l"], ind["c"], ind["atr14"]
    n = len(c)
    out = np.zeros(n, dtype=np.int8)
    for i in range(25, n):
        if np.isnan(atr[i]) or atr[i] <= 0:
            continue
        w_h, w_l = h[i - 12 : i], l[i - 12 : i]
        res_lvl, sup_lvl = float(np.max(w_h)), float(np.min(w_l))
        span = res_lvl - sup_lvl
        if span < 0.8 * atr[i] or span > 5.5 * atr[i]:
            continue
        l1, l2, l3 = float(np.min(w_l[0:4])), float(np.min(w_l[4:8])), float(np.min(w_l[8:12]))
        h1, h2, h3 = float(np.max(w_h[0:4])), float(np.max(w_h[4:8])), float(np.max(w_h[8:12]))
        rng = max(h[i] - l[i], 1e-12)
        body = abs(c[i] - o[i])

        flat_top = abs(h1 - res_lvl) <= 0.65 * atr[i] or abs(h2 - res_lvl) <= 0.45 * atr[i]
        rising_lows = (l1 < l2 < l3) and ((l3 - l1) >= 0.25 * atr[i])
        if flat_top and rising_lows and (c[i] > res_lvl - 0.15 * atr[i]) and (c[i] > o[i]) and (body >= 0.35 * rng) and htf_trend[i] >= 0:
            out[i] = 1
            continue

        flat_bot = abs(l1 - sup_lvl) <= 0.65 * atr[i] or abs(l2 - sup_lvl) <= 0.45 * atr[i]
        falling_highs = (h1 > h2 > h3) and ((h1 - h3) >= 0.25 * atr[i])
        if flat_bot and falling_highs and (c[i] < sup_lvl + 0.15 * atr[i]) and (c[i] < o[i]) and (body >= 0.35 * rng) and htf_trend[i] <= 0:
            out[i] = -1
    return out


def _eval_sorokin_sr_flip(ind: dict, htf_trend: np.ndarray) -> np.ndarray:
    o, h, l, c, atr = ind["o"], ind["h"], ind["l"], ind["c"], ind["atr14"]
    sh, sl = ind.get("swing_hi20"), ind.get("swing_lo20")
    if sh is None or sl is None:
        return np.zeros(len(c), dtype=np.int8)
    n = len(c)
    out = np.zeros(n, dtype=np.int8)
    for i in range(25, n):
        if np.isnan(atr[i]) or atr[i] <= 0:
            continue
        rng = max(h[i] - l[i], 1e-12)
        lw = min(o[i], c[i]) - l[i]
        uw = h[i] - max(o[i], c[i])
        tol = 0.20 * atr[i]

        for k in range(2, 8):
            b = i - k
            lvl = sh[b]
            if np.isnan(lvl):
                continue
            if (c[b - 1] <= lvl) and (c[b] > lvl + 0.15 * atr[b]) and np.all(c[b : i] >= lvl - tol):
                if l[i] <= lvl + tol and c[i] > lvl and ((c[i] > o[i] and (c[i] >= o[i - 1] or lw >= 0.45 * rng)) or (lw >= 0.50 * rng)) and htf_trend[i] >= 0:
                    out[i] = 1
                    break
        if out[i] != 0:
            continue
        for k in range(2, 8):
            b = i - k
            lvl = sl[b]
            if np.isnan(lvl):
                continue
            if (c[b - 1] >= lvl) and (c[b] < lvl - 0.15 * atr[b]) and np.all(c[b : i] <= lvl + tol):
                if h[i] >= lvl - tol and c[i] < lvl and ((c[i] < o[i] and (c[i] <= o[i - 1] or uw >= 0.45 * rng)) or (uw >= 0.50 * rng)) and htf_trend[i] <= 0:
                    out[i] = -1
                    break
    return out


def eval_v10_strategy(df: pd.DataFrame, strategy_key: str, ind: dict, htf_trend: np.ndarray) -> np.ndarray:
    if strategy_key == "QNT_GK_EXP_5M":
        return _eval_gk_expansion(df, ind)
    if strategy_key == "SOROKIN_COMP_BRK_5M":
        return _eval_sorokin_comp_brk(ind, htf_trend)
    if strategy_key == "SOROKIN_SR_FLIP_5M":
        return _eval_sorokin_sr_flip(ind, htf_trend)
    return np.zeros(len(df), dtype=np.int8)
