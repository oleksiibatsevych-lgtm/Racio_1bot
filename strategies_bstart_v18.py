# -*- coding: utf-8 -*-
"""
V18 Full-Test Pack:
- @binarystart strategies (1-shot signals, strictly NO Martingale)
- Sorokin FVG strategies (--no-recovery)
All calculations are strictly causal (no lookahead).
"""
import numpy as np
import pandas as pd

BSTART_CATEGORIES = {
    "BSTART_V18": "🧪 Тестові (@binarystart + Sorokin FVG)",
}

BSTART_META = {
    "BSTART_7STEPS_1M": {
        "title": "BS 7 Ступеней (без март.) 1m",
        "category": "BSTART_V18", "tf": "1m", "tf_min": 1, "exp": 1,
        "htf": None, "regime": "TREND", "priority": 80, "weight": 0.90,
    },
    "BSTART_4CANDLES_1M": {
        "title": "BS 4 Свічі (без март.) 1m",
        "category": "BSTART_V18", "tf": "1m", "tf_min": 1, "exp": 1,
        "htf": None, "regime": "RANGE", "priority": 80, "weight": 0.90,
    },
    "BSTART_OSENILO_1M": {
        "title": "BS Осенило SMA10/20 1m",
        "category": "BSTART_V18", "tf": "1m", "tf_min": 1, "exp": 1,
        "htf": None, "regime": "TREND", "priority": 82, "weight": 0.95,
    },
    "BSTART_OSENILO_5M": {
        "title": "BS Осенило SMA10/20 5m",
        "category": "BSTART_V18", "tf": "5m", "tf_min": 5, "exp": 5,
        "htf": None, "regime": "TREND", "priority": 84, "weight": 1.00,
    },
    "BSTART_CONCEPT_1M": {
        "title": "BS Концепція BB+PA (no JPY) 1m",
        "category": "BSTART_V18", "tf": "1m", "tf_min": 1, "exp": 2,
        "htf": None, "regime": "RANGE", "priority": 82, "weight": 0.95,
    },
    "SOROKIN_FVG_FILL_3M": {
        "title": "Sorokin FVG Fill 3m",
        "category": "BSTART_V18", "tf": "3m", "tf_min": 3, "exp": 3,
        "htf": None, "regime": "PA", "priority": 83, "weight": 1.00,
    },
    "SOROKIN_FVG_REB_5M": {
        "title": "Sorokin FVG Rebound 5m",
        "category": "BSTART_V18", "tf": "5m", "tf_min": 5, "exp": 5,
        "htf": None, "regime": "PA", "priority": 83, "weight": 1.00,
    },
}


def _prev(arr: np.ndarray, k: int = 1) -> np.ndarray:
    out = np.full_like(arr, np.nan, dtype=float)
    if len(arr) > k:
        out[k:] = arr[:-k]
    return out


def _sig(bull: np.ndarray, bear: np.ndarray) -> np.ndarray:
    b1 = np.nan_to_num(bull, nan=False).astype(bool)
    b2 = np.nan_to_num(bear, nan=False).astype(bool)
    out = np.zeros(len(b1), dtype=np.int8)
    out[b1 & ~b2] = 1
    out[b2 & ~b1] = -1
    return out


def eval_bstart_strategy(df: pd.DataFrame, strategy_key: str, ind: dict, pair_name: str = "") -> np.ndarray:
    o, h, l, c = ind["o"], ind["h"], ind["l"], ind["c"]
    n = len(c)
    if n < 30:
        return np.zeros(n, dtype=np.int8)
    rng = np.maximum(h - l, 1e-12)
    body = np.abs(c - o)
    non_doji = (body / rng) >= 0.35

    if strategy_key == "BSTART_7STEPS_1M":
        p_green = _prev(c, 1) > _prev(o, 1)
        p_red = _prev(c, 1) < _prev(o, 1)
        p_nd = _prev(non_doji.astype(float), 1) > 0.5
        call_m = p_green & p_nd & (c > _prev(c, 1)) & (c > o)
        put_m = p_red & p_nd & (c < _prev(c, 1)) & (c < o)
        return _sig(call_m, put_m)

    if strategy_key == "BSTART_4CANDLES_1M":
        red = (c < o) & non_doji
        green = (c > o) & non_doji
        red4 = red & (_prev(red.astype(float), 1) > 0.5) & (_prev(red.astype(float), 2) > 0.5) & (_prev(red.astype(float), 3) > 0.5)
        grn4 = green & (_prev(green.astype(float), 1) > 0.5) & (_prev(green.astype(float), 2) > 0.5) & (_prev(green.astype(float), 3) > 0.5)
        step_dn = (c < _prev(c, 1)) & (_prev(c, 1) < _prev(c, 2))
        step_up = (c > _prev(c, 1)) & (_prev(c, 1) > _prev(c, 2))
        return _sig(red4 & step_dn, grn4 & step_up)

    if strategy_key in ("BSTART_OSENILO_1M", "BSTART_OSENILO_5M"):
        s10 = pd.Series(c).rolling(10, min_periods=10).mean().to_numpy(float)
        s20 = pd.Series(c).rolling(20, min_periods=20).mean().to_numpy(float)
        slope = s10 - _prev(s10, 2)
        atr = ind.get("atr14")
        if atr is None:
            atr = pd.Series(rng).rolling(14, min_periods=14).mean().to_numpy(float)
        min_slope = 0.05 * np.nan_to_num(atr, nan=0.0)
        not_both = ~((np.minimum(o, c) < np.minimum(s10, s20)) & (np.maximum(o, c) > np.maximum(s10, s20)))
        call_m = non_doji & not_both & (slope > min_slope) & (s10 > s20) & (c > o) & (l > s10)
        put_m = non_doji & not_both & (slope < -min_slope) & (s10 < s20) & (c < o) & (h < s10)
        return _sig(call_m, put_m)

    if strategy_key == "BSTART_CONCEPT_1M":
        if "JPY" in str(pair_name).upper():
            return np.zeros(n, dtype=np.int8)
        mid = pd.Series(c).rolling(20, min_periods=20).mean().to_numpy(float)
        std = pd.Series(c).rolling(20, min_periods=20).std().to_numpy(float)
        bb_up = mid + 2.0 * std
        bb_lo = mid - 2.0 * std
        p_o, p_c, p_h, p_l = _prev(o, 1), _prev(c, 1), _prev(h, 1), _prev(l, 1)
        bull_eng = (p_c < p_o) & (c > o) & (c >= p_o) & (o <= p_c)
        bear_eng = (p_c > p_o) & (c < o) & (c <= p_o) & (o >= p_c)
        atr = ind.get("atr14")
        tol = 0.15 * np.nan_to_num(atr, nan=0.0) if atr is not None else 0.15 * rng
        tweezer_lo = (np.abs(l - p_l) <= tol) & (c > o) & (p_c < p_o)
        tweezer_hi = (np.abs(h - p_h) <= tol) & (c < o) & (p_c > p_o)
        near_lo = (l <= bb_lo) | (p_l <= bb_lo)
        near_hi = (h >= bb_up) | (p_h >= bb_up)
        return _sig(near_lo & (bull_eng | tweezer_lo), near_hi & (bear_eng | tweezer_hi))

    if strategy_key == "SOROKIN_FVG_FILL_3M":
        # Bullish FVG: low[i] > high[i-2], pullback into gap -> continuation up
        h2, l2 = _prev(h, 2), _prev(l, 2)
        h3, l3 = _prev(h, 3), _prev(l, 3)
        bull_gap = (_prev(l, 1) > h3) & (l <= _prev(l, 1)) & (l >= h3) & (c > o)
        bear_gap = (_prev(h, 1) < l3) & (h >= _prev(h, 1)) & (h <= l3) & (c < o)
        return _sig(bull_gap & non_doji, bear_gap & non_doji)

    if strategy_key == "SOROKIN_FVG_REB_5M":
        # Rebound off fresh FVG edge
        h2, l2 = _prev(h, 2), _prev(l, 2)
        bull_fvg = (_prev(l, 1) > h2) & (c < o) & (l <= _prev(l, 1)) & (c >= h2)
        bear_fvg = (_prev(h, 1) < l2) & (c > o) & (h >= _prev(h, 1)) & (c <= l2)
        return _sig(bear_fvg & non_doji, bull_fvg & non_doji)

    return np.zeros(n, dtype=np.int8)
