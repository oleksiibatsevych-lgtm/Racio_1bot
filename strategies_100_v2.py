# -*- coding: utf-8 -*-
"""Активні стратегії V2 (очищено в V9 від неактивного коду)."""
import numpy as np
import pandas as pd

EXTENDED_CATEGORIES_V2 = {
    "V2_MR": "🧪 V2: Осцилятори та Відбій",
    "V2_PA": "🧪 V2: Price Action і Свічки",
    "V2_VOL": "🧪 V2: Стиснення та Пробій",
    "V2_DIV": "🧪 V2: Дивергенції та Комбо",
}


def _meta(title, cat, tf, exp, htf, regime, prio=86, w=1.10):
    return {
        "title": title, "category": cat, "tf": tf,
        "tf_min": int(tf[:-1]), "exp": exp, "htf": htf,
        "regime": regime, "priority": prio, "weight": w,
    }


EXTENDED_META_V2 = {
    "V2_CCI150_1M": _meta("V2 CCI ±150 1m", "V2_MR", "1m", 3, 5, "RANGE", 84, 1.05),
    "V2_CCI150_5M": _meta("V2 CCI ±150 5m", "V2_MR", "5m", 10, 15, "RANGE", 87, 1.12),
    "V2_SRSI_1M": _meta("V2 StochRSI 1m", "V2_MR", "1m", 3, 5, "RANGE", 84, 1.05),
    "V2_ENG3_3M": _meta("V2 Engulf 3-Bar 3m", "V2_PA", "3m", 6, None, "PA", 85, 1.10),
    "V2_IB_BRK_3M": _meta("V2 InsideBar Brk 3m", "V2_PA", "3m", 9, 15, "TREND", 84, 1.08),
    "V2_NR5_3M": _meta("V2 NR5 Breakout 3m", "V2_VOL", "3m", 9, None, "BREAKOUT", 83, 1.05),
    "V2_RDIV10_3M": _meta("V2 RSI Div-10 3m", "V2_DIV", "3m", 6, None, "PA", 86, 1.12),
}


def _prev(arr, k=1):
    res = np.empty_like(arr, dtype=float)
    res[:k] = np.nan
    res[k:] = arr[:-k]
    return res


def _sig(call_mask, put_mask) -> np.ndarray:
    out = np.zeros(len(call_mask), dtype=np.int8)
    cm, pm = np.asarray(call_mask, dtype=bool), np.asarray(put_mask, dtype=bool)
    out[cm & ~pm] = 1
    out[pm & ~cm] = -1
    return out


def _roll_max(arr, w):
    return pd.Series(arr).rolling(w, min_periods=w).max().to_numpy(float)


def _roll_min(arr, w):
    return pd.Series(arr).rolling(w, min_periods=w).min().to_numpy(float)


def eval_extended_v2_strategy(df: pd.DataFrame, strategy_key: str, ind: dict, htf_trend: np.ndarray) -> np.ndarray:
    o, h, l, c = ind["o"], ind["h"], ind["l"], ind["c"]
    n = len(c)
    if n < 60:
        return np.zeros(n, dtype=np.int8)

    rsi14 = ind["rsi14"]
    ema50 = ind["ema50"]
    cci = ind["cci20"]
    rng = np.maximum(h - l, 1e-12)

    if strategy_key.startswith("V2_CCI150_"):
        return _sig((cci < -150.0) & (c > o), (cci > 150.0) & (c < o))

    if strategy_key.startswith("V2_SRSI_"):
        r_min = _roll_min(rsi14, 14)
        r_max = _roll_max(rsi14, 14)
        srsi = (rsi14 - r_min) / np.maximum(r_max - r_min, 1e-9)
        return _sig((_prev(srsi) < 0.15) & (srsi >= 0.20) & (c > o), (_prev(srsi) > 0.85) & (srsi <= 0.80) & (c < o))

    if strategy_key.startswith("V2_ENG3_"):
        prev3_dn = (_prev(c, 1) < _prev(o, 1)) & (_prev(c, 2) < _prev(o, 2)) & (_prev(c, 3) < _prev(o, 3))
        prev3_up = (_prev(c, 1) > _prev(o, 1)) & (_prev(c, 2) > _prev(o, 2)) & (_prev(c, 3) > _prev(o, 3))
        bull_eng = prev3_dn & (c > o) & (c >= _prev(o, 1)) & (o <= _prev(c, 1))
        bear_eng = prev3_up & (c < o) & (c <= _prev(o, 1)) & (o >= _prev(c, 1))
        return _sig(bull_eng, bear_eng)

    if strategy_key.startswith("V2_IB_BRK_"):
        ib = (_prev(h, 1) < _prev(h, 2)) & (_prev(l, 1) > _prev(l, 2))
        return _sig(ib & (c > _prev(h, 2)) & (c > ema50), ib & (c < _prev(l, 2)) & (c < ema50))

    if strategy_key.startswith("V2_NR5_"):
        nr5 = _prev(rng, 1) < np.minimum(np.minimum(_prev(rng, 2), _prev(rng, 3)), np.minimum(_prev(rng, 4), _prev(rng, 5)))
        return _sig(nr5 & (c > _prev(h, 1)) & (c > o), nr5 & (c < _prev(l, 1)) & (c < o))

    if strategy_key.startswith("V2_RDIV10_"):
        bull_d = (l < _prev(l, 10)) & (rsi14 > _prev(rsi14, 10) + 4.0) & (rsi14 < 42.0) & (c > o)
        bear_d = (h > _prev(h, 10)) & (rsi14 < _prev(rsi14, 10) - 4.0) & (rsi14 > 58.0) & (c < o)
        return _sig(bull_d, bear_d)

    return np.zeros(n, dtype=np.int8)
