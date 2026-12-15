# -*- coding: utf-8 -*-
"""
strategies_v8_channels.py
Найкращі формалізовані модулі з @belov_trade / @udctrading / @binarystart (без S15, без Мартингейлу):
- CH4_BB_STOCH_1M (Модуль B2): BB(20, 2.0) + Stochastic(80/20) перетин + фільтр «Анти-залив» + ADX < 26 + розворотна свічка.
- CH4_EMA_CTX_1M (Модуль E): Контекстний перетин EMA(5) × EMA(20) після затяжного руху + ADX >= 20 + HTF 5m тренд.
Модулі A (FCB M1), B1 (BB13 Dev3), D-1m (4 свічки 1m) і F (NFP pending) відсіяні після бектесту.
"""
import numpy as np
import pandas as pd

V8_CATEGORIES = {
    "CH4_V8": "📡 Канали V8 (Anti-Flood BB+Stoch / EMA-Ctx)",
}

V8_META = {
    "CH4_BB_STOCH_1M": {"title": "BB20 + Stoch Анти-залив 1m", "category": "CH4_V8", "tf": "1m", "tf_min": 1, "exp": 3, "htf": None, "regime": "RANGE", "priority": 94, "weight": 1.25},
    "CH4_EMA_CTX_1M": {"title": "Контекст EMA 5/20 1m", "category": "CH4_V8", "tf": "1m", "tf_min": 1, "exp": 3, "htf": 5, "regime": "TREND", "priority": 93, "weight": 1.20},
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


def eval_v8_channel_strategy(df: pd.DataFrame, strategy_key: str, ind: dict, htf_trend: np.ndarray) -> np.ndarray:
    o, h, l, c = ind["o"], ind["h"], ind["l"], ind["c"]
    adx = ind.get("adx", np.full_like(c, 20.0))

    if strategy_key == "CH4_BB_STOCH_1M":
        bb_up = ind["sma20"] + 2.0 * ind["std20"]
        bb_lo = ind["sma20"] - 2.0 * ind["std20"]
        sk, sd = ind["stoch_k"], ind["stoch_d"]
        # Анти-залив: Stochastic не застряг у зоні <20 або >80 на >=8 з останніх 10 барів
        stuck_lo = pd.Series((sk < 20.0).astype(float)).rolling(10, min_periods=10).sum().shift(1).fillna(0.0).to_numpy(float) >= 8.0
        stuck_hi = pd.Series((sk > 80.0).astype(float)).rolling(10, min_periods=10).sum().shift(1).fillna(0.0).to_numpy(float) >= 8.0
        bull = (adx < 26.0) & (~stuck_lo) & (l <= bb_lo) & (sk < 20.0) & (sk > sd) & (_prev(sk) <= _prev(sd)) & (c > o)
        bear = (adx < 26.0) & (~stuck_hi) & (h >= bb_up) & (sk > 80.0) & (sk < sd) & (_prev(sk) >= _prev(sd)) & (c < o)
        return _sig(bull, bear)

    if strategy_key == "CH4_EMA_CTX_1M":
        s_c = pd.Series(c)
        e5 = s_c.ewm(span=5, adjust=False).mean().to_numpy(float)
        e20 = s_c.ewm(span=20, adjust=False).mean().to_numpy(float)
        above7 = pd.Series((_prev(c, 1) > _prev(e20, 1)).astype(float)).rolling(8, min_periods=8).sum().shift(1).to_numpy(float) >= 7.0
        below7 = pd.Series((_prev(c, 1) < _prev(e20, 1)).astype(float)).rolling(8, min_periods=8).sum().shift(1).to_numpy(float) >= 7.0
        bull = (adx >= 20.0) & (htf_trend >= 0) & below7 & (c > e20) & (e5 > e20) & (_prev(e5) <= _prev(e20)) & (c > o)
        bear = (adx >= 20.0) & (htf_trend <= 0) & above7 & (c < e20) & (e5 < e20) & (_prev(e5) >= _prev(e20)) & (c < o)
        return _sig(bull, bear)

    return np.zeros(len(c), dtype=np.int8)
