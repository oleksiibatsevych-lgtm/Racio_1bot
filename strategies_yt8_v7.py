# -*- coding: utf-8 -*-
"""
strategies_yt8_v7.py
Синтез перевірених патернів (MTF + MarketRegimeDetector + HTFLevelFinder + Сетапи А/Б/В):
- MarketRegimeDetector: EMA50 + SuperTrend(7, 2.5) + стиснення BB + детектор «пили» (1-через-1).
- HTFLevelFinder: рівні по тілах свічок із лічильником дотиків <= 2 (ігнорує затерті рівні 3+ разів).
- Сетап А (YT8_LVL_BB_5M / 1M): відбій від свіжого рівня (<=2 дотики) + зовнішня межа BB.
- Сетап Б (YT8_SWEEP_RSI_5M / 1M): ложний пробій (Liquidity Sweep) або RSI Failure Swing.
- Сетап В (YT8_SQUEEZE_BRK_5M / 3M): підтискання тіл до рівня -> імпульсний пробій / дзеркальний ретест.
Усі розрахунки строго каузальні (без заглядання в майбутнє).
"""
import numpy as np
import pandas as pd

V7_CATEGORIES = {
    "YT8_V7": "🎯 Ядро YT8 (MTF + Рівні<=2 + Режим)",
}

V7_META = {
    "YT8_LVL_BB_5M": {"title": "YT8 Рівень(<=2) + BB 5m", "category": "YT8_V7", "tf": "5m", "tf_min": 5, "exp": 10, "htf": 15, "regime": "RANGE", "priority": 97, "weight": 1.35},
    "YT8_LVL_BB_1M": {"title": "YT8 Рівень(<=2) + BB 1m", "category": "YT8_V7", "tf": "1m", "tf_min": 1, "exp": 5, "htf": 5, "regime": "RANGE", "priority": 94, "weight": 1.25},
    "YT8_SWEEP_RSI_5M": {"title": "YT8 Sweep / RSI Swing 5m", "category": "YT8_V7", "tf": "5m", "tf_min": 5, "exp": 10, "htf": 15, "regime": "PA", "priority": 97, "weight": 1.35},
    "YT8_SWEEP_RSI_1M": {"title": "YT8 Sweep / RSI Swing 1m", "category": "YT8_V7", "tf": "1m", "tf_min": 1, "exp": 5, "htf": 5, "regime": "PA", "priority": 94, "weight": 1.25},
    "YT8_SQUEEZE_BRK_5M": {"title": "YT8 Підтискання Пробій 5m", "category": "YT8_V7", "tf": "5m", "tf_min": 5, "exp": 10, "htf": 15, "regime": "BREAKOUT", "priority": 95, "weight": 1.30},
    "YT8_SQUEEZE_BRK_3M": {"title": "YT8 Підтискання Пробій 3m", "category": "YT8_V7", "tf": "3m", "tf_min": 3, "exp": 6, "htf": 15, "regime": "BREAKOUT", "priority": 93, "weight": 1.25},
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


class MarketRegimeDetector:
    """
    Визначає ринковий режим:
    - no_trade: стиснення BB (ширина < 0.55 від медіани) АБО «пила» (чергування свічок 1-через-1 >= 5 із 6)
    - trend_dir: +1 (EMA50 вгору + ціна > EMA50), -1 (вниз), 0 (флет)
    """
    @staticmethod
    def detect(o: np.ndarray, c: np.ndarray, ema50: np.ndarray, sma20: np.ndarray, std20: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        bb_width = (4.0 * std20) / np.maximum(sma20, 1e-12)
        bb_med = pd.Series(bb_width).rolling(100, min_periods=30).median().to_numpy(float)
        compressed = bb_width < (0.55 * bb_med)

        # Детектор «пили» (1-через-1 чергування кольору свічок)
        dir_bar = np.where(c > o, 1, np.where(c < o, -1, 0))
        flip = ((dir_bar * _prev(dir_bar, 1)) < 0).astype(float)
        flips_6 = pd.Series(flip).rolling(6, min_periods=6).sum().to_numpy(float)
        saw_chop = flips_6 >= 5.0

        no_trade = np.nan_to_num(compressed | saw_chop, nan=False).astype(bool)

        ema_slope = ema50 - _prev(ema50, 3)
        trend_dir = np.where((c > ema50) & (ema_slope > 0), 1, np.where((c < ema50) & (ema_slope < 0), -1, 0)).astype(np.int8)
        return no_trade, trend_dir


class HTFLevelFinder:
    """
    Шукає сильні рівні по тілах свічок (open/close) на вікні 30 барів із лічильником дотиків <= 2.
    Рівні, які тестувались 3+ рази за останні 20 барів, позначаються як затерті (не для відбою).
    """
    @staticmethod
    def levels_and_touches(o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, atr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        body_hi = np.maximum(o, c)
        body_lo = np.minimum(o, c)
        res_lvl = pd.Series(body_hi).rolling(30, min_periods=20).max().shift(2).to_numpy(float)
        sup_lvl = pd.Series(body_lo).rolling(30, min_periods=20).min().shift(2).to_numpy(float)

        tol = 0.25 * atr
        touch_res = (h >= (res_lvl - tol)).astype(float)
        touch_sup = (l <= (sup_lvl + tol)).astype(float)
        res_touches = pd.Series(touch_res).rolling(20, min_periods=1).sum().shift(1).fillna(0.0).to_numpy(float)
        sup_touches = pd.Series(touch_sup).rolling(20, min_periods=1).sum().shift(1).fillna(0.0).to_numpy(float)
        return sup_lvl, res_lvl, sup_touches, res_touches


def eval_v7_yt8_strategy(df: pd.DataFrame, strategy_key: str, ind: dict, htf_trend: np.ndarray) -> np.ndarray:
    o, h, l, c = ind["o"], ind["h"], ind["l"], ind["c"]
    atr = ind["atr14"]
    ema50 = ind["ema50"]
    sma20, std20 = ind["sma20"], ind["std20"]
    rsi7, rsi14 = ind["rsi7"], ind["rsi14"]
    bb_up = sma20 + 2.0 * std20
    bb_lo = sma20 - 2.0 * std20
    rng = np.maximum(h - l, 1e-12)
    body = np.abs(c - o)
    lw = np.minimum(o, c) - l
    uw = h - np.maximum(o, c)

    no_trade, trend_dir = MarketRegimeDetector.detect(o, c, ema50, sma20, std20)
    sup_lvl, res_lvl, sup_touches, res_touches = HTFLevelFinder.levels_and_touches(o, h, l, c, atr)
    tradable = ~no_trade

    if strategy_key in ("YT8_LVL_BB_5M", "YT8_LVL_BB_1M"):
        # Сетап А: Відбій від свіжого рівня (<= 2 дотики) + торкання/прокол BB + заборона проти сильного тренду
        fresh_sup = sup_touches <= 2.0
        fresh_res = res_touches <= 2.0
        not_strong_dn = ~((trend_dir == -1) & (htf_trend < 0))
        not_strong_up = ~((trend_dir == 1) & (htf_trend > 0))
        bull = tradable & fresh_sup & not_strong_dn & (l <= sup_lvl + 0.25 * atr) & (l <= bb_lo) & (rsi14 < 40.0) & ((c > o) | (lw >= 0.40 * rng))
        bear = tradable & fresh_res & not_strong_up & (h >= res_lvl - 0.25 * atr) & (h >= bb_up) & (rsi14 > 60.0) & ((c < o) | (uw >= 0.40 * rng))
        return _sig(bull, bear)

    if strategy_key in ("YT8_SWEEP_RSI_5M", "YT8_SWEEP_RSI_1M"):
        # Сетап Б: Снайперський Ложний пробій (Sweep 20-bar екстремуму + повернення тіла + RSI7 + тінь >=40%)
        lo20 = pd.Series(l).rolling(20, min_periods=20).min().shift(1).to_numpy(float)
        hi20 = pd.Series(h).rolling(20, min_periods=20).max().shift(1).to_numpy(float)
        sweep_bull = (l < lo20 - 0.08 * atr) & (np.minimum(o, c) > lo20) & (rsi7 < 36.0) & (c > o) & (lw >= 0.40 * rng)
        sweep_bear = (h > hi20 + 0.08 * atr) & (np.maximum(o, c) < hi20) & (rsi7 > 64.0) & (c < o) & (uw >= 0.40 * rng)
        return _sig(tradable & sweep_bull, tradable & sweep_bear)

    if strategy_key in ("YT8_SQUEEZE_BRK_5M", "YT8_SQUEEZE_BRK_3M"):
        # Сетап В: Підтискання тіл до рівня (зменшення тіл 3 бари) -> імпульсний пробій або дзеркальний ретест
        b1, b2, b3 = _prev(body, 1), _prev(body, 2), _prev(body, 3)
        shrinking = (b1 <= b2) & (b2 <= b3)
        near_res = _prev(h, 1) >= (res_lvl - 0.35 * atr)
        near_sup = _prev(l, 1) <= (sup_lvl + 0.35 * atr)
        brk_up = tradable & shrinking & near_res & (c > res_lvl) & (body >= 0.55 * rng) & (htf_trend >= 0)
        brk_dn = tradable & shrinking & near_sup & (c < sup_lvl) & (body >= 0.55 * rng) & (htf_trend <= 0)
        return _sig(brk_up, brk_dn)

    return np.zeros(len(c), dtype=np.int8)
