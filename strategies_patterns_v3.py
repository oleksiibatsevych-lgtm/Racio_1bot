# -*- coding: utf-8 -*-
"""
strategies_patterns_v3.py
20 інноваційних та графічних стратегій (PAT_* і INN_*):
- Паралельні трендові канали (LinReg + R^2)
- Подвійна вершина / дно зі збором ліквідності (M/W Trap)
- Пробій + Ретест рівня (Break & Retest)
- Звужуваний трикутник (Compression Triangle)
- Прапор за трендом (Flag Pullback)
- 1D Фільтр Калмана + Z-Score
- Ehlers SuperSmoother + Fisher Transform
- Адаптивний перемикач Хьорста / Variance Ratio
- S/R + CCI/RSI Снайпер
- Внутрішньоденний VWAP ±2σ
Усі розрахунки строго каузальні (без заглядання в майбутнє).
"""
import numpy as np
import pandas as pd

V3_CATEGORIES = {
    "PAT_CH": "📐 Графічні фігури та Канали",
    "INN_MOD": "🧬 Інноваційні (Kalman/Ehlers/Hurst)",
}

V3_META = {
    # --- Графічні фігури та канали (10) ---
    "PAT_PAR_CH_5M": {"title": "Паралельний канал R² 5m", "category": "PAT_CH", "tf": "5m", "tf_min": 5, "exp": 10, "htf": None, "regime": "ANY", "priority": 96, "weight": 1.30},
    "PAT_PAR_CH_3M": {"title": "Паралельний канал R² 3m", "category": "PAT_CH", "tf": "3m", "tf_min": 3, "exp": 6, "htf": None, "regime": "ANY", "priority": 94, "weight": 1.25},
    "PAT_MW_SWP_5M": {"title": "M/W Свіп ліквідності 5m", "category": "PAT_CH", "tf": "5m", "tf_min": 5, "exp": 10, "htf": None, "regime": "PA", "priority": 96, "weight": 1.30},
    "PAT_MW_SWP_3M": {"title": "M/W Свіп ліквідності 3m", "category": "PAT_CH", "tf": "3m", "tf_min": 3, "exp": 6, "htf": None, "regime": "PA", "priority": 94, "weight": 1.25},
    "PAT_SR_RET_5M": {"title": "Пробій + Ретест S/R 5m", "category": "PAT_CH", "tf": "5m", "tf_min": 5, "exp": 10, "htf": 15, "regime": "TREND", "priority": 95, "weight": 1.25},
    "PAT_SR_RET_3M": {"title": "Пробій + Ретест S/R 3m", "category": "PAT_CH", "tf": "3m", "tf_min": 3, "exp": 6, "htf": 15, "regime": "TREND", "priority": 93, "weight": 1.20},
    "PAT_TRI_BRK_5M": {"title": "Трикутник стиснення 5m", "category": "PAT_CH", "tf": "5m", "tf_min": 5, "exp": 10, "htf": None, "regime": "BREAKOUT", "priority": 94, "weight": 1.25},
    "PAT_TRI_BRK_3M": {"title": "Трикутник стиснення 3m", "category": "PAT_CH", "tf": "3m", "tf_min": 3, "exp": 6, "htf": None, "regime": "BREAKOUT", "priority": 92, "weight": 1.20},
    "PAT_FLAG_PB_5M": {"title": "Прапор за трендом 5m", "category": "PAT_CH", "tf": "5m", "tf_min": 5, "exp": 10, "htf": 15, "regime": "TREND", "priority": 94, "weight": 1.25},
    "PAT_FLAG_PB_3M": {"title": "Прапор за трендом 3m", "category": "PAT_CH", "tf": "3m", "tf_min": 3, "exp": 6, "htf": 15, "regime": "TREND", "priority": 92, "weight": 1.20},
    # --- Сучасні / Інноваційні індикатори (10) ---
    "INN_KALMAN_5M": {"title": "Kalman Filter Z-Rev 5m", "category": "INN_MOD", "tf": "5m", "tf_min": 5, "exp": 10, "htf": None, "regime": "RANGE", "priority": 96, "weight": 1.30},
    "INN_KALMAN_3M": {"title": "Kalman Filter Z-Rev 3m", "category": "INN_MOD", "tf": "3m", "tf_min": 3, "exp": 6, "htf": None, "regime": "RANGE", "priority": 94, "weight": 1.25},
    "INN_EHLERS_5M": {"title": "Ehlers Fisher Cycle 5m", "category": "INN_MOD", "tf": "5m", "tf_min": 5, "exp": 10, "htf": None, "regime": "RANGE", "priority": 95, "weight": 1.25},
    "INN_EHLERS_3M": {"title": "Ehlers Fisher Cycle 3m", "category": "INN_MOD", "tf": "3m", "tf_min": 3, "exp": 6, "htf": None, "regime": "RANGE", "priority": 93, "weight": 1.20},
    "INN_HURST_5M": {"title": "Hurst Adaptive Switch 5m", "category": "INN_MOD", "tf": "5m", "tf_min": 5, "exp": 10, "htf": None, "regime": "ANY", "priority": 95, "weight": 1.25},
    "INN_HURST_3M": {"title": "Hurst Adaptive Switch 3m", "category": "INN_MOD", "tf": "3m", "tf_min": 3, "exp": 6, "htf": None, "regime": "ANY", "priority": 93, "weight": 1.20},
    "INN_SR_CONF_5M": {"title": "S/R + CCI + PA Снайпер 5m", "category": "INN_MOD", "tf": "5m", "tf_min": 5, "exp": 10, "htf": None, "regime": "PA", "priority": 97, "weight": 1.35},
    "INN_SR_CONF_1M": {"title": "S/R + CCI + PA Снайпер 1m", "category": "INN_MOD", "tf": "1m", "tf_min": 1, "exp": 5, "htf": None, "regime": "PA", "priority": 94, "weight": 1.25},
    "INN_VWAP_DEV_3M": {"title": "Session VWAP ±2σ 3m", "category": "INN_MOD", "tf": "3m", "tf_min": 3, "exp": 6, "htf": None, "regime": "RANGE", "priority": 94, "weight": 1.25},
    "INN_VWAP_DEV_1M": {"title": "Session VWAP ±2σ 1m", "category": "INN_MOD", "tf": "1m", "tf_min": 1, "exp": 5, "htf": None, "regime": "RANGE", "priority": 92, "weight": 1.20},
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


def _kalman_1d(c: np.ndarray, q: float = 0.05, r: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    n = len(c)
    est = np.empty(n, dtype=float)
    std_err = np.empty(n, dtype=float)
    if n == 0:
        return est, std_err
    x = float(c[0])
    p = 1.0
    var_e = 1e-8
    for i in range(n):
        p = p + q
        k = p / (p + r)
        innov = float(c[i]) - x
        x = x + k * innov
        p = (1.0 - k) * p
        var_e = 0.94 * var_e + 0.06 * (innov * innov)
        est[i] = x
        std_err[i] = np.sqrt(max(var_e, 1e-12))
    return est, std_err


def _ehlers_fisher(h: np.ndarray, l: np.ndarray, c: np.ndarray, period: int = 10) -> tuple[np.ndarray, np.ndarray]:
    n = len(c)
    hl2 = (h + l) * 0.5
    s = pd.Series(hl2)
    lo = s.rolling(period, min_periods=period).min().to_numpy(float)
    hi = s.rolling(period, min_periods=period).max().to_numpy(float)
    raw_norm = np.where((hi - lo) > 1e-12, 2.0 * ((hl2 - lo) / (hi - lo + 1e-12) - 0.5), 0.0)
    val = np.zeros(n, dtype=float)
    fish = np.zeros(n, dtype=float)
    for i in range(1, n):
        v = 0.33 * raw_norm[i] + 0.67 * val[i - 1]
        v = max(-0.999, min(0.999, v))
        val[i] = v
        fish[i] = 0.5 * np.log((1.0 + v) / (1.0 - v)) + 0.5 * fish[i - 1]
    return fish, _prev(fish, 1)


def _parallel_channel(c: np.ndarray, window: int = 45) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(c)
    mid = np.full(n, np.nan)
    std = np.full(n, np.nan)
    r2 = np.full(n, np.nan)
    slope = np.full(n, np.nan)
    if n < window:
        return mid, std, r2, slope
    x = np.arange(window, dtype=float)
    xm = x.mean()
    dx = x - xm
    sxx = float(np.sum(dx * dx))
    from numpy.lib.stride_tricks import sliding_window_view
    win = sliding_window_view(c, window)
    ym = win.mean(axis=1)
    dy = win - ym[:, None]
    sxy = np.sum(dy * dx[None, :], axis=1)
    syy = np.sum(dy * dy, axis=1)
    b = sxy / (sxx + 1e-12)
    a = ym - b * xm
    pred_last = a + b * (window - 1)
    resid = win - (a[:, None] + b[:, None] * x[None, :])
    rss = np.sum(resid * resid, axis=1)
    mid[window - 1:] = pred_last
    std[window - 1:] = np.sqrt(rss / window)
    slope[window - 1:] = b
    r2[window - 1:] = np.where(syy > 1e-12, 1.0 - rss / (syy + 1e-12), 0.0)
    return mid, std, r2, slope


def _variance_ratio(c: np.ndarray, lag: int = 4, win: int = 40) -> np.ndarray:
    ret1 = np.diff(np.log(np.maximum(c, 1e-9)), prepend=np.log(max(c[0], 1e-9)))
    s1 = pd.Series(ret1)
    var1 = s1.rolling(win, min_periods=win).var().to_numpy(float)
    ret_k = pd.Series(c).pct_change(lag).fillna(0.0)
    vark = ret_k.rolling(win, min_periods=win).var().to_numpy(float)
    return vark / (lag * var1 + 1e-12)


def eval_v3_strategy(df: pd.DataFrame, strategy_key: str, ind: dict, htf_trend: np.ndarray) -> np.ndarray:
    o, h, l, c = ind["o"], ind["h"], ind["l"], ind["c"]
    atr = ind["atr14"]
    vol_ratio = ind.get("vol_ratio", np.ones_like(c))
    adx = ind.get("adx", np.full_like(c, 20.0))
    rsi7, rsi14 = ind["rsi7"], ind["rsi14"]
    cci = ind["cci20"]
    ema8, ema21, ema50 = ind["ema8"], ind["ema21"], ind["ema50"]
    rng = np.maximum(h - l, 1e-12)
    body = np.abs(c - o)
    lw = np.minimum(o, c) - l
    uw = h - np.maximum(o, c)

    if strategy_key in ("PAT_PAR_CH_5M", "PAT_PAR_CH_3M"):
        mid, std, r2, slope = _parallel_channel(c, 45)
        up_wall = mid + 1.95 * std
        lo_wall = mid - 1.95 * std
        ch_ok = (r2 >= 0.65) & (std > 0.2 * atr)
        bull_rej = (l <= lo_wall) & (c > lo_wall - 0.15 * atr) & ((c > o) | (lw >= 0.40 * rng)) & (rsi7 < 36.0) & (slope >= -0.0005 * c)
        bear_rej = (h >= up_wall) & (c < up_wall + 0.15 * atr) & ((c < o) | (uw >= 0.40 * rng)) & (rsi7 > 64.0) & (slope <= 0.0005 * c)
        return _sig(ch_ok & bull_rej, ch_ok & bear_rej)

    if strategy_key in ("PAT_MW_SWP_5M", "PAT_MW_SWP_3M"):
        s_hi = pd.Series(h)
        s_lo = pd.Series(l)
        prev_hi25 = s_hi.rolling(25, min_periods=25).max().shift(3).to_numpy(float)
        prev_lo25 = s_lo.rolling(25, min_periods=25).min().shift(3).to_numpy(float)
        bull_sweep = (l < prev_lo25 - 0.05 * atr) & (l >= prev_lo25 - 0.45 * atr) & (c > prev_lo25) & (c > o) & (lw >= 0.35 * rng) & (rsi14 < 42.0)
        bear_sweep = (h > prev_hi25 + 0.05 * atr) & (h <= prev_hi25 + 0.45 * atr) & (c < prev_hi25) & (c < o) & (uw >= 0.35 * rng) & (rsi14 > 58.0)
        return _sig(bull_sweep, bear_sweep)

    if strategy_key in ("PAT_SR_RET_5M", "PAT_SR_RET_3M"):
        res20 = pd.Series(h).rolling(20, min_periods=20).max().shift(4).to_numpy(float)
        sup20 = pd.Series(l).rolling(20, min_periods=20).min().shift(4).to_numpy(float)
        broke_up = (_prev(c, 2) > res20) | (_prev(c, 3) > res20)
        broke_dn = (_prev(c, 2) < sup20) | (_prev(c, 3) < sup20)
        retest_up = broke_up & (l <= res20 + 0.25 * atr) & (c > res20) & (c > o) & (htf_trend >= 0)
        retest_dn = broke_dn & (h >= sup20 - 0.25 * atr) & (c < sup20) & (c < o) & (htf_trend <= 0)
        return _sig(retest_up, retest_dn)

    if strategy_key in ("PAT_TRI_BRK_5M", "PAT_TRI_BRK_3M"):
        r8 = pd.Series(rng).rolling(8, min_periods=8).mean().shift(1).to_numpy(float)
        r24 = pd.Series(rng).rolling(24, min_periods=24).mean().shift(1).to_numpy(float)
        hi8 = pd.Series(h).rolling(8, min_periods=8).max().shift(1).to_numpy(float)
        lo8 = pd.Series(l).rolling(8, min_periods=8).min().shift(1).to_numpy(float)
        comp = r8 < 0.72 * r24
        bull = comp & (c > hi8) & (body >= 0.50 * rng) & (c > ema21)
        bear = comp & (c < lo8) & (body >= 0.50 * rng) & (c < ema21)
        return _sig(bull, bear)

    if strategy_key in ("PAT_FLAG_PB_5M", "PAT_FLAG_PB_3M"):
        up_trend = (ema8 > ema21) & (ema21 > ema50) & (htf_trend >= 0)
        dn_trend = (ema8 < ema21) & (ema21 < ema50) & (htf_trend <= 0)
        pull_up = (_prev(c, 1) < _prev(o, 1)) & (_prev(c, 2) < _prev(o, 2)) & (l <= ema21 + 0.25 * atr) & (c > o) & (c > ema8)
        pull_dn = (_prev(c, 1) > _prev(o, 1)) & (_prev(c, 2) > _prev(o, 2)) & (h >= ema21 - 0.25 * atr) & (c < o) & (c < ema8)
        return _sig(up_trend & pull_up, dn_trend & pull_dn)

    if strategy_key in ("INN_KALMAN_5M", "INN_KALMAN_3M"):
        k_est, k_std = _kalman_1d(c, q=0.04, r=1.0)
        z_k = (c - k_est) / (k_std + 1e-12)
        calm_vol = vol_ratio <= 2.2
        bull = calm_vol & (z_k <= -1.85) & (rsi7 < 34.0) & ((c > o) | (lw >= 0.42 * rng))
        bear = calm_vol & (z_k >= 1.85) & (rsi7 > 66.0) & ((c < o) | (uw >= 0.42 * rng))
        return _sig(bull, bear)

    if strategy_key in ("INN_EHLERS_5M", "INN_EHLERS_3M"):
        fish, prev_f = _ehlers_fisher(h, l, c, 10)
        bull = (prev_f <= -1.6) & (fish > prev_f) & (c > o)
        bear = (prev_f >= 1.6) & (fish < prev_f) & (c < o)
        return _sig(bull, bear)

    if strategy_key in ("INN_HURST_5M", "INN_HURST_3M"):
        vr = _variance_ratio(c, lag=4, win=40)
        sma20, std20 = ind["sma20"], ind["std20"]
        bb_up, bb_lo = sma20 + 2.0 * std20, sma20 - 2.0 * std20
        mr_bull = (vr < 0.85) & (adx < 24.0) & (c < bb_lo) & (rsi14 < 34.0) & (c > o)
        mr_bear = (vr < 0.85) & (adx < 24.0) & (c > bb_up) & (rsi14 > 66.0) & (c < o)
        tr_bull = (vr > 1.22) & (adx >= 22.0) & (ema8 > ema21) & (l <= ema21 + 0.2 * atr) & (c > o) & (c > ema8)
        tr_bear = (vr > 1.22) & (adx >= 22.0) & (ema8 < ema21) & (h >= ema21 - 0.2 * atr) & (c < o) & (c < ema8)
        return _sig(mr_bull | tr_bull, mr_bear | tr_bear)

    if strategy_key in ("INN_SR_CONF_5M", "INN_SR_CONF_1M"):
        sup20 = pd.Series(l).rolling(20, min_periods=20).min().shift(1).to_numpy(float)
        res20 = pd.Series(h).rolling(20, min_periods=20).max().shift(1).to_numpy(float)
        bull = (l <= sup20 + 0.20 * atr) & (cci <= -140.0) & (rsi7 < 30.0) & ((c > o) | (lw >= 0.45 * rng))
        bear = (h >= res20 - 0.20 * atr) & (cci >= 140.0) & (rsi7 > 70.0) & ((c < o) | (uw >= 0.45 * rng))
        return _sig(bull, bear)

    if strategy_key in ("INN_VWAP_DEV_3M", "INN_VWAP_DEV_1M"):
        tp = (h + l + c) / 3.0
        v_raw = ind.get("v", np.ones_like(c))
        v = np.where(v_raw > 0, v_raw, 1.0)
        s_tpv = pd.Series(tp * v).rolling(40, min_periods=20).sum().to_numpy(float)
        s_v = pd.Series(v).rolling(40, min_periods=20).sum().to_numpy(float)
        vwap = s_tpv / (s_v + 1e-12)
        vstd = pd.Series(c - vwap).rolling(40, min_periods=20).std(ddof=0).to_numpy(float)
        bull = (c <= vwap - 2.0 * vstd) & (rsi7 < 30.0) & (c > o)
        bear = (c >= vwap + 2.0 * vstd) & (rsi7 > 70.0) & (c < o)
        return _sig(bull, bear)

    return np.zeros(len(c), dtype=np.int8)
