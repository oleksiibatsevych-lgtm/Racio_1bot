# -*- coding: utf-8 -*-
"""
strategies_quant_v4.py
10 супер-інноваційних кількісних («снайперських») стратегій (QNT_*):
- Ornstein-Uhlenbeck (OU) Mean-Reversion Half-Life + Z-Score
- Shannon Return Entropy (ентропія Шеннона) + екстремум відхилення
- AFML Symmetric CUSUM структурний зсув + тренд
- Kaufman Adaptive Moving Average (KAMA) + Efficiency Ratio (ER)
- Order-Flow Imbalance (VPIN-проксі по CLV × Volume) на рівнях S/R
Кожна стратегія дає менше угод завдяки суворим математичним фільтрам,
але у сумі вони додають високоточні сигнали з підвищеним вінрейтом.
Усі розрахунки строго каузальні (без заглядання в майбутнє).
"""
import numpy as np
import pandas as pd

V4_CATEGORIES = {
    "QNT_V4": "🚀 Quant-Інновації V4 (OU/Entropy/CUSUM/KAMA/VPIN)",
}

V4_META = {
    "QNT_OU_ZSCORE_5M": {"title": "OU Half-Life Z-Rev 5m", "category": "QNT_V4", "tf": "5m", "tf_min": 5, "exp": 10, "htf": None, "regime": "RANGE", "priority": 98, "weight": 1.35},
    "QNT_OU_ZSCORE_3M": {"title": "OU Half-Life Z-Rev 3m", "category": "QNT_V4", "tf": "3m", "tf_min": 3, "exp": 6, "htf": None, "regime": "RANGE", "priority": 96, "weight": 1.30},
    "QNT_ENTROPY_REV_5M": {"title": "Shannon Entropy Rev 5m", "category": "QNT_V4", "tf": "5m", "tf_min": 5, "exp": 10, "htf": None, "regime": "RANGE", "priority": 97, "weight": 1.35},
    "QNT_ENTROPY_REV_3M": {"title": "Shannon Entropy Rev 3m", "category": "QNT_V4", "tf": "3m", "tf_min": 3, "exp": 6, "htf": None, "regime": "RANGE", "priority": 95, "weight": 1.30},
    "QNT_CUSUM_BRK_5M": {"title": "AFML CUSUM Shift 5m", "category": "QNT_V4", "tf": "5m", "tf_min": 5, "exp": 10, "htf": 15, "regime": "TREND", "priority": 97, "weight": 1.35},
    "QNT_CUSUM_BRK_3M": {"title": "AFML CUSUM Shift 3m", "category": "QNT_V4", "tf": "3m", "tf_min": 3, "exp": 6, "htf": 15, "regime": "TREND", "priority": 95, "weight": 1.30},
    "QNT_KAMA_ER_5M": {"title": "KAMA + Efficiency Ratio 5m", "category": "QNT_V4", "tf": "5m", "tf_min": 5, "exp": 10, "htf": 15, "regime": "TREND", "priority": 97, "weight": 1.35},
    "QNT_KAMA_ER_3M": {"title": "KAMA + Efficiency Ratio 3m", "category": "QNT_V4", "tf": "3m", "tf_min": 3, "exp": 6, "htf": 15, "regime": "TREND", "priority": 95, "weight": 1.30},
    "QNT_VPIN_SR_5M": {"title": "VPIN Flow Imbalance S/R 5m", "category": "QNT_V4", "tf": "5m", "tf_min": 5, "exp": 10, "htf": None, "regime": "PA", "priority": 98, "weight": 1.40},
    "QNT_VPIN_SR_1M": {"title": "VPIN Flow Imbalance S/R 1m", "category": "QNT_V4", "tf": "1m", "tf_min": 1, "exp": 5, "htf": None, "regime": "PA", "priority": 95, "weight": 1.30},
}


def _sig(bull: np.ndarray, bear: np.ndarray) -> np.ndarray:
    b1 = np.nan_to_num(bull, nan=False).astype(bool)
    b2 = np.nan_to_num(bear, nan=False).astype(bool)
    out = np.zeros(len(b1), dtype=np.int8)
    out[b1 & ~b2] = 1
    out[b2 & ~b1] = -1
    return out


def _ou_params(c: np.ndarray, window: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """
    Vectorized rolling AR(1) / Ornstein-Uhlenbeck fit: c_t = alpha + beta * c_{t-1} + eps.
    Returns (beta, z_ou) where z_ou = (c_t - mu_eq) / sigma_eq.
    """
    n = len(c)
    beta = np.full(n, np.nan)
    z_ou = np.full(n, np.nan)
    if n < window + 2:
        return beta, z_ou
    from numpy.lib.stride_tricks import sliding_window_view
    win = sliding_window_view(c, window)
    x = win[:, :-1]
    y = win[:, 1:]
    xm = x.mean(axis=1, keepdims=True)
    ym = y.mean(axis=1, keepdims=True)
    dx = x - xm
    dy = y - ym
    var_x = np.sum(dx * dx, axis=1)
    cov_xy = np.sum(dx * dy, axis=1)
    b = np.where(var_x > 1e-12, cov_xy / (var_x + 1e-12), 1.0)
    a = ym[:, 0] - b * xm[:, 0]
    resid = y - (a[:, None] + b[:, None] * x)
    sigma_eps = np.sqrt(np.mean(resid * resid, axis=1) + 1e-12)
    valid_b = (b > 0.35) & (b < 0.92)
    mu_eq = np.where(valid_b, a / np.maximum(1.0 - b, 1e-6), ym[:, 0])
    sigma_eq = np.where(valid_b, sigma_eps / np.sqrt(np.maximum(1.0 - b * b, 1e-6)), sigma_eps)
    z = (win[:, -1] - mu_eq) / np.maximum(sigma_eq, 1e-12)
    beta[window - 1:] = b
    z_ou[window - 1:] = z
    return beta, z_ou


def _shannon_entropy(c: np.ndarray, atr: np.ndarray, win: int = 30) -> np.ndarray:
    """
    Vectorized rolling Shannon entropy (bits, max = log2(5) ~= 2.32)
    over 5 normalized return buckets: (-inf, -1), [-1, -0.35), [-0.35, 0.35), [0.35, 1), [1, +inf).
    """
    n = len(c)
    ent = np.full(n, np.nan)
    if n < win + 2:
        return ent
    dc = np.diff(c, prepend=c[0])
    norm_r = dc / np.maximum(atr, 1e-12)
    bins = np.digitize(norm_r, [-1.0, -0.35, 0.35, 1.0])
    ent_acc = np.zeros(n, dtype=float)
    for k in range(5):
        ind_k = pd.Series((bins == k).astype(float))
        p_k = ind_k.rolling(win, min_periods=win).mean().to_numpy(float)
        mask = p_k > 1e-12
        ent_acc[mask] -= p_k[mask] * np.log2(p_k[mask])
    ent_acc[:win] = np.nan
    return ent_acc


def _cusum_events(c: np.ndarray, atr: np.ndarray, k_mult: float = 2.4) -> np.ndarray:
    """
    Symmetric CUSUM structural shift filter (AFML).
    Returns +1 on upward CUSUM breach, -1 on downward CUSUM breach, 0 otherwise.
    """
    n = len(c)
    ev = np.zeros(n, dtype=np.int8)
    if n < 20:
        return ev
    s_pos = 0.0
    s_neg = 0.0
    for i in range(1, n):
        diff = float(c[i] - c[i - 1])
        h_th = max(float(atr[i]) * k_mult, 1e-12)
        s_pos = max(0.0, s_pos + diff)
        s_neg = min(0.0, s_neg + diff)
        if s_pos >= h_th:
            s_pos = 0.0
            ev[i] = 1
        elif s_neg <= -h_th:
            s_neg = 0.0
            ev[i] = -1
    return ev


def _kama(c: np.ndarray, period: int = 10, fast: int = 2, slow: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """
    Kaufman Adaptive Moving Average (KAMA) + Efficiency Ratio (ER).
    """
    n = len(c)
    kama = np.full(n, np.nan)
    er = np.full(n, np.nan)
    if n <= period + 2:
        return kama, er
    s_c = pd.Series(c)
    change = (s_c - s_c.shift(period)).abs().to_numpy(float)
    volatility = s_c.diff().abs().rolling(period, min_periods=period).sum().to_numpy(float)
    er_arr = np.where(volatility > 1e-12, change / (volatility + 1e-12), 0.0)
    fast_sc = 2.0 / (fast + 1.0)
    slow_sc = 2.0 / (slow + 1.0)
    sc = (er_arr * (fast_sc - slow_sc) + slow_sc) ** 2
    kama[period] = c[period]
    for i in range(period + 1, n):
        sc_i = sc[i] if np.isfinite(sc[i]) else slow_sc ** 2
        kama[i] = kama[i - 1] + sc_i * (c[i] - kama[i - 1])
    return kama, er_arr


def eval_v4_strategy(df: pd.DataFrame, strategy_key: str, ind: dict, htf_trend: np.ndarray) -> np.ndarray:
    o, h, l, c = ind["o"], ind["h"], ind["l"], ind["c"]
    v_raw = ind.get("v", np.ones_like(c))
    v = np.where(v_raw > 0, v_raw, 1.0)
    atr = ind["atr14"]
    vol_ratio = ind.get("vol_ratio", np.ones_like(c))
    adx = ind.get("adx", np.full_like(c, 20.0))
    rsi7, rsi14 = ind["rsi7"], ind["rsi14"]
    cci = ind["cci20"]
    ema8, ema21, ema50 = ind["ema8"], ind["ema21"], ind["ema50"]
    sma20, std20 = ind["sma20"], ind["std20"]

    rng = np.maximum(h - l, 1e-12)
    body = np.abs(c - o)
    lw = np.minimum(o, c) - l
    uw = h - np.maximum(o, c)

    if strategy_key in ("QNT_OU_ZSCORE_5M", "QNT_OU_ZSCORE_3M"):
        beta, z_ou = _ou_params(c, 50)
        mr_regime = (beta > 0.35) & (beta < 0.94) & (vol_ratio <= 2.2)
        prev_r7 = np.roll(rsi7, 1); prev_r7[0] = np.nan
        bull = mr_regime & (z_ou <= -2.0) & ((rsi7 < 38.0) | (prev_r7 < 32.0)) & ((c > o) | (lw >= 0.38 * rng))
        bear = mr_regime & (z_ou >= 2.0) & ((rsi7 > 62.0) | (prev_r7 > 68.0)) & ((c < o) | (uw >= 0.38 * rng))
        return _sig(bull, bear)

    if strategy_key in ("QNT_ENTROPY_REV_5M", "QNT_ENTROPY_REV_3M"):
        ent = _shannon_entropy(c, atr, 30)
        z20 = (c - sma20) / np.maximum(std20, 1e-12)
        structured = (ent < 1.92) & (vol_ratio <= 2.1)
        bull = structured & (z20 <= -2.0) & (cci <= -115.0) & (rsi7 < 38.0) & ((c > o) | (lw >= 0.40 * rng))
        bear = structured & (z20 >= 2.0) & (cci >= 115.0) & (rsi7 > 62.0) & ((c < o) | (uw >= 0.40 * rng))
        return _sig(bull, bear)

    if strategy_key in ("QNT_CUSUM_BRK_5M", "QNT_CUSUM_BRK_3M"):
        ev = _cusum_events(c, atr, 2.4)
        bull = (ev == 1) & (ema8 > ema21) & (ema21 > ema50) & (adx >= 22.0) & (htf_trend >= 0) & (c > o) & (body >= 0.55 * rng)
        bear = (ev == -1) & (ema8 < ema21) & (ema21 < ema50) & (adx >= 22.0) & (htf_trend <= 0) & (c < o) & (body >= 0.55 * rng)
        return _sig(bull, bear)

    if strategy_key in ("QNT_KAMA_ER_5M", "QNT_KAMA_ER_3M"):
        kama, er = _kama(c, 10, 2, 30)
        eff_ok = er >= 0.42
        bull = eff_ok & (c > kama) & (l <= kama + 0.15 * atr) & (c > o) & (htf_trend >= 0) & (rsi14 >= 45.0) & (rsi14 <= 68.0)
        bear = eff_ok & (c < kama) & (h >= kama - 0.15 * atr) & (c < o) & (htf_trend <= 0) & (rsi14 <= 55.0) & (rsi14 >= 32.0)
        return _sig(bull, bear)

    if strategy_key in ("QNT_VPIN_SR_5M", "QNT_VPIN_SR_1M"):
        clv = ((c - l) - (h - c)) / rng
        flow = clv * np.maximum(v, 1.0)
        vol_sum5 = pd.Series(np.maximum(v, 1.0)).rolling(5, min_periods=5).sum().to_numpy(float)
        ofi5 = pd.Series(flow).rolling(5, min_periods=5).sum().to_numpy(float) / np.maximum(vol_sum5, 1e-12)
        sup20 = pd.Series(l).rolling(20, min_periods=20).min().shift(1).to_numpy(float)
        res20 = pd.Series(h).rolling(20, min_periods=20).max().shift(1).to_numpy(float)
        bull = (l <= sup20 + 0.25 * atr) & (ofi5 >= 0.22) & (rsi7 < 38.0) & ((c > o) | (lw >= 0.40 * rng))
        bear = (h >= res20 - 0.25 * atr) & (ofi5 <= -0.22) & (rsi7 > 62.0) & ((c < o) | (uw >= 0.40 * rng))
        return _sig(bull, bear)

    return np.zeros(len(c), dtype=np.int8)
