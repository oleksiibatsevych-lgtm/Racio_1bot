# -*- coding: utf-8 -*-
"""
V28.4 Research Pack (strictly causal, non-repainting, vectorized np.int8):
- V2_PATTERN_SCORE_5M:  Aggregated candlestick pattern score with S/R, BB, RSI, EMA50 context multipliers.
- V2_ATR_BREAK_5M:      Volatility breakout beyond SMA(20) +/- 1.75*ATR(14) with rising ATR and ADX>=25.
- V2_VSA_ANOMALY_3M:    Volume Spread Analysis climax/absorption near rolling S/R with confirmation bar.
- V2_FRACTAL_DIM_5M:    Rolling Fractal Dimension Index (N=20) trend filter (FDI<1.25, ADX>=22, EMA20).
- V2_HARMONIC_PRZ_15M:  Strictly causal Gartley/Bat/Butterfly PRZ reversal on confirmed X-A-B-C swings.
- V2_FUZZY_MA_RSI_5M:   Fuzzy membership blend of EMA20/EMA50 trend and RSI14 pullback with confirmation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

V28_4_CATEGORIES = {
    "V28_4_RES": "🧪 Дослідницькі стратегії V28.4 (Fuzzy / FDI / Harmonic / VSA)",
}

V28_4_META = {
    "V2_PATTERN_SCORE_5M": {
        "title": "Свічковий score з контекстом 5m",
        "category": "V28_4_RES", "tf": "5m", "tf_min": 5, "exp": 5,
        "htf": 15, "regime": "BOTH", "priority": 92, "weight": 1.20,
        "family": "V28_4_PAT",
    },
    "V2_ATR_BREAK_5M": {
        "title": "Прорив ATR-каналу 5m",
        "category": "V28_4_RES", "tf": "5m", "tf_min": 5, "exp": 5,
        "htf": 15, "regime": "TREND", "priority": 91, "weight": 1.15,
        "family": "V28_4_BRK",
    },
    "V2_VSA_ANOMALY_3M": {
        "title": "VSA кульмінація обʼєму 3m",
        "category": "V28_4_RES", "tf": "3m", "tf_min": 3, "exp": 6,
        "htf": 15, "regime": "RANGE", "priority": 91, "weight": 1.15,
        "family": "V28_4_VSA",
    },
    "V2_FRACTAL_DIM_5M": {
        "title": "Фрактальна розмірність FDI 5m",
        "category": "V28_4_RES", "tf": "5m", "tf_min": 5, "exp": 5,
        "htf": 15, "regime": "TREND", "priority": 92, "weight": 1.20,
        "family": "V28_4_FDI",
    },
    "V2_HARMONIC_PRZ_15M": {
        "title": "Гармонічний PRZ (Gartley/Bat/Butterfly) 15m",
        "category": "V28_4_RES", "tf": "15m", "tf_min": 15, "exp": 15,
        "htf": 60, "regime": "RANGE", "priority": 93, "weight": 1.25,
        "family": "V28_4_HARM",
    },
    "V2_FUZZY_MA_RSI_5M": {
        "title": "Fuzzy MA + RSI 5m",
        "category": "V28_4_RES", "tf": "5m", "tf_min": 5, "exp": 5,
        "htf": 15, "regime": "BOTH", "priority": 92, "weight": 1.20,
        "family": "V28_4_FUZZY",
    },
}


def _extract_ohlcv(df: pd.DataFrame, ind: dict | None):
    cols = {str(col).lower(): col for col in df.columns}
    if ind and all(k in ind for k in ("o", "h", "l", "c")):
        o = np.asarray(ind["o"], dtype=float)
        h = np.asarray(ind["h"], dtype=float)
        l = np.asarray(ind["l"], dtype=float)
        c = np.asarray(ind["c"], dtype=float)
    else:
        o = df[cols["open"]].to_numpy(dtype=float)
        h = df[cols["high"]].to_numpy(dtype=float)
        l = df[cols["low"]].to_numpy(dtype=float)
        c = df[cols["close"]].to_numpy(dtype=float)
    if ind and "v" in ind:
        v = np.asarray(ind["v"], dtype=float)
    elif "volume" in cols:
        v = df[cols["volume"]].to_numpy(dtype=float)
    else:
        v = np.ones_like(c)
    return o, h, l, c, v


def _ema(arr: np.ndarray, span: int) -> np.ndarray:
    return pd.Series(arr).ewm(span=span, adjust=False).mean().to_numpy(dtype=float)


def _atr14(h: np.ndarray, l: np.ndarray, c: np.ndarray) -> np.ndarray:
    n = len(c)
    if n == 0:
        return np.zeros(0, dtype=float)
    prev_c = np.empty(n, dtype=float)
    prev_c[0] = c[0]
    prev_c[1:] = c[:-1]
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    return pd.Series(tr).rolling(14, min_periods=5).mean().to_numpy(dtype=float)


def _rsi14(c: np.ndarray) -> np.ndarray:
    s = pd.Series(c)
    d = s.diff()
    gain = d.clip(lower=0.0).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    loss = (-d.clip(upper=0.0)).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0).to_numpy(dtype=float)


def _adx14(h: np.ndarray, l: np.ndarray, c: np.ndarray) -> np.ndarray:
    n = len(c)
    if n < 20:
        return np.zeros(n, dtype=float)
    up = np.diff(h, prepend=h[0])
    dn = -np.diff(l, prepend=l[0])
    plus_dm = np.where((up > dn) & (up > 0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0), dn, 0.0)
    prev_c = np.empty(n, dtype=float)
    prev_c[0] = c[0]
    prev_c[1:] = c[:-1]
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    atr = pd.Series(tr).ewm(alpha=1.0 / 14.0, adjust=False).mean().replace(0.0, np.nan)
    pdi = 100.0 * pd.Series(plus_dm).ewm(alpha=1.0 / 14.0, adjust=False).mean() / atr
    mdi = 100.0 * pd.Series(minus_dm).ewm(alpha=1.0 / 14.0, adjust=False).mean() / atr
    dx = 100.0 * (pdi - mdi).abs() / (pdi + mdi).replace(0.0, np.nan)
    return dx.ewm(alpha=1.0 / 14.0, adjust=False).mean().fillna(0.0).to_numpy(dtype=float)


def _sig(call_cond: np.ndarray, put_cond: np.ndarray) -> np.ndarray:
    out = np.zeros(len(call_cond), dtype=np.int8)
    out = np.where(call_cond & ~put_cond, 1, out).astype(np.int8)
    out = np.where(put_cond & ~call_cond, -1, out).astype(np.int8)
    return out


def _pattern_score_5m(o, h, l, c) -> np.ndarray:
    n = len(c)
    if n < 60:
        return np.zeros(n, dtype=np.int8)
    rng = np.maximum(h - l, 1e-12)
    body = np.abs(c - o)
    upper = h - np.maximum(o, c)
    lower = np.minimum(o, c) - l
    bull_bar = c > o
    bear_bar = c < o

    po = np.roll(o, 1); pc = np.roll(c, 1); ph = np.roll(h, 1); pl = np.roll(l, 1)
    po[0] = o[0]; pc[0] = c[0]; ph[0] = h[0]; pl[0] = l[0]
    p2o = np.roll(o, 2); p2c = np.roll(c, 2)
    p2o[:2] = o[:2]; p2c[:2] = c[:2]

    doji = body <= 0.15 * rng
    inside = (h <= ph) & (l >= pl)
    bull_eng = bull_bar & (pc < po) & (c >= po) & (o <= pc)
    bear_eng = bear_bar & (pc > po) & (c <= po) & (o >= pc)
    bull_pin = (lower >= 0.55 * rng) & (body <= 0.30 * rng)
    bear_pin = (upper >= 0.55 * rng) & (body <= 0.30 * rng)
    m_star = (p2c < p2o) & (np.abs(pc - po) <= 0.35 * np.maximum(ph - pl, 1e-12)) & bull_bar & (c >= 0.5 * (p2o + p2c))
    e_star = (p2c > p2o) & (np.abs(pc - po) <= 0.35 * np.maximum(ph - pl, 1e-12)) & bear_bar & (c <= 0.5 * (p2o + p2c))
    three_w = bull_bar & (pc > po) & (p2c > p2o) & (c > pc) & (pc > p2c)
    three_b = bear_bar & (pc < po) & (p2c < p2o) & (c < pc) & (pc < p2c)

    b_raw = (
        np.where(doji | inside, 1.0, 0.0) * np.where(bull_bar, 1.0, 0.0)
        + np.where(bull_eng | bull_pin, 2.0, 0.0)
        + np.where(m_star | three_w, 3.0, 0.0)
    )
    s_raw = (
        np.where(doji | inside, 1.0, 0.0) * np.where(bear_bar, 1.0, 0.0)
        + np.where(bear_eng | bear_pin, 2.0, 0.0)
        + np.where(e_star | three_b, 3.0, 0.0)
    )

    sma20 = pd.Series(c).rolling(20, min_periods=10).mean().to_numpy(dtype=float)
    std20 = pd.Series(c).rolling(20, min_periods=10).std().fillna(0.0).to_numpy(dtype=float)
    bb_lo = sma20 - 2.0 * std20
    bb_hi = sma20 + 2.0 * std20
    atr = np.maximum(_atr14(h, l, c), 1e-12)
    sup = pd.Series(l).rolling(20, min_periods=10).min().shift(1).to_numpy(dtype=float)
    res = pd.Series(h).rolling(20, min_periods=10).max().shift(1).to_numpy(dtype=float)
    rsi = _rsi14(c)
    ema50 = _ema(c, 50)

    b_mult = np.ones(n, dtype=float)
    s_mult = np.ones(n, dtype=float)
    b_mult = np.where(np.isfinite(sup) & (np.abs(l - sup) <= 0.35 * atr), b_mult * 1.5, b_mult)
    s_mult = np.where(np.isfinite(res) & (np.abs(h - res) <= 0.35 * atr), s_mult * 1.5, s_mult)
    b_mult = np.where(l <= bb_lo, b_mult * 1.3, b_mult)
    s_mult = np.where(h >= bb_hi, s_mult * 1.3, s_mult)
    b_mult = np.where(rsi < 30.0, b_mult * 1.3, b_mult)
    s_mult = np.where(rsi > 70.0, s_mult * 1.3, s_mult)
    b_mult = np.where(c >= ema50, b_mult * 1.5, b_mult * 0.5)
    s_mult = np.where(c <= ema50, s_mult * 1.5, s_mult * 0.5)

    b_score2 = pd.Series(b_raw * b_mult).rolling(2, min_periods=1).sum().to_numpy(dtype=float)
    s_score2 = pd.Series(s_raw * s_mult).rolling(2, min_periods=1).sum().to_numpy(dtype=float)
    valid = np.arange(n) >= 55
    return _sig(valid & (b_score2 >= 5.0) & (b_score2 > s_score2) & bull_bar,
                valid & (s_score2 >= 5.0) & (s_score2 > b_score2) & bear_bar)


def _atr_break_5m(o, h, l, c) -> np.ndarray:
    n = len(c)
    if n < 35:
        return np.zeros(n, dtype=np.int8)
    sma20 = pd.Series(c).rolling(20, min_periods=10).mean().to_numpy(dtype=float)
    atr = _atr14(h, l, c)
    adx = _adx14(h, l, c)
    upper = sma20 + 1.75 * atr
    lower = sma20 - 1.75 * atr
    prev_c = np.roll(c, 1); prev_c[0] = c[0]
    prev_u = np.roll(upper, 1); prev_u[0] = upper[0]
    prev_l = np.roll(lower, 1); prev_l[0] = lower[0]
    prev_atr = np.roll(atr, 1); prev_atr[0] = atr[0]
    atr_up = atr > prev_atr
    valid = np.arange(n) >= 30
    call_c = valid & (c > upper) & (prev_c <= prev_u) & atr_up & (adx >= 25.0)
    put_c = valid & (c < lower) & (prev_c >= prev_l) & atr_up & (adx >= 25.0)
    return _sig(call_c, put_c)


def _vsa_anomaly_3m(o, h, l, c, v) -> np.ndarray:
    n = len(c)
    if n < 35:
        return np.zeros(n, dtype=np.int8)
    rng = np.maximum(h - l, 1e-12)
    body = np.abs(c - o)
    v_ma = pd.Series(v).rolling(20, min_periods=10).mean().replace(0.0, np.nan).to_numpy(dtype=float)
    vol_ratio = np.where(np.isfinite(v_ma) & (v_ma > 0), v / v_ma, 1.0)
    climax_prev = np.roll((vol_ratio >= 2.0) & (body <= 0.35 * rng), 1)
    climax_prev[0] = False
    prev_bear = np.roll(c < o, 1); prev_bear[0] = False
    prev_bull = np.roll(c > o, 1); prev_bull[0] = False
    prev_l = np.roll(l, 1); prev_l[0] = l[0]
    prev_h = np.roll(h, 1); prev_h[0] = h[0]
    sup = pd.Series(l).rolling(20, min_periods=10).min().shift(2).to_numpy(dtype=float)
    res = pd.Series(h).rolling(20, min_periods=10).max().shift(2).to_numpy(dtype=float)
    atr = np.maximum(_atr14(h, l, c), 1e-12)
    valid = np.arange(n) >= 25
    call_c = valid & climax_prev & prev_bear & np.isfinite(sup) & (np.abs(prev_l - sup) <= 0.6 * atr) & (c > o)
    put_c = valid & climax_prev & prev_bull & np.isfinite(res) & (np.abs(prev_h - res) <= 0.6 * atr) & (c < o)
    return _sig(call_c, put_c)


def _fractal_dim_5m(o, h, l, c) -> np.ndarray:
    n = len(c)
    N = 20
    if n < N + 25:
        return np.zeros(n, dtype=np.int8)
    abs_dc = np.abs(np.diff(c, prepend=c[0]))
    L = pd.Series(abs_dc).rolling(N, min_periods=N).sum().to_numpy(dtype=float)
    H = (pd.Series(h).rolling(N, min_periods=N).max() - pd.Series(l).rolling(N, min_periods=N).min()).to_numpy(dtype=float)
    diag = np.sqrt(L * L + H * H)
    with np.errstate(divide="ignore", invalid="ignore"):
        fdi = 1.0 + (np.log(np.maximum(L, 1e-12)) - np.log(np.maximum(diag, 1e-12))) / np.log(2.0)
    ema20 = _ema(c, 20)
    adx = _adx14(h, l, c)
    valid = (np.arange(n) >= N + 20) & np.isfinite(fdi)
    return _sig(valid & (fdi < 1.25) & (adx >= 22.0) & (c > ema20),
                valid & (fdi < 1.25) & (adx >= 22.0) & (c < ema20))


def _harmonic_prz_15m(o, h, l, c) -> np.ndarray:
    """Strictly causal harmonic PRZ detector using pivots confirmed L=2 bars earlier."""
    n = len(c)
    out = np.zeros(n, dtype=np.int8)
    if n < 50:
        return out
    L = 2
    piv_hi_idx = []
    piv_hi_val = []
    piv_lo_idx = []
    piv_lo_val = []
    pivots = []  # list of (idx, kind 'H'/'L', price)
    rng = np.maximum(h - l, 1e-12)
    upper = h - np.maximum(o, c)
    lower = np.minimum(o, c) - l

    for i in range(2 * L, n):
        k = i - L  # candidate pivot confirmed strictly at bar i
        is_hi = h[k] >= np.max(h[k - L : k + L + 1]) and h[k] > np.max(h[k - L : k])
        is_lo = l[k] <= np.min(l[k - L : k + L + 1]) and l[k] < np.min(l[k - L : k])
        if is_hi and (not pivots or pivots[-1][1] != "H"):
            pivots.append((k, "H", float(h[k])))
        elif is_lo and (not pivots or pivots[-1][1] != "L"):
            pivots.append((k, "L", float(l[k])))
        if len(pivots) < 4:
            continue
        pX, pA, pB, pC = pivots[-4], pivots[-3], pivots[-2], pivots[-1]
        if (i - pC[0]) > 20:
            continue
        xa = abs(pA[2] - pX[2])
        if xa < 1e-9:
            continue
        ab_r = abs(pB[2] - pA[2]) / xa
        ab = abs(pB[2] - pA[2])
        if ab < 1e-9:
            continue
        bc_r = abs(pC[2] - pB[2]) / ab
        if not (0.35 <= bc_r <= 0.90):
            continue

        # Identify target D ratio band for Gartley / Bat / Butterfly
        d_ratios = []
        if 0.55 <= ab_r <= 0.68:
            d_ratios.append(0.786)  # Gartley
        if 0.38 <= ab_r <= 0.58:
            d_ratios.append(0.886)  # Bat
        if 0.72 <= ab_r <= 0.85:
            d_ratios.append(1.272)  # Butterfly
        if not d_ratios:
            continue

        # Bullish X(L)-A(H)-B(L)-C(H) -> D near A - dr*XA
        if pX[1] == "L" and pA[1] == "H" and pB[1] == "L" and pC[1] == "H":
            bull_conf = (c[i] > o[i]) and (lower[i] >= 0.45 * rng[i])
            if bull_conf:
                for dr in d_ratios:
                    d_lvl = pA[2] - dr * xa
                    if l[i] <= d_lvl + 0.08 * xa and c[i] >= d_lvl - 0.05 * xa:
                        out[i] = 1
                        break
        # Bearish X(H)-A(L)-B(H)-C(L) -> D near A + dr*XA
        elif pX[1] == "H" and pA[1] == "L" and pB[1] == "H" and pC[1] == "L":
            bear_conf = (c[i] < o[i]) and (upper[i] >= 0.45 * rng[i])
            if bear_conf:
                for dr in d_ratios:
                    d_lvl = pA[2] + dr * xa
                    if h[i] >= d_lvl - 0.08 * xa and c[i] <= d_lvl + 0.05 * xa:
                        out[i] = -1
                        break
    return out


def _fuzzy_ma_rsi_5m(o, h, l, c) -> np.ndarray:
    n = len(c)
    if n < 60:
        return np.zeros(n, dtype=np.int8)
    ema20 = _ema(c, 20)
    ema50 = _ema(c, 50)
    atr = np.maximum(_atr14(h, l, c), 1e-12)
    rsi = _rsi14(c)

    trend_bull = np.clip((ema20 - ema50) / (atr * 1.5), 0.0, 1.0)
    trend_bear = np.clip((ema50 - ema20) / (atr * 1.5), 0.0, 1.0)
    os_deg = np.clip((40.0 - rsi) / 20.0, 0.0, 1.0)
    ob_deg = np.clip((rsi - 60.0) / 20.0, 0.0, 1.0)

    call_score = trend_bull * 0.6 + os_deg * 0.4
    put_score = trend_bear * 0.6 + ob_deg * 0.4
    valid = np.arange(n) >= 55
    return _sig(
        valid & (call_score >= 0.75) & (trend_bull > 0.30) & (os_deg > 0.30) & (c > o),
        valid & (put_score >= 0.75) & (trend_bear > 0.30) & (ob_deg > 0.30) & (c < o),
    )


def eval_v28_4_strategy(key: str, df: pd.DataFrame, ind: dict | None = None) -> np.ndarray:
    if df is None or len(df) == 0:
        return np.zeros(0, dtype=np.int8)
    o, h, l, c, v = _extract_ohlcv(df, ind)
    if key == "V2_PATTERN_SCORE_5M":
        return _pattern_score_5m(o, h, l, c)
    if key == "V2_ATR_BREAK_5M":
        return _atr_break_5m(o, h, l, c)
    if key == "V2_VSA_ANOMALY_3M":
        return _vsa_anomaly_3m(o, h, l, c, v)
    if key == "V2_FRACTAL_DIM_5M":
        return _fractal_dim_5m(o, h, l, c)
    if key == "V2_HARMONIC_PRZ_15M":
        return _harmonic_prz_15m(o, h, l, c)
    if key == "V2_FUZZY_MA_RSI_5M":
        return _fuzzy_ma_rsi_5m(o, h, l, c)
    return np.zeros(len(c), dtype=np.int8)
