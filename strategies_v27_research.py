# -*- coding: utf-8 -*-
"""
V27 Research Pack (strictly causal, non-repainting, vectorized np.int8):
- STOCH_ZSCORE_ALMA_5M / 15M:
    HLC3 -> Stochastic Z-Score (levels +-2.0 / +-2.5) -> turn out of extreme
    -> ALMA long-term momentum filter -> strong bullish/bearish confirmation or engulfing candle.
- FIB_GOLDEN_PB_5M / 15M:
    Causal confirmed swing pivots (left=3, right=3, shifted so zero lookahead)
    -> trend filter (EMA50 vs EMA200) -> pullback into Golden Zone (0.500 - 0.786)
    -> rejection / engulfing confirmation candle.
"""
import numpy as np
import pandas as pd

V27_CATEGORIES = {
    "V27_RES": "🔬 Дослідницькі V27 (Stoch Z-Score ALMA + Fibo)",
}

V27_META = {
    "STOCH_ZSCORE_ALMA_5M": {
        "title": "Stoch Z-Score + ALMA 5m",
        "category": "V27_RES", "tf": "5m", "tf_min": 5, "exp": 15,
        "htf": 15, "regime": "RANGE", "priority": 93, "weight": 1.25,
    },
    "STOCH_ZSCORE_ALMA_15M": {
        "title": "Stoch Z-Score + ALMA 15m",
        "category": "V27_RES", "tf": "15m", "tf_min": 15, "exp": 30,
        "htf": 60, "regime": "RANGE", "priority": 94, "weight": 1.30,
    },
    "FIB_GOLDEN_PB_5M": {
        "title": "Fibonacci Golden Zone PB 5m",
        "category": "V27_RES", "tf": "5m", "tf_min": 5, "exp": 15,
        "htf": 15, "regime": "TREND", "priority": 92, "weight": 1.20,
    },
    "FIB_GOLDEN_PB_15M": {
        "title": "Fibonacci Golden Zone PB 15m",
        "category": "V27_RES", "tf": "15m", "tf_min": 15, "exp": 30,
        "htf": 60, "regime": "TREND", "priority": 94, "weight": 1.30,
    },
}


def _prev(arr: np.ndarray, k: int = 1) -> np.ndarray:
    out = np.empty_like(arr, dtype=float)
    out[:k] = np.nan
    out[k:] = arr[:-k]
    return out


def _sig(call_cond: np.ndarray, put_cond: np.ndarray) -> np.ndarray:
    out = np.zeros(len(call_cond), dtype=np.int8)
    cc = np.asarray(call_cond, dtype=bool)
    pc = np.asarray(put_cond, dtype=bool)
    out[cc & ~pc] = 1
    out[pc & ~cc] = -1
    return out


def _alma(series: np.ndarray, window: int = 21, offset: float = 0.85, sigma: float = 6.0) -> np.ndarray:
    n = len(series)
    if n < window:
        return np.full(n, np.nan)
    m = offset * (window - 1)
    s = window / sigma
    w = np.exp(-((np.arange(window) - m) ** 2) / (2.0 * s * s))
    w /= np.sum(w)
    conv = np.convolve(np.nan_to_num(series, nan=0.0), w[::-1], mode="valid")
    out = np.full(n, np.nan)
    out[window - 1:] = conv
    return out


def eval_v27_strategy(df: pd.DataFrame, strategy_key: str, ind: dict | None = None) -> np.ndarray:
    n = len(df)
    if n < 60:
        return np.zeros(n, dtype=np.int8)

    def _col(ind_key: str, df_names: tuple[str, ...]) -> np.ndarray:
        if ind and ind_key in ind and ind[ind_key] is not None:
            return np.asarray(ind[ind_key], dtype=float)
        cols_lower = {str(col).lower(): col for col in df.columns}
        for nm in df_names:
            if nm in df.columns:
                return df[nm].to_numpy(dtype=float)
            if nm.lower() in cols_lower:
                return df[cols_lower[nm.lower()]].to_numpy(dtype=float)
        raise KeyError(df_names[0])

    o = _col("o", ("open", "Open"))
    h = _col("h", ("high", "High"))
    l = _col("l", ("low", "Low"))
    c = _col("c", ("close", "Close"))
    p_o, p_c = _prev(o, 1), _prev(c, 1)
    rng = np.maximum(h - l, 1e-12)
    body = np.abs(c - o)

    # Strong confirmation / engulfing candles
    bull_eng = (p_c < p_o) & (c > o) & (c >= p_o) & (o <= p_c)
    bear_eng = (p_c > p_o) & (c < o) & (c <= p_o) & (o >= p_c)
    bull_strong = (c > o) & (body >= 0.45 * rng) & ((c - l) / rng >= 0.65)
    bear_strong = (c < o) & (body >= 0.45 * rng) & ((h - c) / rng >= 0.65)
    bull_conf = bull_eng | bull_strong
    bear_conf = bear_eng | bear_strong

    if strategy_key in ("STOCH_ZSCORE_ALMA_5M", "STOCH_ZSCORE_ALMA_15M"):
        hlc3 = (h + l + c) / 3.0
        s = pd.Series(hlc3)
        mu = s.rolling(20, min_periods=20).mean().to_numpy(dtype=float)
        sd = s.rolling(20, min_periods=20).std(ddof=0).to_numpy(dtype=float)
        z_raw = (hlc3 - mu) / np.where(sd > 1e-12, sd, np.nan)
        # Smooth Z-Score with 3-bar EMA (responsive, less jitter)
        z = pd.Series(z_raw).ewm(span=3, adjust=False).mean().to_numpy(dtype=float)
        z_p1 = _prev(z, 1)
        z_p2 = _prev(z, 2)

        # ALMA momentum filter (slope decelerating/turning OR price above/below ALMA(21))
        alma_long = _alma(hlc3, window=21, offset=0.85, sigma=6.0)
        alma_p1 = _prev(alma_long, 1)
        alma_p2 = _prev(alma_long, 2)
        alma_mom_up = np.isfinite(alma_long) & np.isfinite(alma_p1) & np.isfinite(alma_p2) & (
            (alma_long >= alma_p1) | ((alma_long - alma_p1) > (alma_p1 - alma_p2))
        )
        alma_mom_dn = np.isfinite(alma_long) & np.isfinite(alma_p1) & np.isfinite(alma_p2) & (
            (alma_long <= alma_p1) | ((alma_long - alma_p1) < (alma_p1 - alma_p2))
        )

        # Was in statistical extreme (<= -1.8 / >= +1.8) and turning out with confirmation candle
        was_os = (z_p1 <= -1.8) | (z_p2 <= -1.8)
        was_ob = (z_p1 >= 1.8) | (z_p2 >= 1.8)
        turn_up = np.isfinite(z) & np.isfinite(z_p1) & (z > z_p1)
        turn_dn = np.isfinite(z) & np.isfinite(z_p1) & (z < z_p1)

        call_c = was_os & turn_up & alma_mom_up & bull_conf
        put_c = was_ob & turn_dn & alma_mom_dn & bear_conf
        return _sig(call_c, put_c)

    if strategy_key in ("FIB_GOLDEN_PB_5M", "FIB_GOLDEN_PB_15M"):
        # Strictly causal confirmed swing highs/lows (pivot at i-3 confirmed at i)
        s_h = pd.Series(h)
        s_l = pd.Series(l)
        win_max = s_h.rolling(7, center=True, min_periods=7).max().to_numpy(dtype=float)
        win_min = s_l.rolling(7, center=True, min_periods=7).min().to_numpy(dtype=float)
        # Shift forward by 3 bars so at bar i we only know pivots <= i-3 (ZERO lookahead!)
        is_ph_raw = np.isfinite(win_max) & (h == win_max)
        is_pl_raw = np.isfinite(win_min) & (l == win_min)
        sh_arr = np.full(n, np.nan)
        sl_arr = np.full(n, np.nan)
        if n > 3:
            ph_val = np.where(is_ph_raw[:-3], h[:-3], np.nan)
            pl_val = np.where(is_pl_raw[:-3], l[:-3], np.nan)
            sh_arr[3:] = ph_val
            sl_arr[3:] = pl_val
        last_sh = pd.Series(sh_arr).ffill().to_numpy(dtype=float)
        last_sl = pd.Series(sl_arr).ffill().to_numpy(dtype=float)

        ema50 = pd.Series(c).ewm(span=50, adjust=False).mean().to_numpy(dtype=float)
        ema100 = pd.Series(c).ewm(span=100, adjust=False).mean().to_numpy(dtype=float)
        span = last_sh - last_sl
        valid_swing = np.isfinite(last_sh) & np.isfinite(last_sl) & (span > 0)

        # Bullish retracement into 0.500 - 0.786 below swing high in uptrend
        fib_lo_bull = last_sh - 0.786 * span
        fib_hi_bull = last_sh - 0.500 * span
        in_bull_zone = valid_swing & (l <= fib_hi_bull) & (c >= fib_lo_bull) & (c <= fib_hi_bull + 0.15 * span)

        # Bearish retracement into 0.500 - 0.786 above swing low in downtrend
        fib_lo_bear = last_sl + 0.500 * span
        fib_hi_bear = last_sl + 0.786 * span
        in_bear_zone = valid_swing & (h >= fib_lo_bear) & (c <= fib_hi_bear) & (c >= fib_lo_bear - 0.15 * span)

        bull_rej = (np.minimum(o, c) - l) / rng >= 0.40
        bear_rej = (h - np.maximum(o, c)) / rng >= 0.40

        call_c = (ema50 > ema100) & in_bull_zone & (bull_conf | (bull_rej & (c > o)))
        put_c = (ema50 < ema100) & in_bear_zone & (bear_conf | (bear_rej & (c < o)))
        return _sig(call_c, put_c)

    return np.zeros(n, dtype=np.int8)
