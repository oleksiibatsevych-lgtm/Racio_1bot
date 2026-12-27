# -*- coding: utf-8 -*-
"""
V28.1 Time & Levels Pack (strictly causal, non-repainting, vectorized np.int8):
- ASIAN_RANGE_5M:     Fade rejection at narrow 00:00-06:00 UTC Asian corridor (06:00-14:00 UTC).
- ROUND_LVL_5M:       Bounce off .00 / .50 round levels with rejection wick >= 45% of bar range.
- PDH_PDL_SWEEP_5M:   Fakeout sweep beyond previous completed trading day High/Low (Sunday merged into Monday).
- LONDON_FIX_5M:      Mean-reversion reversal after sharp 3-bar impulse ending on previous bar near 16:00 Europe/London (DST-aware).
- POST_NEWS_SPIKE_5M: Proxy reaction 15-30 min (3-6 5m bars) after an anomalous >=3x ATR14 spike bar (NOT news calendar!).
- ADR_STRETCH_5M:     Fade reversal after exhausting >= 85% of rolling 10-day ADR (Sunday merged into Monday; supports df.attrs['adr10'] in live).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

V28_CATEGORIES = {
    "V28_TL": "🕐 Час і рівні V28 (Сесії / PDH-PDL / Round / ADR)",
}

V28_META = {
    "ASIAN_RANGE_5M": {
        "title": "Азійський діапазон 5m",
        "category": "V28_TL", "tf": "5m", "tf_min": 5, "exp": 15,
        "htf": 15, "regime": "RANGE", "priority": 92, "weight": 1.20,
    },
    "ROUND_LVL_5M": {
        "title": "Круглі рівні 00/50 5m",
        "category": "V28_TL", "tf": "5m", "tf_min": 5, "exp": 10,
        "htf": 15, "regime": "RANGE", "priority": 92, "weight": 1.20,
    },
    "PDH_PDL_SWEEP_5M": {
        "title": "PDH/PDL хибний пробій 5m",
        "category": "V28_TL", "tf": "5m", "tf_min": 5, "exp": 15,
        "htf": 60, "regime": "RANGE", "priority": 93, "weight": 1.25,
    },
    "LONDON_FIX_5M": {
        "title": "Лондонський фіксинг 5m",
        "category": "V28_TL", "tf": "5m", "tf_min": 5, "exp": 15,
        "htf": 15, "regime": "RANGE", "priority": 91, "weight": 1.15,
    },
    "POST_NEWS_SPIKE_5M": {
        "title": "Відкат після спайку ≥3×ATR 5m (проксі, не новини)",
        "category": "V28_TL", "tf": "5m", "tf_min": 5, "exp": 15,
        "htf": 15, "regime": "RANGE", "priority": 90, "weight": 1.10,
    },
    "ADR_STRETCH_5M": {
        "title": "Розтягнення ADR за сесію 5m",
        "category": "V28_TL", "tf": "5m", "tf_min": 5, "exp": 15,
        "htf": 60, "regime": "RANGE", "priority": 92, "weight": 1.20,
    },
}


def _extract_ohlc(df: pd.DataFrame, ind: dict | None):
    if ind and all(k in ind for k in ("o", "h", "l", "c")):
        o = np.asarray(ind["o"], dtype=float)
        h = np.asarray(ind["h"], dtype=float)
        l = np.asarray(ind["l"], dtype=float)
        c = np.asarray(ind["c"], dtype=float)
        return o, h, l, c
    cols = {str(col).lower(): col for col in df.columns}
    o = df[cols["open"]].to_numpy(dtype=float)
    h = df[cols["high"]].to_numpy(dtype=float)
    l = df[cols["low"]].to_numpy(dtype=float)
    c = df[cols["close"]].to_numpy(dtype=float)
    return o, h, l, c


def _atr14(h: np.ndarray, l: np.ndarray, c: np.ndarray) -> np.ndarray:
    n = len(c)
    if n == 0:
        return np.zeros(0, dtype=float)
    prev_c = np.empty(n, dtype=float)
    prev_c[0] = c[0]
    prev_c[1:] = c[:-1]
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    return pd.Series(tr).rolling(14, min_periods=5).mean().to_numpy(dtype=float)


def _sig(call_cond: np.ndarray, put_cond: np.ndarray) -> np.ndarray:
    out = np.zeros(len(call_cond), dtype=np.int8)
    out[np.asarray(call_cond, dtype=bool) & ~np.asarray(put_cond, dtype=bool)] = 1
    out[np.asarray(put_cond, dtype=bool) & ~np.asarray(call_cond, dtype=bool)] = -1
    return out


def _utc_index(df: pd.DataFrame) -> pd.DatetimeIndex:
    idx = df.index
    if not isinstance(idx, pd.DatetimeIndex):
        return pd.DatetimeIndex([])
    if idx.tz is None:
        return idx.tz_localize("UTC")
    return idx.tz_convert("UTC")


def _trading_dates_no_sunday(idx_utc: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Fold Sunday (weekday==6) UTC bars into Monday (+1 day) so PDH/PDL and ADR use full trading days."""
    dates = idx_utc.normalize()
    is_sun = dates.weekday == 6
    if np.any(is_sun):
        dates = dates + pd.to_timedelta(np.where(is_sun, 1, 0), unit="D")
    return pd.DatetimeIndex(dates)


def _daily_frame(idx_utc: pd.DatetimeIndex, h: np.ndarray, l: np.ndarray):
    s_h = pd.Series(h, index=idx_utc)
    s_l = pd.Series(l, index=idx_utc)
    tdates = _trading_dates_no_sunday(idx_utc)
    daily_h = s_h.groupby(tdates).max()
    daily_l = s_l.groupby(tdates).min()
    daily_r = daily_h - daily_l
    # Previous completed trading day strictly shifted by 1
    pdh = tdates.map(daily_h.shift(1)).to_numpy(dtype=float)
    pdl = tdates.map(daily_l.shift(1)).to_numpy(dtype=float)
    adr10 = tdates.map(daily_r.rolling(10, min_periods=5).mean().shift(1)).to_numpy(dtype=float)
    # Causal running intraday high/low so far (no lookahead!)
    day_high_sofar = s_h.groupby(tdates).cummax().to_numpy(dtype=float)
    day_low_sofar = s_l.groupby(tdates).cummin().to_numpy(dtype=float)
    return pdh, pdl, adr10, day_high_sofar, day_low_sofar


def eval_v28_strategy(df: pd.DataFrame, strategy_key: str, ind: dict | None = None, pair_name: str = "") -> np.ndarray:
    """Strictly causal evaluator for V28.1 time & level strategies."""
    o, h, l, c = _extract_ohlc(df, ind)
    n = len(c)
    if n < 30:
        return np.zeros(n, dtype=np.int8)

    bar_rng = np.maximum(h - l, 1e-12)
    upper_wick = h - np.maximum(o, c)
    lower_wick = np.minimum(o, c) - l
    bull = c > o
    bear = c < o
    atr = _atr14(h, l, c)
    idx_utc = _utc_index(df)

    if strategy_key == "ROUND_LVL_5M":
        is_jpy = "JPY" in str(pair_name).upper() or (np.nanmedian(c) > 20.0 if np.any(np.isfinite(c)) else False)
        step = 0.50 if is_jpy else 0.0050
        tol = 0.04 if is_jpy else 0.0004
        nearest = np.round(c / step) * step
        touch_sup = (l <= nearest + tol) & (c > nearest) & (lower_wick >= 0.45 * bar_rng) & bull
        touch_res = (h >= nearest - tol) & (c < nearest) & (upper_wick >= 0.45 * bar_rng) & bear
        ok_rng = np.isfinite(atr) & (bar_rng >= 0.5 * atr)
        return _sig(touch_sup & ok_rng, touch_res & ok_rng)

    if strategy_key == "POST_NEWS_SPIKE_5M":
        spike = np.isfinite(atr) & (bar_rng >= 3.0 * atr)
        spike_dir = np.where(c >= o, 1, -1)
        prev_up_spike = np.zeros(n, dtype=bool)
        prev_dn_spike = np.zeros(n, dtype=bool)
        for lag in (3, 4, 5, 6):
            s = np.zeros(n, dtype=bool)
            d = np.zeros(n, dtype=int)
            s[lag:] = spike[:-lag]
            d[lag:] = spike_dir[:-lag]
            prev_up_spike |= s & (d > 0)
            prev_dn_spike |= s & (d < 0)
        calm = np.isfinite(atr) & (bar_rng <= 1.8 * atr)
        call_c = prev_dn_spike & calm & bull & (lower_wick >= 0.25 * bar_rng)
        put_c = prev_up_spike & calm & bear & (upper_wick >= 0.25 * bar_rng)
        return _sig(call_c, put_c)

    if len(idx_utc) != n:
        return np.zeros(n, dtype=np.int8)

    if strategy_key == "ASIAN_RANGE_5M":
        hours = idx_utc.hour.to_numpy()
        dates = idx_utc.normalize()
        asia_mask = (hours >= 0) & (hours < 6)
        s_h = pd.Series(np.where(asia_mask, h, np.nan), index=idx_utc)
        s_l = pd.Series(np.where(asia_mask, l, np.nan), index=idx_utc)
        asia_hi = dates.map(s_h.groupby(dates).max()).to_numpy(dtype=float)
        asia_lo = dates.map(s_l.groupby(dates).min()).to_numpy(dtype=float)
        asia_w = asia_hi - asia_lo
        trade_win = (hours >= 6) & (hours < 14)
        valid_box = np.isfinite(asia_w) & np.isfinite(atr) & (asia_w > 0) & (asia_w <= 6.0 * atr)
        call_c = trade_win & valid_box & (l <= asia_lo) & (c > asia_lo) & bull
        put_c = trade_win & valid_box & (h >= asia_hi) & (c < asia_hi) & bear
        return _sig(call_c, put_c)

    if strategy_key == "PDH_PDL_SWEEP_5M":
        pdh, pdl, _adr, _dh, _dl = _daily_frame(idx_utc, h, l)
        valid = np.isfinite(pdh) & np.isfinite(pdl) & (pdh > pdl)
        call_c = valid & (l < pdl) & (c > pdl) & (lower_wick >= 0.30 * bar_rng) & bull
        put_c = valid & (h > pdh) & (c < pdh) & (upper_wick >= 0.30 * bar_rng) & bear
        return _sig(call_c, put_c)

    if strategy_key == "LONDON_FIX_5M":
        idx_ldn = idx_utc.tz_convert("Europe/London")
        h_ldn = idx_ldn.hour.to_numpy()
        m_ldn = idx_ldn.minute.to_numpy()
        # Window: 15:50 - 16:25 Europe/London (DST-aware)
        in_win = ((h_ldn == 15) & (m_ldn >= 50)) | ((h_ldn == 16) & (m_ldn <= 25))
        # Impulse measured strictly up to the PREVIOUS bar (c[i-1] - c[i-4]), current bar i is the reversal bar
        prev1 = np.empty(n, dtype=float)
        prev4 = np.empty(n, dtype=float)
        prev1[:1] = np.nan
        prev1[1:] = c[:-1]
        prev4[:4] = np.nan
        prev4[4:] = c[:-4]
        impulse = prev1 - prev4
        sharp = np.isfinite(impulse) & np.isfinite(atr) & (np.abs(impulse) >= 1.5 * atr)
        call_c = in_win & sharp & (impulse < 0) & bull & (lower_wick >= 0.20 * bar_rng)
        put_c = in_win & sharp & (impulse > 0) & bear & (upper_wick >= 0.20 * bar_rng)
        return _sig(call_c, put_c)

    if strategy_key == "ADR_STRETCH_5M":
        _pdh, _pdl, adr10, dh_sofar, dl_sofar = _daily_frame(idx_utc, h, l)
        # Live fallback: when 5m window has < 5 full prior days, use cached daily ADR10 from df.attrs or ind
        adr_ext = None
        if ind and ind.get("adr10") is not None:
            adr_ext = float(ind["adr10"])
        elif hasattr(df, "attrs") and df.attrs.get("adr10") is not None:
            adr_ext = float(df.attrs["adr10"])
        if adr_ext is not None and np.isfinite(adr_ext) and adr_ext > 0:
            adr10 = np.where(np.isfinite(adr10) & (adr10 > 0), adr10, adr_ext)
        cur_rng = dh_sofar - dl_sofar
        exhausted = np.isfinite(adr10) & (adr10 > 0) & (cur_rng >= 0.85 * adr10)
        near_hi = np.isfinite(dh_sofar) & (h >= dh_sofar - 0.10 * cur_rng)
        near_lo = np.isfinite(dl_sofar) & (l <= dl_sofar + 0.10 * cur_rng)
        call_c = exhausted & near_lo & bull & (lower_wick >= 0.35 * bar_rng)
        put_c = exhausted & near_hi & bear & (upper_wick >= 0.35 * bar_rng)
        return _sig(call_c, put_c)

    return np.zeros(n, dtype=np.int8)
