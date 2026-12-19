"""Algorithmic ZigZag, linear regression channels, classic chart patterns,
round-level confirmation, Volume Profile (POC), stretch radar, currency strength
matrix, and Risk-On/Risk-Off macro barometer for Racio_1bot V20.

All signal series use CLOSED bars only (no look-ahead bias).
"""
from __future__ import annotations

import logging
import math
import time
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Metadata for backtesting Module A (Channels) & Module B (Classic Patterns)
# ---------------------------------------------------------------------------
CP_STRATEGIES_META: dict[str, dict[str, Any]] = {
    "CP_CH_FLAT_15M": {
        "name": "Канал флет відбиття 15M",
        "tf": "15m",
        "group": "CP_V20",
        "expiry_bars": 4,
        "expiry_min": 60,
        "weight": 1.2,
    },
    "CP_CH_TREND_15M": {
        "name": "Канал тренд відбиття 15M",
        "tf": "15m",
        "group": "CP_V20",
        "expiry_bars": 4,
        "expiry_min": 60,
        "weight": 1.2,
    },
    "CP_CH_FLAT_5M": {
        "name": "Канал флет відбиття 5M",
        "tf": "5m",
        "group": "CP_V20",
        "expiry_bars": 4,
        "expiry_min": 20,
        "weight": 1.1,
    },
    "CP_DBL_BTM_15M": {
        "name": "Подвійне дно/вершина 15M",
        "tf": "15m",
        "group": "CP_V20",
        "expiry_bars": 3,
        "expiry_min": 45,
        "weight": 1.3,
    },
    "CP_INV_HS_15M": {
        "name": "Голова і плечі 15M",
        "tf": "15m",
        "group": "CP_V20",
        "expiry_bars": 3,
        "expiry_min": 45,
        "weight": 1.3,
    },
    "CP_BULL_FLAG_15M": {
        "name": "Прапор (продовження) 15M",
        "tf": "15m",
        "group": "CP_V20",
        "expiry_bars": 3,
        "expiry_min": 45,
        "weight": 1.2,
    },
    "CP_CUP_HANDLE_15M": {
        "name": "Чашка з ручкою 15M",
        "tf": "15m",
        "group": "CP_V20",
        "expiry_bars": 3,
        "expiry_min": 45,
        "weight": 1.2,
    },
    "CP_RECT_BRK_15M": {
        "name": "Прямокутник пробій (Squeeze) 15M",
        "tf": "15m",
        "group": "CP_V20",
        "expiry_bars": 3,
        "expiry_min": 45,
        "weight": 1.2,
    },
}

CORE_11_STRATEGIES: tuple[str, ...] = (
    # 4 winners (Approved = YES in V19 180d backtest)
    "DIV_RSI_15M",
    "EXT_TN_SMC_3M",
    "CLASSIC_FLAT_1M",
    "AO_ZERO_3M",
    # 3 near-misses
    "CLASSIC_TREND_5M",
    "VALUE_CH_1M",
    "VALUE_CH_5M",
    # 4 low max-loss-streak additions
    "EMA_RIB_5M",
    "QNT_VPIN_SR_5M",
    "PAT_FLAG_PB_3M",
    "QNT_OU_ZSCORE_5M",
)

CURRENCIES_7: tuple[str, ...] = ("USD", "EUR", "GBP", "JPY", "CHF", "AUD", "CAD")

_MACRO_CACHE: dict[str, Any] = {"ts": 0.0, "data": None}


# ---------------------------------------------------------------------------
# Basic indicators (self-contained, Wilder smoothing)
# ---------------------------------------------------------------------------
def calc_atr_wilder(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
    n = len(close)
    atr = np.full(n, np.nan, dtype=float)
    if n < 2:
        return atr
    tr = np.zeros(n, dtype=float)
    tr[0] = high[0] - low[0]
    tr[1:] = np.maximum.reduce([
        high[1:] - low[1:],
        np.abs(high[1:] - close[:-1]),
        np.abs(low[1:] - close[:-1]),
    ])
    if n < period:
        return atr
    atr[period - 1] = float(np.mean(tr[:period]))
    alpha = 1.0 / period
    for i in range(period, n):
        atr[i] = atr[i - 1] * (1.0 - alpha) + tr[i] * alpha
    return atr


def calc_rsi_wilder(close: np.ndarray, period: int = 14) -> np.ndarray:
    n = len(close)
    rsi = np.full(n, np.nan, dtype=float)
    if n <= period:
        return rsi
    diff = np.diff(close, prepend=close[0])
    gain = np.where(diff > 0, diff, 0.0)
    loss = np.where(diff < 0, -diff, 0.0)
    avg_g = float(np.mean(gain[1 : period + 1]))
    avg_l = float(np.mean(loss[1 : period + 1]))
    rsi[period] = 100.0 if avg_l == 0 else 100.0 - 100.0 / (1.0 + avg_g / avg_l)
    for i in range(period + 1, n):
        avg_g = (avg_g * (period - 1) + gain[i]) / period
        avg_l = (avg_l * (period - 1) + loss[i]) / period
        rsi[i] = 100.0 if avg_l == 0 else 100.0 - 100.0 / (1.0 + avg_g / avg_l)
    return rsi


def calc_adx(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
    n = len(close)
    adx = np.full(n, np.nan, dtype=float)
    if n < period * 2 + 2:
        return adx
    up = np.diff(high, prepend=high[0])
    dn = -np.diff(low, prepend=low[0])
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    ndm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = np.zeros(n, dtype=float)
    tr[0] = high[0] - low[0]
    tr[1:] = np.maximum.reduce([
        high[1:] - low[1:],
        np.abs(high[1:] - close[:-1]),
        np.abs(low[1:] - close[:-1]),
    ])
    atr = np.zeros(n, dtype=float)
    sp = np.zeros(n, dtype=float)
    sn = np.zeros(n, dtype=float)
    atr[period] = np.sum(tr[1 : period + 1])
    sp[period] = np.sum(pdm[1 : period + 1])
    sn[period] = np.sum(ndm[1 : period + 1])
    for i in range(period + 1, n):
        atr[i] = atr[i - 1] - atr[i - 1] / period + tr[i]
        sp[i] = sp[i - 1] - sp[i - 1] / period + pdm[i]
        sn[i] = sn[i - 1] - sn[i - 1] / period + ndm[i]
    pdi = np.where(atr > 1e-12, 100.0 * sp / np.maximum(atr, 1e-12), 0.0)
    ndi = np.where(atr > 1e-12, 100.0 * sn / np.maximum(atr, 1e-12), 0.0)
    dx = np.where((pdi + ndi) > 1e-12, 100.0 * np.abs(pdi - ndi) / np.maximum(pdi + ndi, 1e-12), 0.0)
    start = period * 2
    adx[start] = float(np.mean(dx[period + 1 : start + 1]))
    for i in range(start + 1, n):
        adx[i] = (adx[i - 1] * (period - 1) + dx[i]) / period
    return adx


# ---------------------------------------------------------------------------
# 1.2 Adaptive ZigZag (no look-ahead: pivots confirmed only when threshold hit)
# ---------------------------------------------------------------------------
def compute_zigzag(
    high: np.ndarray,
    low: np.ndarray,
    atr: np.ndarray,
    mult: float = 1.5,
) -> list[tuple[int, float, int]]:
    """Return list of confirmed pivots: (bar_idx, price, kind) where kind=+1 High, -1 Low."""
    n = len(high)
    pivots: list[tuple[int, float, int]] = []
    if n < 20:
        return pivots
    state = 0  # 0=init, 1=UP, -1=DOWN
    max_p, max_i = high[0], 0
    min_p, min_i = low[0], 0
    for i in range(1, n):
        a = atr[i]
        if not np.isfinite(a) or a <= 0:
            continue
        thr = mult * a
        hi, lo = float(high[i]), float(low[i])
        if state == 0:
            if hi > max_p:
                max_p, max_i = hi, i
            if lo < min_p:
                min_p, min_i = lo, i
            if max_p - lo >= thr:
                pivots.append((max_i, max_p, 1))
                min_p, min_i = lo, i
                state = -1
            elif hi - min_p >= thr:
                pivots.append((min_i, min_p, -1))
                max_p, max_i = hi, i
                state = 1
        elif state == 1:
            if hi >= max_p:
                max_p, max_i = hi, i
            elif max_p - lo >= thr:
                pivots.append((max_i, max_p, 1))
                min_p, min_i = lo, i
                state = -1
        else:
            if lo <= min_p:
                min_p, min_i = lo, i
            elif hi - min_p >= thr:
                pivots.append((min_i, min_p, -1))
                max_p, max_i = hi, i
                state = 1
    return pivots


# ---------------------------------------------------------------------------
# 1.3 Linear Regression Channel + Rule of 4 touches + Undershoot filter
# ---------------------------------------------------------------------------
def _linreg_channel(close_win: np.ndarray, std_mult: float = 2.0):
    w = len(close_win)
    x = np.arange(w, dtype=float)
    xm = (w - 1) * 0.5
    ym = float(np.mean(close_win))
    dx = x - xm
    denom = float(np.dot(dx, dx))
    if denom <= 0:
        return 0.0, ym, 0.0
    slope = float(np.dot(dx, close_win - ym) / denom)
    intercept = ym - slope * xm
    line = slope * x + intercept
    std = float(np.std(close_win - line))
    return slope, intercept, std


def analyze_channel(
    df: pd.DataFrame,
    window: int = 60,
    std_mult: float = 2.0,
    atr_mult_range: tuple[float, float] = (3.0, 8.5),
) -> dict[str, Any] | None:
    """Analyze regression channel on the tail of df (closed bars only)."""
    if df is None or len(df) < max(window, 30):
        return None
    sub = df.tail(window)
    o = sub["open"].to_numpy(dtype=float)
    h = sub["high"].to_numpy(dtype=float)
    l = sub["low"].to_numpy(dtype=float)
    c = sub["close"].to_numpy(dtype=float)
    atr_arr = calc_atr_wilder(df["high"].to_numpy(dtype=float), df["low"].to_numpy(dtype=float), df["close"].to_numpy(dtype=float), 14)
    atr_last = float(atr_arr[-1])
    if not np.isfinite(atr_last) or atr_last <= 0:
        return None
    adx_arr = calc_adx(df["high"].to_numpy(dtype=float), df["low"].to_numpy(dtype=float), df["close"].to_numpy(dtype=float), 14)
    adx_last = float(adx_arr[-1]) if np.isfinite(adx_arr[-1]) else 20.0
    rsi_arr = calc_rsi_wilder(df["close"].to_numpy(dtype=float), 14)
    rsi_last = float(rsi_arr[-1]) if np.isfinite(rsi_arr[-1]) else 50.0

    slope, intercept, std = _linreg_channel(c, std_mult=std_mult)
    width = 2.0 * std_mult * std
    if width <= 0:
        return None
    width_atr = width / atr_last
    norm_slope = slope / atr_last
    if abs(norm_slope) < 0.05:
        ch_type = "FLAT"
    elif norm_slope >= 0.05:
        ch_type = "UP"
    else:
        ch_type = "DOWN"

    x = np.arange(window, dtype=float)
    mid = slope * x + intercept
    upper = mid + std_mult * std
    lower = mid - std_mult * std
    buf = 0.15 * width

    # Count distinct touches (separated by >= 2 bars)
    top_touches = 0
    bot_touches = 0
    last_t = -99
    last_b = -99
    last_wall = 0  # +1 top, -1 bot
    undershoot = False
    for i in range(window - 1):
        hit_top = h[i] >= upper[i] - buf * 0.5 and h[i] <= upper[i] + buf
        hit_bot = l[i] <= lower[i] + buf * 0.5 and l[i] >= lower[i] - buf
        if hit_top and i - last_t >= 3:
            top_touches += 1
            last_t = i
            if last_wall == 1:
                # Hit top again without reaching bottom -> undershoot detected
                mid_min = float(np.min(l[max(0, last_b if last_b > 0 else 0) : i])) if i > 0 else l[i]
                if mid_min > lower[i] + 0.35 * width:
                    undershoot = True
            else:
                undershoot = False
            last_wall = 1
        elif hit_bot and i - last_b >= 3:
            bot_touches += 1
            last_b = i
            if last_wall == -1:
                mid_max = float(np.max(h[max(0, last_t if last_t > 0 else 0) : i])) if i > 0 else h[i]
                if mid_max < upper[i] - 0.35 * width:
                    undershoot = True
            else:
                undershoot = False
            last_wall = -1

    # Trigger check on the last closed bar
    i = window - 1
    body = abs(c[i] - o[i])
    prev_body = abs(c[i - 1] - o[i - 1])
    upper_wick = h[i] - max(o[i], c[i])
    lower_wick = min(o[i], c[i]) - l[i]
    bull_rev = (c[i] > o[i]) and (body >= 0.5 * max(prev_body, 1e-12) or lower_wick >= 1.5 * max(body, 1e-12))
    bear_rev = (c[i] < o[i]) and (body >= 0.5 * max(prev_body, 1e-12) or upper_wick >= 1.5 * max(body, 1e-12))

    in_range = atr_mult_range[0] <= width_atr <= atr_mult_range[1]
    confirmed = top_touches >= 2 and bot_touches >= 2 and in_range

    sig = 0
    reason = ""
    if confirmed and not undershoot:
        # CALL from lower boundary (FLAT or UP channel)
        if ch_type in ("FLAT", "UP") and (l[i] <= lower[i] + buf * 0.4) and (l[i] >= lower[i] - buf) and (c[i] > lower[i]):
            if bull_rev and rsi_last < 35.0:
                sig = 1
                reason = f"Відбиття від нижньої межі ({ch_type}, торкань {bot_touches}+{top_touches}, RSI {rsi_last:.1f})"
        # PUT from upper boundary (FLAT or DOWN channel)
        if sig == 0 and ch_type in ("FLAT", "DOWN") and (h[i] >= upper[i] - buf * 0.4) and (h[i] <= upper[i] + buf) and (c[i] < upper[i]):
            if bear_rev and rsi_last > 65.0:
                sig = -1
                reason = f"Відбиття від верхньої межі ({ch_type}, торкань {bot_touches}+{top_touches}, RSI {rsi_last:.1f})"

    return {
        "type": ch_type,
        "slope": slope,
        "norm_slope": norm_slope,
        "width": width,
        "width_atr": width_atr,
        "adx": adx_last,
        "rsi": rsi_last,
        "top_touches": top_touches,
        "bot_touches": bot_touches,
        "confirmed": confirmed,
        "undershoot": undershoot,
        "upper": float(upper[-1]),
        "mid": float(mid[-1]),
        "lower": float(lower[-1]),
        "upper_start": float(upper[0]),
        "lower_start": float(lower[0]),
        "window": window,
        "signal": sig,
        "reason": reason,
    }


# ---------------------------------------------------------------------------
# Module B: Classic Chart Patterns on closed bars (returns latest pattern dict)
# ---------------------------------------------------------------------------
def detect_latest_pattern(df: pd.DataFrame, zz_mult: float = 1.5) -> dict[str, Any] | None:
    """Detect active breakout/reversal classic chart patterns on tail of df."""
    if df is None or len(df) < 80:
        return None
    sub = df.tail(160)
    o = sub["open"].to_numpy(dtype=float)
    h = sub["high"].to_numpy(dtype=float)
    l = sub["low"].to_numpy(dtype=float)
    c = sub["close"].to_numpy(dtype=float)
    v = sub["volume"].to_numpy(dtype=float) if "volume" in sub.columns else np.ones(len(c))
    atr = calc_atr_wilder(h, l, c, 14)
    a = float(atr[-1])
    if not np.isfinite(a) or a <= 0:
        return None
    n = len(c)
    vol_avg = float(np.mean(v[-21:-1])) if n > 22 else float(np.mean(v))
    vol_boost = (v[-1] >= 1.3 * max(vol_avg, 1e-12))
    pivots = compute_zigzag(h, l, atr, mult=zz_mult)

    # 1. Double Bottom / Top
    if len(pivots) >= 4:
        p0, p1, p2, p3 = pivots[-4], pivots[-3], pivots[-2], pivots[-1]
        # Double Bottom: H0 -> L1 -> H1 -> L2
        if p0[2] == 1 and p1[2] == -1 and p2[2] == 1 and p3[2] == -1:
            dist_bars = p3[0] - p1[0]
            neck = p2[1]
            if (
                10 <= dist_bars <= 55
                and (p0[1] - p1[1]) >= 2.8 * a
                and abs(p3[1] - p1[1]) <= 0.6 * a
                and (neck - min(p1[1], p3[1])) >= 2.2 * a
                and c[-1] > neck
                and c[-2] <= neck
            ):
                return {
                    "key": "CP_DBL_BTM_15M",
                    "name": "Подвійне дно (Double Bottom)",
                    "direction": "CALL",
                    "signal": 1,
                    "neckline": float(neck),
                    "vol_boost": bool(vol_boost),
                    "reason": f"Пробій шиї {neck:.5f}" + (" + обсяг" if vol_boost else ""),
                }
        # Double Top: L0 -> H1 -> L1 -> H2
        if p0[2] == -1 and p1[2] == 1 and p2[2] == -1 and p3[2] == 1:
            dist_bars = p3[0] - p1[0]
            neck = p2[1]
            if (
                10 <= dist_bars <= 55
                and (p1[1] - p0[1]) >= 2.8 * a
                and abs(p3[1] - p1[1]) <= 0.6 * a
                and (max(p1[1], p3[1]) - neck) >= 2.2 * a
                and c[-1] < neck
                and c[-2] >= neck
            ):
                return {
                    "key": "CP_DBL_BTM_15M",
                    "name": "Подвійна вершина (Double Top)",
                    "direction": "PUT",
                    "signal": -1,
                    "neckline": float(neck),
                    "vol_boost": bool(vol_boost),
                    "reason": f"Пробій шиї {neck:.5f}" + (" + обсяг" if vol_boost else ""),
                }

    # 2. Inverse H&S / H&S Top
    if len(pivots) >= 5:
        q1, q2, q3, q4, q5 = pivots[-5:]
        if q1[2] == -1 and q2[2] == 1 and q3[2] == -1 and q4[2] == 1 and q5[2] == -1:
            head_ok = (q3[1] < q1[1] - 1.0 * a) and (q3[1] < q5[1] - 1.0 * a)
            sym_ok = abs(q1[1] - q5[1]) <= 1.0 * a
            t1, t2 = max(1, q3[0] - q1[0]), max(1, q5[0] - q3[0])
            tsym_ok = abs(t1 - t2) / max(t1, t2) <= 0.45
            if head_ok and sym_ok and tsym_ok and q4[0] != q2[0]:
                neck_curr = q4[1] + ((q4[1] - q2[1]) / (q4[0] - q2[0])) * ((n - 1) - q4[0])
                if c[-1] > neck_curr and c[-2] <= neck_curr:
                    return {
                        "key": "CP_INV_HS_15M",
                        "name": "Перевернута голова і плечі",
                        "direction": "CALL",
                        "signal": 1,
                        "neckline": float(neck_curr),
                        "vol_boost": bool(vol_boost),
                        "reason": f"Пробій лінії шиї {neck_curr:.5f}",
                    }
        if q1[2] == 1 and q2[2] == -1 and q3[2] == 1 and q4[2] == -1 and q5[2] == 1:
            head_ok = (q3[1] > q1[1] + 1.0 * a) and (q3[1] > q5[1] + 1.0 * a)
            sym_ok = abs(q1[1] - q5[1]) <= 1.0 * a
            t1, t2 = max(1, q3[0] - q1[0]), max(1, q5[0] - q3[0])
            tsym_ok = abs(t1 - t2) / max(t1, t2) <= 0.45
            if head_ok and sym_ok and tsym_ok and q4[0] != q2[0]:
                neck_curr = q4[1] + ((q4[1] - q2[1]) / (q4[0] - q2[0])) * ((n - 1) - q4[0])
                if c[-1] < neck_curr and c[-2] >= neck_curr:
                    return {
                        "key": "CP_INV_HS_15M",
                        "name": "Голова і плечі (H&S Top)",
                        "direction": "PUT",
                        "signal": -1,
                        "neckline": float(neck_curr),
                        "vol_boost": bool(vol_boost),
                        "reason": f"Пробій лінії шиї {neck_curr:.5f}",
                    }

    # 3. Bull / Bear Flag
    for flag_len in (8, 12, 16):
        if n < flag_len + 12:
            continue
        pole_end = n - 1 - flag_len
        for pole_len in (5, 8):
            pole_start = pole_end - pole_len
            if pole_start < 0:
                continue
            move = c[pole_end] - c[pole_start]
            if abs(move) < 3.8 * a:
                continue
            pole_bars_bull = int(np.sum(c[pole_start + 1 : pole_end + 1] > o[pole_start + 1 : pole_end + 1]))
            pole_bars_bear = int(np.sum(c[pole_start + 1 : pole_end + 1] < o[pole_start + 1 : pole_end + 1]))
            f_c = c[pole_end : n - 1]
            slope, intercept, std = _linreg_channel(f_c, 1.5)
            upper_last = slope * (len(f_c) - 1) + intercept + 1.5 * std
            lower_last = slope * (len(f_c) - 1) + intercept - 1.5 * std
            if move > 0 and pole_bars_bull >= max(3, int(0.68 * pole_len)):
                retrace = (c[pole_end] - float(np.min(l[pole_end : n - 1]))) / move
                if 0.05 <= retrace <= 0.50 and slope <= 0.05 * a and c[-1] > upper_last and c[-2] <= upper_last:
                    return {
                        "key": "CP_BULL_FLAG_15M",
                        "name": "Бичачий прапор (Bull Flag)",
                        "direction": "CALL",
                        "signal": 1,
                        "neckline": float(upper_last),
                        "vol_boost": bool(vol_boost),
                        "reason": f"Пробій полотнища вгору (відкат {retrace*100:.0f}%)",
                    }
            elif move < 0 and pole_bars_bear >= max(3, int(0.68 * pole_len)):
                retrace = (float(np.max(h[pole_end : n - 1])) - c[pole_end]) / abs(move)
                if 0.05 <= retrace <= 0.50 and slope >= -0.05 * a and c[-1] < lower_last and c[-2] >= lower_last:
                    return {
                        "key": "CP_BULL_FLAG_15M",
                        "name": "Ведмежий прапор (Bear Flag)",
                        "direction": "PUT",
                        "signal": -1,
                        "neckline": float(lower_last),
                        "vol_boost": bool(vol_boost),
                        "reason": f"Пробій полотнища вниз (відкат {retrace*100:.0f}%)",
                    }

    # 4. Cup & Handle (bullish)
    if n >= 60:
        for cup_w in (36, 56, 80):
            if n < cup_w + 12:
                continue
            handle_w = 8
            cup_end = n - 1 - handle_w
            cup_start = cup_end - cup_w
            if cup_start < 0:
                continue
            h1 = float(np.max(h[cup_start : cup_start + 5]))
            h2 = float(np.max(h[cup_end - 4 : cup_end + 1]))
            l1 = float(np.min(l[cup_start + 5 : cup_end - 4]))
            cup_h = max(h1, h2) - l1
            if cup_h < 3.0 * a or abs(h1 - h2) > 0.6 * a:
                continue
            cup_c = c[cup_start : cup_end + 1]
            in_bottom_third = float(np.mean(cup_c <= l1 + 0.33 * cup_h))
            l2 = float(np.min(l[cup_end : n - 1]))
            handle_drop = (h2 - l2) / cup_h
            if in_bottom_third >= 0.28 and 0.04 <= handle_drop <= 0.32 and c[-1] > h2 and c[-2] <= h2:
                return {
                    "key": "CP_CUP_HANDLE_15M",
                    "name": "Чашка з ручкою (Cup & Handle)",
                    "direction": "CALL",
                    "signal": 1,
                    "neckline": float(h2),
                    "vol_boost": bool(vol_boost),
                    "reason": f"Пробій правого краю {h2:.5f} (ручка {handle_drop*100:.0f}%)",
                }

    # 5. Rectangle Squeeze Breakout
    if n >= 55:
        win = c[-31:-1]
        hi_r = float(np.max(h[-31:-1]))
        lo_r = float(np.min(l[-31:-1]))
        rng = hi_r - lo_r
        slope, _, _ = _linreg_channel(win, 2.0)
        adx_arr = calc_adx(h, l, c, 14)
        adx_prev = float(adx_arr[-2]) if np.isfinite(adx_arr[-2]) else 25.0
        bb_s = pd.Series(c).rolling(20).std().to_numpy(dtype=float)
        bb_cur = float(bb_s[-2]) if np.isfinite(bb_s[-2]) else 1.0
        bb_min = float(np.nanmin(bb_s[-52:-1])) if n > 53 else bb_cur
        if 2.5 * a <= rng <= 6.5 * a and adx_prev < 22.0 and abs(slope / a) < 0.05 and bb_cur <= bb_min * 1.25:
            buf = 0.15 * rng
            if c[-1] > hi_r + buf * 0.6 and c[-2] <= hi_r + buf * 0.2:
                return {
                    "key": "CP_RECT_BRK_15M",
                    "name": "Прямокутник пробій вгору",
                    "direction": "CALL",
                    "signal": 1,
                    "neckline": float(hi_r),
                    "vol_boost": bool(vol_boost),
                    "reason": f"Вихід із флету/squeeze вгору ({rng/a:.1f} ATR)",
                }
            if c[-1] < lo_r - buf * 0.6 and c[-2] >= lo_r - buf * 0.2:
                return {
                    "key": "CP_RECT_BRK_15M",
                    "name": "Прямокутник пробій вниз",
                    "direction": "PUT",
                    "signal": -1,
                    "neckline": float(lo_r),
                    "vol_boost": bool(vol_boost),
                    "reason": f"Вихід із флету/squeeze вниз ({rng/a:.1f} ATR)",
                }

    return None


# ---------------------------------------------------------------------------
# Fast vectorized/rolling evaluator for 180-day BACKTEST of CP_* strategies
# ---------------------------------------------------------------------------
def evaluate_cp_series(df: pd.DataFrame, strategy_key: str, ind: dict | None = None) -> np.ndarray:
    """Evaluate any CP_* strategy across full historical df (closed bars, no look-ahead)."""
    n = len(df)
    out = np.zeros(n, dtype=np.int8)
    if n < 100:
        return out

    o = df["open"].to_numpy(dtype=float)
    h = df["high"].to_numpy(dtype=float)
    l = df["low"].to_numpy(dtype=float)
    c = df["close"].to_numpy(dtype=float)
    atr = np.asarray(ind["atr14"], dtype=float) if (ind and "atr14" in ind) else calc_atr_wilder(h, l, c, 14)
    rsi = np.asarray(ind["rsi14"], dtype=float) if (ind and "rsi14" in ind) else calc_rsi_wilder(c, 14)
    adx = np.asarray(ind["adx"], dtype=float) if (ind and "adx" in ind) else calc_adx(h, l, c, 14)

    # Channel bounce strategies (fully vectorized rolling linear regression!)
    if strategy_key in ("CP_CH_FLAT_15M", "CP_CH_TREND_15M", "CP_CH_FLAT_5M", "CP_CH_TREND_5M"):
        w = 60
        x = np.arange(w, dtype=float)
        xm = (w - 1) * 0.5
        dx = x - xm
        denom = float(np.dot(dx, dx))
        # Rolling slope via convolution: dot(dx, c_win)
        k_slope = dx[::-1] / denom
        slope = np.convolve(c, k_slope, mode="valid")  # len = n - w + 1
        pad = np.full(w - 1, np.nan)
        slope_f = np.concatenate([pad, slope])
        sma_f = pd.Series(c).rolling(w).mean().to_numpy(dtype=float)
        # Estimate residual std from rolling price variance minus slope variance
        var_y = pd.Series(c).rolling(w).var(ddof=0).to_numpy(dtype=float)
        var_x = float(np.mean(dx * dx))
        res_var = np.maximum(var_y - (slope_f ** 2) * var_x, 0.0)
        std_f = np.sqrt(res_var)
        mid_end = sma_f + slope_f * xm
        upper_end = mid_end + 2.0 * std_f
        lower_end = mid_end - 2.0 * std_f
        width = 4.0 * std_f
        with np.errstate(divide="ignore", invalid="ignore"):
            norm_slope = slope_f / atr
            width_atr = width / atr
        buf = 0.15 * width
        body = np.abs(c - o)
        prev_body = np.r_[body[0], body[:-1]]
        lw = np.minimum(o, c) - l
        uw = h - np.maximum(o, c)
        bull_rev = (c > o) & ((body >= 0.5 * prev_body) | (lw >= 1.5 * np.maximum(body, 1e-12)))
        bear_rev = (c < o) & ((body >= 0.5 * prev_body) | (uw >= 1.5 * np.maximum(body, 1e-12)))
        w_ok = (width_atr >= 3.0) & (width_atr <= 8.5)
        at_bot = (l <= lower_end + 0.4 * buf) & (l >= lower_end - buf) & (c > lower_end)
        at_top = (h >= upper_end - 0.4 * buf) & (h <= upper_end + buf) & (c < upper_end)

        if strategy_key in ("CP_CH_FLAT_15M", "CP_CH_FLAT_5M"):
            flat_ok = w_ok & (np.abs(norm_slope) < 0.05) & (adx < 25.0)
            call_m = flat_ok & at_bot & bull_rev & (rsi < 33.0)
            put_m = flat_ok & at_top & bear_rev & (rsi > 67.0)
        else:
            up_ok = w_ok & (norm_slope >= 0.05)
            dn_ok = w_ok & (norm_slope <= -0.05)
            call_m = up_ok & at_bot & bull_rev & (rsi < 38.0)
            put_m = dn_ok & at_top & bear_rev & (rsi > 62.0)

        out[call_m] = 1
        out[put_m] = -1
        return out

    # Rectangle Squeeze breakout (vectorized)
    if strategy_key == "CP_RECT_BRK_15M":
        s_h = pd.Series(h)
        s_l = pd.Series(l)
        s_c = pd.Series(c)
        hi_r = s_h.rolling(30).max().shift(1).to_numpy(dtype=float)
        lo_r = s_l.rolling(30).min().shift(1).to_numpy(dtype=float)
        rng = hi_r - lo_r
        bb_std = s_c.rolling(20).std().shift(1).to_numpy(dtype=float)
        bb_min = pd.Series(bb_std).rolling(50).min().to_numpy(dtype=float)
        adx_p = pd.Series(adx).shift(1).to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            rng_atr = rng / atr
        sqz = (rng_atr >= 2.5) & (rng_atr <= 6.5) & (adx_p < 22.0) & (bb_std <= bb_min * 1.25)
        buf = 0.15 * rng
        prev_c = np.r_[c[0], c[:-1]]
        call_m = sqz & (c > hi_r + 0.6 * buf) & (prev_c <= hi_r + 0.2 * buf)
        put_m = sqz & (c < lo_r - 0.6 * buf) & (prev_c >= lo_r - 0.2 * buf)
        out[call_m] = 1
        out[put_m] = -1
        return out

    # Fast event-based scan for ZigZag / pattern breakouts (sampled on pivots/breakouts)
    if strategy_key == "CP_BULL_FLAG_15M":
        # Flagpole 6 bars >= 3.8 ATR, then 10-bar consolidation <= 50% retrace, breakout
        for i in range(40, n):
            a = atr[i]
            if not np.isfinite(a) or a <= 0:
                continue
            pole_end = i - 10
            pole_start = i - 16
            mv = c[pole_end] - c[pole_start]
            if abs(mv) < 3.8 * a:
                continue
            if mv > 0:
                hi_f = float(np.max(h[pole_end:i]))
                lo_f = float(np.min(l[pole_end:i]))
                ret = (c[pole_end] - lo_f) / mv
                if 0.05 <= ret <= 0.50 and c[i] > hi_f and c[i - 1] <= hi_f:
                    out[i] = 1
            else:
                hi_f = float(np.max(h[pole_end:i]))
                lo_f = float(np.min(l[pole_end:i]))
                ret = (hi_f - c[pole_end]) / abs(mv)
                if 0.05 <= ret <= 0.50 and c[i] < lo_f and c[i - 1] >= lo_f:
                    out[i] = -1
        return out

    if strategy_key == "CP_CUP_HANDLE_15M":
        for i in range(60, n):
            a = atr[i]
            if not np.isfinite(a) or a <= 0:
                continue
            cup_end = i - 8
            cup_start = cup_end - 36
            h1 = float(np.max(h[cup_start : cup_start + 5]))
            h2 = float(np.max(h[cup_end - 4 : cup_end + 1]))
            l1 = float(np.min(l[cup_start + 5 : cup_end - 4]))
            ch = max(h1, h2) - l1
            if ch < 3.0 * a or abs(h1 - h2) > 0.6 * a:
                continue
            if c[i] <= h2 or c[i - 1] > h2:
                continue
            in_bot = float(np.mean(c[cup_start : cup_end + 1] <= l1 + 0.33 * ch))
            l2 = float(np.min(l[cup_end:i]))
            if in_bot >= 0.28 and 0.04 <= (h2 - l2) / ch <= 0.32:
                out[i] = 1
        return out

    # Double Bottom/Top & H&S using fast causal rolling extrema (no look-ahead)
    pivots = compute_zigzag(h, l, atr, mult=1.5)
    p_idx = 0
    last_fired = -10
    for i in range(60, n):
        while p_idx < len(pivots) and pivots[p_idx][0] < i - 1:
            p_idx += 1
        if i - last_fired < 6:
            continue
        a = atr[i]
        if not np.isfinite(a) or a <= 0:
            continue
        if strategy_key == "CP_DBL_BTM_15M" and p_idx >= 4:
            q0, q1, q2, q3 = pivots[p_idx - 4 : p_idx]
            if q0[2] == 1 and q1[2] == -1 and q2[2] == 1 and q3[2] == -1:
                if 10 <= (q3[0] - q1[0]) <= 55 and (q0[1] - q1[1]) >= 2.8 * a and abs(q3[1] - q1[1]) <= 0.6 * a and (q2[1] - min(q1[1], q3[1])) >= 2.2 * a:
                    if c[i] > q2[1] and c[i - 1] <= q2[1]:
                        out[i] = 1
                        last_fired = i
            elif q0[2] == -1 and q1[2] == 1 and q2[2] == -1 and q3[2] == 1:
                if 10 <= (q3[0] - q1[0]) <= 55 and (q1[1] - q0[1]) >= 2.8 * a and abs(q3[1] - q1[1]) <= 0.6 * a and (max(q1[1], q3[1]) - q2[1]) >= 2.2 * a:
                    if c[i] < q2[1] and c[i - 1] >= q2[1]:
                        out[i] = -1
                        last_fired = i
        elif strategy_key == "CP_INV_HS_15M" and p_idx >= 5:
            q1, q2, q3, q4, q5 = pivots[p_idx - 5 : p_idx]
            if q1[2] == -1 and q2[2] == 1 and q3[2] == -1 and q4[2] == 1 and q5[2] == -1:
                if q3[1] < q1[1] - a and q3[1] < q5[1] - a and abs(q1[1] - q5[1]) <= a and q4[0] != q2[0]:
                    neck = q4[1] + ((q4[1] - q2[1]) / (q4[0] - q2[0])) * (i - q4[0])
                    if c[i] > neck and c[i - 1] <= neck:
                        out[i] = 1
                        last_fired = i
            elif q1[2] == 1 and q2[2] == -1 and q3[2] == 1 and q4[2] == -1 and q5[2] == 1:
                if q3[1] > q1[1] + a and q3[1] > q5[1] + a and abs(q1[1] - q5[1]) <= a and q4[0] != q2[0]:
                    neck = q4[1] + ((q4[1] - q2[1]) / (q4[0] - q2[0])) * (i - q4[0])
                    if c[i] < neck and c[i - 1] >= neck:
                        out[i] = -1
                        last_fired = i
        elif strategy_key == "CP_TRIPLE_BTM_15M" and p_idx >= 5:
            q1, q2, q3, q4, q5 = pivots[p_idx - 5 : p_idx]
            if q1[2] == -1 and q2[2] == 1 and q3[2] == -1 and q4[2] == 1 and q5[2] == -1:
                lows_span = max(q1[1], q3[1], q5[1]) - min(q1[1], q3[1], q5[1])
                neck = max(q2[1], q4[1])
                if lows_span <= 0.8 * a and (neck - min(q1[1], q3[1], q5[1])) >= 2.0 * a and 12 <= (q5[0] - q1[0]) <= 80:
                    if c[i] > neck and c[i - 1] <= neck:
                        out[i] = 1
                        last_fired = i
        elif strategy_key == "CP_TRIPLE_TOP_15M" and p_idx >= 5:
            q1, q2, q3, q4, q5 = pivots[p_idx - 5 : p_idx]
            if q1[2] == 1 and q2[2] == -1 and q3[2] == 1 and q4[2] == -1 and q5[2] == 1:
                highs_span = max(q1[1], q3[1], q5[1]) - min(q1[1], q3[1], q5[1])
                neck = min(q2[1], q4[1])
                if highs_span <= 0.8 * a and (max(q1[1], q3[1], q5[1]) - neck) >= 2.0 * a and 12 <= (q5[0] - q1[0]) <= 80:
                    if c[i] < neck and c[i - 1] >= neck:
                        out[i] = -1
                        last_fired = i
        elif strategy_key in ("CP_ASC_TRI_15M", "CP_DESC_TRI_15M", "CP_SYM_TRI_15M", "CP_FALL_WEDGE_15M", "CP_RISE_WEDGE_15M", "CP_EXPAND_TRI_15M") and p_idx >= 4:
            q0, q1, q2, q3 = pivots[p_idx - 4 : p_idx]
            if q0[2] == 1 and q1[2] == -1 and q2[2] == 1 and q3[2] == -1:
                h1, h2 = q0, q2
                l1, l2 = q1, q3
            elif q0[2] == -1 and q1[2] == 1 and q2[2] == -1 and q3[2] == 1:
                l1, l2 = q0, q2
                h1, h2 = q1, q3
            else:
                continue
            dh = (h2[1] - h1[1]) / max(1, h2[0] - h1[0]) / a
            dl = (l2[1] - l1[1]) / max(1, l2[0] - l1[0]) / a
            span = max(h2[0], l2[0]) - min(h1[0], l1[0])
            if not (8 <= span <= 70):
                continue
            upper_now = h2[1] + ((h2[1] - h1[1]) / max(1, h2[0] - h1[0])) * (i - h2[0])
            lower_now = l2[1] + ((l2[1] - l1[1]) / max(1, l2[0] - l1[0])) * (i - l2[0])
            if strategy_key == "CP_ASC_TRI_15M" and abs(dh) <= 0.04 and dl >= 0.03:
                if c[i] > upper_now and c[i - 1] <= upper_now:
                    out[i] = 1
                    last_fired = i
            elif strategy_key == "CP_DESC_TRI_15M" and abs(dl) <= 0.04 and dh <= -0.03:
                if c[i] < lower_now and c[i - 1] >= lower_now:
                    out[i] = -1
                    last_fired = i
            elif strategy_key == "CP_SYM_TRI_15M" and dh <= -0.03 and dl >= 0.03 and upper_now > lower_now:
                if c[i] > upper_now and c[i - 1] <= upper_now:
                    out[i] = 1
                    last_fired = i
                elif c[i] < lower_now and c[i - 1] >= lower_now:
                    out[i] = -1
                    last_fired = i
            elif strategy_key == "CP_FALL_WEDGE_15M" and dh < -0.04 and dl < -0.015 and dh < dl:
                if c[i] > upper_now and c[i - 1] <= upper_now:
                    out[i] = 1
                    last_fired = i
            elif strategy_key == "CP_RISE_WEDGE_15M" and dh > 0.015 and dl > 0.04 and dl > dh:
                if c[i] < lower_now and c[i - 1] >= lower_now:
                    out[i] = -1
                    last_fired = i
            elif strategy_key == "CP_EXPAND_TRI_15M" and dh >= 0.03 and dl <= -0.03 and (upper_now - lower_now) >= 2.5 * a:
                if h[i] >= upper_now and c[i] < upper_now and c[i] < o[i]:
                    out[i] = -1
                    last_fired = i
                elif l[i] <= lower_now and c[i] > lower_now and c[i] > o[i]:
                    out[i] = 1
                    last_fired = i
        elif strategy_key == "CP_PENNANT_15M" and i >= 24:
            pole_move = c[i - 10] - c[i - 22]
            coil_hi = float(np.max(h[i - 9 : i]))
            coil_lo = float(np.min(l[i - 9 : i]))
            coil_rng = coil_hi - coil_lo
            if abs(pole_move) >= 3.0 * a and 0.2 * a <= coil_rng <= 1.8 * a:
                if pole_move > 0 and c[i] > coil_hi and c[i - 1] <= coil_hi:
                    out[i] = 1
                    last_fired = i
                elif pole_move < 0 and c[i] < coil_lo and c[i - 1] >= coil_lo:
                    out[i] = -1
                    last_fired = i
    return out


# ---------------------------------------------------------------------------
# Factor: Round Levels (.000 / .500) CONFIRMED by S/R + Trend Strength (ADX)
# ---------------------------------------------------------------------------
def analyze_round_level_confluence(
    pair_name: str,
    price: float | None,
    sr_plan: dict | None = None,
    adx_val: float | None = None,
    channel: dict | None = None,
) -> dict[str, Any]:
    """Compute distance to nearest .000/.500 round level and confirm with S/R + ADX."""
    if not price or price <= 0:
        return {"confirmed": False, "level": None, "dist_pips": None, "label": "—"}
    is_jpy = "JPY" in str(pair_name).upper()
    step = 0.50 if is_jpy else 0.0050
    pip = 0.01 if is_jpy else 0.0001
    level = round(price / step) * step
    dist_pips = abs(price - level) / pip
    near_round = dist_pips <= (12.0 if is_jpy else 10.0)

    # Confirm with S/R levels
    sr_confirmed = False
    if isinstance(sr_plan, dict):
        tol = step * 0.22
        for k in ("support", "resistance", "nearest_support", "nearest_resistance"):
            val = sr_plan.get(k)
            if isinstance(val, dict):
                val = val.get("price") or val.get("level")
            if isinstance(val, (int, float)) and abs(float(val) - level) <= tol:
                sr_confirmed = True
                break
        if not sr_confirmed:
            for zone_key in ("supports", "resistances", "zones", "levels"):
                items = sr_plan.get(zone_key) or []
                for it in items:
                    lv = it.get("price", it.get("level")) if isinstance(it, dict) else (it if isinstance(it, (int, float)) else None)
                    if lv is not None and abs(float(lv) - level) <= tol:
                        sr_confirmed = True
                        break
                if sr_confirmed:
                    break

    # Confirm with Trend Strength (ADX)
    adx_num = float(adx_val) if (adx_val is not None and np.isfinite(adx_val)) else None
    if adx_num is None and isinstance(channel, dict):
        adx_num = float(channel.get("adx", 20.0))
    trend_label = "флет" if (adx_num is not None and adx_num < 20) else ("помірний тренд" if (adx_num is not None and adx_num < 28) else "сильний тренд")
    # Round levels react best in flat/moderate trend or at channel boundary
    ch_confirm = bool(isinstance(channel, dict) and (abs(channel.get("upper", 0) - level) <= step * 0.25 or abs(channel.get("lower", 0) - level) <= step * 0.25))
    confirmed = bool(near_round and sr_confirmed and (adx_num is None or adx_num < 32.0 or ch_confirm))

    fmt = f"{level:.3f}" if is_jpy else f"{level:.5f}"
    parts = [f"{fmt} ({dist_pips:.1f} пт)"]
    if confirmed:
        parts.append(f"✅ S/R + {trend_label}")
    elif near_round and sr_confirmed:
        parts.append(f"⚠️ S/R, але {trend_label}")
    elif near_round:
        parts.append(f"слабкий (без S/R, {trend_label})")
    else:
        parts.append("далеко")

    return {
        "confirmed": confirmed,
        "near": near_round,
        "sr_confirmed": sr_confirmed,
        "channel_confirmed": ch_confirm,
        "level": level,
        "dist_pips": round(dist_pips, 1),
        "adx": round(adx_num, 1) if adx_num is not None else None,
        "label": " · ".join(parts),
    }


# ---------------------------------------------------------------------------
# Factor: Volume Profile / Point of Control (POC) for Signal Chart
# ---------------------------------------------------------------------------
def compute_volume_profile_poc(df: pd.DataFrame, bins: int = 20) -> dict[str, Any] | None:
    if df is None or len(df) < 20:
        return None
    h = df["high"].to_numpy(dtype=float)
    l = df["low"].to_numpy(dtype=float)
    c = df["close"].to_numpy(dtype=float)
    v = df["volume"].to_numpy(dtype=float) if "volume" in df.columns else np.ones(len(c))
    lo_all, hi_all = float(np.nanmin(l)), float(np.nanmax(h))
    if not np.isfinite(lo_all) or not np.isfinite(hi_all) or hi_all <= lo_all:
        return None
    edges = np.linspace(lo_all, hi_all, bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    hist, _ = np.histogram(c, bins=edges, weights=np.maximum(v, 1.0))
    poc_idx = int(np.argmax(hist))
    return {"poc": float(centers[poc_idx]), "centers": centers.tolist(), "volumes": hist.tolist()}


# ---------------------------------------------------------------------------
# Bonus: Currency Strength Matrix (5m / 15m / 1h) across 7 currencies
# ---------------------------------------------------------------------------
def compute_currency_strength(frames_by_pair: dict[str, dict[str, pd.DataFrame]]) -> dict[str, dict[str, float]]:
    """Compute normalized relative strength [-100..+100] per currency & timeframe."""
    result: dict[str, dict[str, float]] = {}
    for tf, lookback in (("5m", 6), ("15m", 6), ("60m", 4)):
        scores = {ccy: [] for ccy in CURRENCIES_7}
        for pair, fdict in frames_by_pair.items():
            if "/" not in pair:
                continue
            base, quote = pair.split("/")[:2]
            df = fdict.get(tf) if isinstance(fdict, dict) else None
            if df is None or len(df) <= lookback + 1:
                continue
            c = df["close"].to_numpy(dtype=float)
            ret = (c[-1] - c[-(lookback + 1)]) / max(c[-(lookback + 1)], 1e-12) * 100.0
            if base in scores:
                scores[base].append(ret)
            if quote in scores:
                scores[quote].append(-ret)
        raw = {ccy: (float(np.mean(vals)) if vals else 0.0) for ccy, vals in scores.items()}
        mx = max((abs(v) for v in raw.values()), default=0.0)
        norm = {ccy: (round(v / mx * 100.0, 1) if mx > 1e-9 else 0.0) for ccy, v in raw.items()}
        result[tf] = norm
    return result


# ---------------------------------------------------------------------------
# Bonus: Anomaly / Stretch Radar across pairs
# ---------------------------------------------------------------------------
def detect_stretch_anomaly(pair: str, df5: pd.DataFrame) -> dict[str, Any] | None:
    if df5 is None or len(df5) < 30:
        return None
    o = df5["open"].to_numpy(dtype=float)
    h = df5["high"].to_numpy(dtype=float)
    l = df5["low"].to_numpy(dtype=float)
    c = df5["close"].to_numpy(dtype=float)
    atr = calc_atr_wilder(h, l, c, 14)
    a = float(atr[-1])
    if not np.isfinite(a) or a <= 0:
        return None
    # Consecutive same-color candles
    dirs = np.sign(c - o)
    streak = 0
    last_d = dirs[-1]
    if last_d != 0:
        for d in dirs[::-1]:
            if d == last_d:
                streak += 1
            else:
                break
    # 5-bar displacement in ATR
    move5_atr = (c[-1] - c[-6]) / a
    if abs(move5_atr) >= 2.5 or streak >= 5:
        side = "UP" if (move5_atr > 0 if abs(move5_atr) >= 2.5 else last_d > 0) else "DOWN"
        return {
            "pair": pair,
            "side": side,
            "move5_atr": round(float(move5_atr), 2),
            "streak": int(streak),
            "hint": "PUT (перегрів)" if side == "UP" else "CALL (перепроданість)",
        }
    return None


# ---------------------------------------------------------------------------
# Bonus: Risk-On / Risk-Off Macro Barometer (DXY, Gold, S&P 500)
# ---------------------------------------------------------------------------
def get_macro_barometer(ttl_sec: int = 1800) -> dict[str, Any]:
    now = time.time()
    if _MACRO_CACHE["data"] and (now - _MACRO_CACHE["ts"]) < ttl_sec:
        return _MACRO_CACHE["data"]
    info: dict[str, Any] = {"regime": "NEUTRAL", "label": "Нейтральний", "details": {}}
    try:
        import yfinance as yf
        tickers = {"DXY": "DX-Y.NYB", "GOLD": "GC=F", "SPX": "^GSPC"}
        scores = {}
        for name, sym in tickers.items():
            hist = yf.download(sym, period="5d", interval="1h", progress=False, auto_adjust=True)
            if hist is None or hist.empty or len(hist) < 8:
                continue
            closes = hist["Close"].to_numpy(dtype=float).ravel()
            pct = (closes[-1] - closes[-7]) / max(closes[-7], 1e-9) * 100.0
            scores[name] = round(float(pct), 2)
        info["details"] = scores
        spx = scores.get("SPX", 0.0)
        gold = scores.get("GOLD", 0.0)
        dxy = scores.get("DXY", 0.0)
        risk_score = (1 if spx > 0.2 else (-1 if spx < -0.2 else 0)) + (-1 if gold > 0.35 else (1 if gold < -0.35 else 0)) + (-1 if dxy > 0.25 else (1 if dxy < -0.25 else 0))
        if risk_score <= -1:
            info["regime"] = "RISK_OFF"
            info["label"] = "🛡 Risk-Off (попит на JPY/CHF/USD)"
        elif risk_score >= 1:
            info["regime"] = "RISK_ON"
            info["label"] = "🔥 Risk-On (підтримка AUD/CAD/EUR)"
        else:
            info["regime"] = "NEUTRAL"
            info["label"] = "⚖️ Нейтральний фон"
    except Exception as e:
        logger.debug(f"Macro barometer fallback: {e}")
    _MACRO_CACHE["ts"] = now
    _MACRO_CACHE["data"] = info
    return info


# ---------------------------------------------------------------------------
# Bonus: Anti-Double-Exposure check across correlated currencies
# ---------------------------------------------------------------------------
def check_double_exposure(pair_name: str, direction: str, open_positions: list[dict]) -> str | None:
    """Return a concise warning if a new trade duplicates currency risk of open ones."""
    if "/" not in pair_name or not open_positions:
        return None
    d = str(direction).upper()
    if d not in ("CALL", "PUT"):
        return None
    b_new, q_new = pair_name.upper().split("/")[:2]
    # Exposure vector: CALL = long base, short quote; PUT = short base, long quote
    exp_new = {b_new: (1 if d == "CALL" else -1), q_new: (-1 if d == "CALL" else 1)}
    conflicts = []
    for pos in open_positions:
        tp = str(pos.get("ticker") or pos.get("pair") or "").replace("OANDA:", "").replace("IC MARKETS:", "").strip().upper()
        if len(tp) == 6 and "/" not in tp:
            tp = f"{tp[:3]}/{tp[3:]}"
        if "/" not in tp or tp == pair_name.upper():
            continue
        pd_dir = str(pos.get("signal_type") or pos.get("direction") or "").upper()
        if pd_dir not in ("CALL", "PUT"):
            continue
        b, q = tp.split("/")[:2]
        exp = {b: (1 if pd_dir == "CALL" else -1), q: (-1 if pd_dir == "CALL" else 1)}
        for ccy, sgn in exp_new.items():
            if exp.get(ccy) == sgn:
                side = "LONG" if sgn > 0 else "SHORT"
                conflicts.append(f"{ccy} {side} (вже в {tp} {pd_dir})")
    if not conflicts:
        return None
    return "⚠️ Подвійний ризик: " + "; ".join(sorted(set(conflicts))[:2])


CP_CATEGORIES: dict[str, str] = {
    "CP_V20": "📐 V20 Канали та Фігури",
}

CP_META: dict[str, dict[str, Any]] = {
    "CP_CH_FLAT_15M": {
        "title": "Канал флет відбиття 15m",
        "category": "CP_V20", "tf": "15m", "tf_min": 15, "exp": 60,
        "htf": None, "regime": "RANGE", "priority": 88, "weight": 1.20,
    },
    "CP_CH_TREND_15M": {
        "title": "Канал тренд відбиття 15m",
        "category": "CP_V20", "tf": "15m", "tf_min": 15, "exp": 60,
        "htf": None, "regime": "TREND", "priority": 88, "weight": 1.20,
    },
    "CP_CH_FLAT_5M": {
        "title": "Канал флет відбиття 5m",
        "category": "CP_V20", "tf": "5m", "tf_min": 5, "exp": 20,
        "htf": None, "regime": "RANGE", "priority": 85, "weight": 1.10,
    },
    "CP_DBL_BTM_15M": {
        "title": "Подвійне дно/вершина 15m",
        "category": "CP_V20", "tf": "15m", "tf_min": 15, "exp": 45,
        "htf": None, "regime": "BOTH", "priority": 90, "weight": 1.30,
    },
    "CP_INV_HS_15M": {
        "title": "Голова і плечі 15m",
        "category": "CP_V20", "tf": "15m", "tf_min": 15, "exp": 45,
        "htf": None, "regime": "BOTH", "priority": 90, "weight": 1.30,
    },
    "CP_BULL_FLAG_15M": {
        "title": "Прапор (продовж.) 15m",
        "category": "CP_V20", "tf": "15m", "tf_min": 15, "exp": 45,
        "htf": None, "regime": "TREND", "priority": 87, "weight": 1.20,
    },
    "CP_CUP_HANDLE_15M": {
        "title": "Чашка з ручкою 15m",
        "category": "CP_V20", "tf": "15m", "tf_min": 15, "exp": 45,
        "htf": None, "regime": "TREND", "priority": 87, "weight": 1.20,
    },
    "CP_RECT_BRK_15M": {
        "title": "Прямокутник squeeze 15m",
        "category": "CP_V20", "tf": "15m", "tf_min": 15, "exp": 45,
        "htf": None, "regime": "BOTH", "priority": 88, "weight": 1.20,
    },
    "CP_CH_TREND_5M": {
        "title": "Канал тренд 5m",
        "category": "CP_V20", "tf": "5m", "tf_min": 5, "exp": 20,
        "htf": None, "regime": "TREND", "priority": 85, "weight": 1.10,
    },
    "CP_TRIPLE_BTM_15M": {
        "title": "Потрійне дно 15m",
        "category": "CP_V20", "tf": "15m", "tf_min": 15, "exp": 45,
        "htf": None, "regime": "BOTH", "priority": 89, "weight": 1.25,
    },
    "CP_TRIPLE_TOP_15M": {
        "title": "Потрійна вершина 15m",
        "category": "CP_V20", "tf": "15m", "tf_min": 15, "exp": 45,
        "htf": None, "regime": "BOTH", "priority": 89, "weight": 1.25,
    },
    "CP_ASC_TRI_15M": {
        "title": "Висх. трикутник 15m",
        "category": "CP_V20", "tf": "15m", "tf_min": 15, "exp": 45,
        "htf": None, "regime": "TREND", "priority": 88, "weight": 1.20,
    },
    "CP_DESC_TRI_15M": {
        "title": "Нисх. трикутник 15m",
        "category": "CP_V20", "tf": "15m", "tf_min": 15, "exp": 45,
        "htf": None, "regime": "TREND", "priority": 88, "weight": 1.20,
    },
    "CP_SYM_TRI_15M": {
        "title": "Сим. трикутник 15m",
        "category": "CP_V20", "tf": "15m", "tf_min": 15, "exp": 45,
        "htf": None, "regime": "BOTH", "priority": 87, "weight": 1.15,
    },
    "CP_FALL_WEDGE_15M": {
        "title": "Низхідний клин 15m",
        "category": "CP_V20", "tf": "15m", "tf_min": 15, "exp": 45,
        "htf": None, "regime": "BOTH", "priority": 88, "weight": 1.20,
    },
    "CP_RISE_WEDGE_15M": {
        "title": "Висхідний клин 15m",
        "category": "CP_V20", "tf": "15m", "tf_min": 15, "exp": 45,
        "htf": None, "regime": "BOTH", "priority": 88, "weight": 1.20,
    },
    "CP_EXPAND_TRI_15M": {
        "title": "Розшир. трикутник 15m",
        "category": "CP_V20", "tf": "15m", "tf_min": 15, "exp": 45,
        "htf": None, "regime": "RANGE", "priority": 85, "weight": 1.10,
    },
    "CP_PENNANT_15M": {
        "title": "Вимпел (пробій) 15m",
        "category": "CP_V20", "tf": "15m", "tf_min": 15, "exp": 45,
        "htf": None, "regime": "TREND", "priority": 87, "weight": 1.15,
    },
}
