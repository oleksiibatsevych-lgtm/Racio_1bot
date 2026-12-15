# -*- coding: utf-8 -*-
"""
strategies_external_v6.py
Формалізовані стратегії та фільтри з зовнішніх джерел (адаптовані під FX 1m/3m/5m, без OTC і без Мартингейлу):
1. TradeNova SMC (EXT_TN_SMC_5M / 3M): HTF тренд + Liquidity Sweep + Displacement + OB/FVG ретест + свічка підтвердження.
2. Sasha ProTrade Supertrend + Parabolic SAR (EXT_ST_SAR_5M / 3M): ATR(7, 2.5) + SAR(0.02, 0.2) + ADX.
3. Sasha ProTrade Keltner + Vortex (EXT_KC_VORTEX_5M / 3M): Keltner(12, 6, 2.0) + Vortex(6) + фільтр свічки.
4. DIMA 1% EMA(10)/EMA(25) (EXT_DIMA_EMA_1M): чистий перетин для бенчмарку + опційний трендовий фільтр.
5. Aroon(14) фільтр «тренд vs флет».
Усі розрахунки строго каузальні.
"""
import numpy as np
import pandas as pd

V6_CATEGORIES = {
    "EXT_V6": "🧪 Адаптовані (TradeNova / ST+SAR / KC+Vortex)",
}

V6_META = {
    "EXT_TN_SMC_5M": {"title": "TradeNova SMC OB+FVG 5m", "category": "EXT_V6", "tf": "5m", "tf_min": 5, "exp": 10, "htf": 15, "regime": "PA", "priority": 97, "weight": 1.35},
    "EXT_TN_SMC_3M": {"title": "TradeNova SMC OB+FVG 3m", "category": "EXT_V6", "tf": "3m", "tf_min": 3, "exp": 6, "htf": 15, "regime": "PA", "priority": 95, "weight": 1.30},
    "EXT_ST_SAR_5M": {"title": "Supertrend + SAR 5m", "category": "EXT_V6", "tf": "5m", "tf_min": 5, "exp": 10, "htf": 15, "regime": "TREND", "priority": 95, "weight": 1.25},
    "EXT_ST_SAR_3M": {"title": "Supertrend + SAR 3m", "category": "EXT_V6", "tf": "3m", "tf_min": 3, "exp": 6, "htf": 15, "regime": "TREND", "priority": 93, "weight": 1.20},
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


def _supertrend(h: np.ndarray, l: np.ndarray, c: np.ndarray, period: int = 7, mult: float = 2.5) -> np.ndarray:
    n = len(c)
    direction = np.zeros(n, dtype=np.int8)
    if n < period + 2:
        return direction
    tr = np.maximum(h - l, np.maximum(np.abs(h - _prev(c, 1)), np.abs(l - _prev(c, 1))))
    tr[0] = h[0] - l[0]
    atr = pd.Series(tr).ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean().to_numpy(float)
    hl2 = (h + l) * 0.5
    upper = hl2 + mult * atr
    lower = hl2 - mult * atr
    f_up = upper.copy()
    f_lo = lower.copy()
    st_dir = 1
    for i in range(period, n):
        if np.isnan(atr[i]):
            continue
        f_up[i] = upper[i] if (upper[i] < f_up[i - 1] or c[i - 1] > f_up[i - 1]) else f_up[i - 1]
        f_lo[i] = lower[i] if (lower[i] > f_lo[i - 1] or c[i - 1] < f_lo[i - 1]) else f_lo[i - 1]
        if st_dir == 1 and c[i] < f_lo[i]:
            st_dir = -1
        elif st_dir == -1 and c[i] > f_up[i]:
            st_dir = 1
        direction[i] = st_dir
    return direction


def _parabolic_sar(h: np.ndarray, l: np.ndarray, step: float = 0.02, max_af: float = 0.2) -> np.ndarray:
    n = len(h)
    sar = np.full(n, np.nan)
    if n < 5:
        return sar
    bull = True
    af = step
    ep = h[0]
    sar[0] = l[0]
    for i in range(1, n):
        prev_sar = sar[i - 1]
        cur_sar = prev_sar + af * (ep - prev_sar)
        if bull:
            cur_sar = min(cur_sar, l[i - 1], l[i - 2] if i >= 2 else l[i - 1])
            if l[i] < cur_sar:
                bull = False
                cur_sar = ep
                ep = l[i]
                af = step
            else:
                if h[i] > ep:
                    ep = h[i]
                    af = min(af + step, max_af)
        else:
            cur_sar = max(cur_sar, h[i - 1], h[i - 2] if i >= 2 else h[i - 1])
            if h[i] > cur_sar:
                bull = True
                cur_sar = ep
                ep = h[i]
                af = step
            else:
                if l[i] < ep:
                    ep = l[i]
                    af = min(af + step, max_af)
        sar[i] = cur_sar
    return sar


def _vortex(h: np.ndarray, l: np.ndarray, c: np.ndarray, period: int = 6) -> tuple[np.ndarray, np.ndarray]:
    pc = _prev(c, 1)
    ph = _prev(h, 1)
    pl = _prev(l, 1)
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    vm_p = np.abs(h - pl)
    vm_m = np.abs(l - ph)
    s_tr = pd.Series(tr).rolling(period, min_periods=period).sum().to_numpy(float)
    vi_p = pd.Series(vm_p).rolling(period, min_periods=period).sum().to_numpy(float) / np.maximum(s_tr, 1e-12)
    vi_m = pd.Series(vm_m).rolling(period, min_periods=period).sum().to_numpy(float) / np.maximum(s_tr, 1e-12)
    return vi_p, vi_m


def aroon_trend_mask(h: np.ndarray, l: np.ndarray, period: int = 14, min_diff: float = 30.0) -> np.ndarray:
    s_h = pd.Series(h)
    s_l = pd.Series(l)
    up_idx = s_h.rolling(period + 1, min_periods=period + 1).apply(lambda x: float(np.argmax(x)), raw=True).to_numpy(float)
    dn_idx = s_l.rolling(period + 1, min_periods=period + 1).apply(lambda x: float(np.argmin(x)), raw=True).to_numpy(float)
    aroon_up = (up_idx / period) * 100.0
    aroon_dn = (dn_idx / period) * 100.0
    return np.abs(aroon_up - aroon_dn) >= min_diff


def ema10_25_trend(c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s = pd.Series(c)
    e10 = s.ewm(span=10, adjust=False).mean().to_numpy(float)
    e25 = s.ewm(span=25, adjust=False).mean().to_numpy(float)
    return e10, e25


def eval_v6_external_strategy(df: pd.DataFrame, strategy_key: str, ind: dict, htf_trend: np.ndarray) -> np.ndarray:
    o, h, l, c = ind["o"], ind["h"], ind["l"], ind["c"]
    atr = ind["atr14"]
    adx = ind.get("adx", np.full_like(c, 20.0))
    rsi7 = ind["rsi7"]
    rng = np.maximum(h - l, 1e-12)
    body = np.abs(c - o)
    lw = np.minimum(o, c) - l
    uw = h - np.maximum(o, c)

    if strategy_key in ("EXT_TN_SMC_5M", "EXT_TN_SMC_3M"):
        # TradeNova SMC:
        # 1) Liquidity sweep of 15-bar low/high in recent 2-4 bars
        # 2) Displacement + FVG (gap between bar t-3 high and bar t-1 low for bull, or vice versa)
        # 3) Retest into FVG/OB zone + confirmation candle + HTF trend >= 0 / <= 0
        lo15 = pd.Series(l).rolling(15, min_periods=15).min().shift(3).to_numpy(float)
        hi15 = pd.Series(h).rolling(15, min_periods=15).max().shift(3).to_numpy(float)
        swept_lo = (_prev(l, 2) < lo15) | (_prev(l, 3) < lo15)
        swept_hi = (_prev(h, 2) > hi15) | (_prev(h, 3) > hi15)
        bull_disp = (_prev(c, 1) - _prev(o, 1)) >= 0.45 * atr
        bear_disp = (_prev(o, 1) - _prev(c, 1)) >= 0.45 * atr
        fvg_bull = _prev(l, 1) > _prev(h, 3)
        fvg_bear = _prev(h, 1) < _prev(l, 3)
        bull_ret = swept_lo & bull_disp & (fvg_bull | (_prev(c, 1) > _prev(h, 2))) & (l <= _prev(h, 2) + 0.15 * atr) & (c > o) & (htf_trend >= 0)
        bear_ret = swept_hi & bear_disp & (fvg_bear | (_prev(c, 1) < _prev(l, 2))) & (h >= _prev(l, 2) - 0.15 * atr) & (c < o) & (htf_trend <= 0)
        return _sig(bull_ret, bear_ret)

    if strategy_key in ("EXT_ST_SAR_5M", "EXT_ST_SAR_3M"):
        st = _supertrend(h, l, c, period=7, mult=2.5)
        sar = _parabolic_sar(h, l, step=0.02, max_af=0.2)
        sar_bull = c > sar
        sar_bear = c < sar
        prev_st = _prev(st.astype(float), 1)
        prev_sar_bull = _prev(sar_bull.astype(float), 1) > 0.5
        prev_sar_bear = _prev(sar_bear.astype(float), 1) > 0.5
        # Fresh alignment (either ST or SAR just flipped into agreement) + ADX >= 20 + HTF agreement
        flip_bull = (st == 1) & sar_bull & ((prev_st != 1) | (~prev_sar_bull)) & (adx >= 20.0) & (c > o) & (htf_trend >= 0)
        flip_bear = (st == -1) & sar_bear & ((prev_st != -1) | (~prev_sar_bear)) & (adx >= 20.0) & (c < o) & (htf_trend <= 0)
        return _sig(flip_bull, flip_bear)

    if strategy_key in ("EXT_KC_VORTEX_5M", "EXT_KC_VORTEX_3M"):
        ema12 = pd.Series(c).ewm(span=12, adjust=False).mean().to_numpy(float)
        tr = np.maximum(h - l, np.maximum(np.abs(h - _prev(c, 1)), np.abs(l - _prev(c, 1))))
        atr6 = pd.Series(tr).ewm(alpha=1.0 / 6.0, min_periods=6, adjust=False).mean().to_numpy(float)
        kc_up = ema12 + 2.0 * atr6
        kc_lo = ema12 - 2.0 * atr6
        vip, vim = _vortex(h, l, c, period=6)
        pvip, pvim = _prev(vip, 1), _prev(vim, 1)
        bull = ((l <= kc_lo) | (_prev(l, 1) <= _prev(kc_lo, 1))) & (vip > vim) & (pvip <= pvim) & (rsi7 < 42.0) & ((c > o) | (lw >= 0.40 * rng))
        bear = ((h >= kc_up) | (_prev(h, 1) >= _prev(kc_up, 1))) & (vip < vim) & (pvip >= pvim) & (rsi7 > 58.0) & ((c < o) | (uw >= 0.40 * rng))
        return _sig(bull, bear)

    if strategy_key == "EXT_DIMA_EMA_1M":
        e10, e25 = ema10_25_trend(c)
        pe10, pe25 = _prev(e10, 1), _prev(e25, 1)
        bull = (e10 > e25) & (pe10 <= pe25)
        bear = (e10 < e25) & (pe10 >= pe25)
        return _sig(bull, bear)

    return np.zeros(len(c), dtype=np.int8)
