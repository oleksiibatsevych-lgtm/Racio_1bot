# -*- coding: utf-8 -*-
"""100 додаткових унікальних суворо каузальних стратегій (V2) для Racio_1bot."""
import numpy as np
import pandas as pd

EXTENDED_CATEGORIES_V2 = {
    "V2_MR": "🧪 V2: Осцилятори та Відбій",
    "V2_TR": "🧪 V2: Тренд і Відкати",
    "V2_PA": "🧪 V2: Price Action і Свічки",
    "V2_VOL": "🧪 V2: Стиснення та Пробій",
    "V2_DIV": "🧪 V2: Дивергенції та Комбо",
}


def _meta(title, cat, tf, exp, htf, regime, prio=86, w=1.10):
    tf_min = int(tf.rstrip("m"))
    return {
        "title": title,
        "category": cat,
        "tf": tf,
        "tf_min": tf_min,
        "exp": exp,
        "htf": htf,
        "regime": regime,
        "priority": prio,
        "weight": w,
    }


EXTENDED_META_V2 = {
    # --- V2_MR (20) ---
    "V2_CCI150_1M": _meta("V2 CCI ±150 1m", "V2_MR", "1m", 3, 5, "RANGE", 84, 1.05),
    "V2_CCI150_3M": _meta("V2 CCI ±150 3m", "V2_MR", "3m", 6, 15, "RANGE", 85, 1.08),
    "V2_CCI150_5M": _meta("V2 CCI ±150 5m", "V2_MR", "5m", 10, 15, "RANGE", 87, 1.12),
    "V2_CCI200_5M": _meta("V2 CCI ±200 5m", "V2_MR", "5m", 10, None, "RANGE", 88, 1.15),
    "V2_CCI200_15M": _meta("V2 CCI ±200 15m", "V2_MR", "15m", 30, None, "RANGE", 89, 1.18),
    "V2_WPR92_1M": _meta("V2 WPR 92/8 1m", "V2_MR", "1m", 3, 5, "RANGE", 83, 1.05),
    "V2_WPR92_3M": _meta("V2 WPR 92/8 3m", "V2_MR", "3m", 6, 15, "RANGE", 85, 1.08),
    "V2_WPR92_5M": _meta("V2 WPR 92/8 5m", "V2_MR", "5m", 10, 15, "RANGE", 87, 1.12),
    "V2_WPR95_15M": _meta("V2 WPR 95/5 15m", "V2_MR", "15m", 30, None, "RANGE", 89, 1.18),
    "V2_SRSI_1M": _meta("V2 StochRSI 1m", "V2_MR", "1m", 3, 5, "RANGE", 84, 1.05),
    "V2_SRSI_3M": _meta("V2 StochRSI 3m", "V2_MR", "3m", 6, 15, "RANGE", 85, 1.08),
    "V2_SRSI_5M": _meta("V2 StochRSI 5m", "V2_MR", "5m", 10, 15, "RANGE", 87, 1.12),
    "V2_SRSI_15M": _meta("V2 StochRSI 15m", "V2_MR", "15m", 30, 60, "RANGE", 89, 1.18),
    "V2_BB25_R7_1M": _meta("V2 BB2.5+RSI7 1m", "V2_MR", "1m", 3, None, "RANGE", 85, 1.10),
    "V2_BB25_R7_3M": _meta("V2 BB2.5+RSI7 3m", "V2_MR", "3m", 6, None, "RANGE", 86, 1.12),
    "V2_BB25_R7_5M": _meta("V2 BB2.5+RSI7 5m", "V2_MR", "5m", 10, None, "RANGE", 88, 1.15),
    "V2_BB25_R7_15M": _meta("V2 BB2.5+RSI7 15m", "V2_MR", "15m", 30, None, "RANGE", 90, 1.20),
    "V2_MFI_BB_3M": _meta("V2 MFI+BB 3m", "V2_MR", "3m", 6, None, "RANGE", 84, 1.08),
    "V2_MFI_BB_5M": _meta("V2 MFI+BB 5m", "V2_MR", "5m", 10, None, "RANGE", 86, 1.12),
    "V2_MFI_BB_15M": _meta("V2 MFI+BB 15m", "V2_MR", "15m", 30, None, "RANGE", 88, 1.15),

    # --- V2_TR (20) ---
    "V2_RIBBON_3M": _meta("V2 EMA Ribbon 3m", "V2_TR", "3m", 9, 15, "TREND", 86, 1.10),
    "V2_RIBBON_5M": _meta("V2 EMA Ribbon 5m", "V2_TR", "5m", 15, 15, "TREND", 88, 1.15),
    "V2_RIBBON_15M": _meta("V2 EMA Ribbon 15m", "V2_TR", "15m", 30, 60, "TREND", 90, 1.20),
    "V2_SUPTR_3M": _meta("V2 SuperTrend Flip 3m", "V2_TR", "3m", 9, 15, "TREND", 85, 1.10),
    "V2_SUPTR_5M": _meta("V2 SuperTrend Flip 5m", "V2_TR", "5m", 15, 15, "TREND", 87, 1.15),
    "V2_SUPTR_15M": _meta("V2 SuperTrend Flip 15m", "V2_TR", "15m", 30, 60, "TREND", 89, 1.20),
    "V2_DONMID_3M": _meta("V2 Donchian Mid 3m", "V2_TR", "3m", 9, 15, "TREND", 84, 1.08),
    "V2_DONMID_5M": _meta("V2 Donchian Mid 5m", "V2_TR", "5m", 15, 15, "TREND", 86, 1.12),
    "V2_DONMID_15M": _meta("V2 Donchian Mid 15m", "V2_TR", "15m", 30, 60, "TREND", 88, 1.15),
    "V2_MACD_PB_5M": _meta("V2 MACD Zero PB 5m", "V2_TR", "5m", 15, 60, "TREND", 87, 1.15),
    "V2_MACD_PB_15M": _meta("V2 MACD Zero PB 15m", "V2_TR", "15m", 30, 60, "TREND", 89, 1.20),
    "V2_EMA21_R45_3M": _meta("V2 EMA21+RSI PB 3m", "V2_TR", "3m", 9, 15, "TREND", 85, 1.10),
    "V2_EMA21_R45_5M": _meta("V2 EMA21+RSI PB 5m", "V2_TR", "5m", 15, 15, "TREND", 87, 1.15),
    "V2_EMA21_R45_15M": _meta("V2 EMA21+RSI PB 15m", "V2_TR", "15m", 30, 60, "TREND", 89, 1.18),
    "V2_DI_CROSS_3M": _meta("V2 ADX DI Cross 3m", "V2_TR", "3m", 9, 15, "TREND", 84, 1.08),
    "V2_DI_CROSS_5M": _meta("V2 ADX DI Cross 5m", "V2_TR", "5m", 15, 15, "TREND", 86, 1.12),
    "V2_DI_CROSS_15M": _meta("V2 ADX DI Cross 15m", "V2_TR", "15m", 30, 60, "TREND", 88, 1.15),
    "V2_KC_MID_3M": _meta("V2 Keltner Mid PB 3m", "V2_TR", "3m", 9, 15, "TREND", 84, 1.08),
    "V2_KC_MID_5M": _meta("V2 Keltner Mid PB 5m", "V2_TR", "5m", 15, 15, "TREND", 86, 1.12),
    "V2_KC_MID_15M": _meta("V2 Keltner Mid PB 15m", "V2_TR", "15m", 30, 60, "TREND", 88, 1.15),

    # --- V2_PA (20) ---
    "V2_PIN_BB_1M": _meta("V2 Pinbar+BB 1m", "V2_PA", "1m", 3, None, "PA", 85, 1.10),
    "V2_PIN_BB_3M": _meta("V2 Pinbar+BB 3m", "V2_PA", "3m", 6, None, "PA", 86, 1.12),
    "V2_PIN_BB_5M": _meta("V2 Pinbar+BB 5m", "V2_PA", "5m", 10, None, "PA", 88, 1.15),
    "V2_PIN_BB_15M": _meta("V2 Pinbar+BB 15m", "V2_PA", "15m", 30, None, "PA", 90, 1.20),
    "V2_ENG3_1M": _meta("V2 Engulf 3-Bar 1m", "V2_PA", "1m", 3, None, "PA", 84, 1.08),
    "V2_ENG3_3M": _meta("V2 Engulf 3-Bar 3m", "V2_PA", "3m", 6, None, "PA", 85, 1.10),
    "V2_ENG3_5M": _meta("V2 Engulf 3-Bar 5m", "V2_PA", "5m", 10, None, "PA", 87, 1.15),
    "V2_ENG3_15M": _meta("V2 Engulf 3-Bar 15m", "V2_PA", "15m", 30, None, "PA", 89, 1.18),
    "V2_IB_BRK_3M": _meta("V2 InsideBar Brk 3m", "V2_PA", "3m", 9, 15, "TREND", 84, 1.08),
    "V2_IB_BRK_5M": _meta("V2 InsideBar Brk 5m", "V2_PA", "5m", 15, 15, "TREND", 86, 1.12),
    "V2_IB_BRK_15M": _meta("V2 InsideBar Brk 15m", "V2_PA", "15m", 30, 60, "TREND", 88, 1.15),
    "V2_EXH3_1M": _meta("V2 3-Bar Exhaust 1m", "V2_PA", "1m", 3, None, "RANGE", 84, 1.08),
    "V2_EXH3_3M": _meta("V2 3-Bar Exhaust 3m", "V2_PA", "3m", 6, None, "RANGE", 85, 1.10),
    "V2_EXH3_5M": _meta("V2 3-Bar Exhaust 5m", "V2_PA", "5m", 10, None, "RANGE", 87, 1.15),
    "V2_EXH3_15M": _meta("V2 3-Bar Exhaust 15m", "V2_PA", "15m", 30, None, "RANGE", 89, 1.18),
    "V2_PIERCE_5M": _meta("V2 Piercing/Cloud 5m", "V2_PA", "5m", 10, None, "PA", 86, 1.12),
    "V2_PIERCE_15M": _meta("V2 Piercing/Cloud 15m", "V2_PA", "15m", 30, None, "PA", 88, 1.15),
    "V2_TWEEZ_3M": _meta("V2 Tweezer Wicks 3m", "V2_PA", "3m", 6, None, "PA", 84, 1.08),
    "V2_TWEEZ_5M": _meta("V2 Tweezer Wicks 5m", "V2_PA", "5m", 10, None, "PA", 86, 1.12),
    "V2_TWEEZ_15M": _meta("V2 Tweezer Wicks 15m", "V2_PA", "15m", 30, None, "PA", 88, 1.15),

    # --- V2_VOL (20) ---
    "V2_SQZ_REL_3M": _meta("V2 BB-KC Squeeze 3m", "V2_VOL", "3m", 9, None, "BREAKOUT", 85, 1.10),
    "V2_SQZ_REL_5M": _meta("V2 BB-KC Squeeze 5m", "V2_VOL", "5m", 15, None, "BREAKOUT", 87, 1.15),
    "V2_SQZ_REL_15M": _meta("V2 BB-KC Squeeze 15m", "V2_VOL", "15m", 30, 60, "BREAKOUT", 89, 1.20),
    "V2_FAKE20_1M": _meta("V2 Donchian20 Fake 1m", "V2_VOL", "1m", 3, None, "RANGE", 84, 1.08),
    "V2_FAKE20_3M": _meta("V2 Donchian20 Fake 3m", "V2_VOL", "3m", 6, None, "RANGE", 86, 1.12),
    "V2_FAKE20_5M": _meta("V2 Donchian20 Fake 5m", "V2_VOL", "5m", 10, None, "RANGE", 88, 1.15),
    "V2_FAKE20_15M": _meta("V2 Donchian20 Fake 15m", "V2_VOL", "15m", 30, None, "RANGE", 90, 1.20),
    "V2_ATRCMP_3M": _meta("V2 ATR Compress Brk 3m", "V2_VOL", "3m", 9, None, "BREAKOUT", 84, 1.08),
    "V2_ATRCMP_5M": _meta("V2 ATR Compress Brk 5m", "V2_VOL", "5m", 15, None, "BREAKOUT", 86, 1.12),
    "V2_ATRCMP_15M": _meta("V2 ATR Compress Brk 15m", "V2_VOL", "15m", 30, 60, "BREAKOUT", 88, 1.15),
    "V2_NR5_3M": _meta("V2 NR5 Breakout 3m", "V2_VOL", "3m", 9, None, "BREAKOUT", 83, 1.05),
    "V2_NR5_5M": _meta("V2 NR5 Breakout 5m", "V2_VOL", "5m", 15, None, "BREAKOUT", 85, 1.10),
    "V2_NR5_15M": _meta("V2 NR5 Breakout 15m", "V2_VOL", "15m", 30, None, "BREAKOUT", 87, 1.15),
    "V2_ROC_EMA_1M": _meta("V2 ROC Burst 1m", "V2_VOL", "1m", 3, 5, "TREND", 83, 1.05),
    "V2_ROC_EMA_3M": _meta("V2 ROC Burst 3m", "V2_VOL", "3m", 9, 15, "TREND", 85, 1.08),
    "V2_ROC_EMA_5M": _meta("V2 ROC Burst 5m", "V2_VOL", "5m", 15, 15, "TREND", 87, 1.12),
    "V2_ROC_EMA_15M": _meta("V2 ROC Burst 15m", "V2_VOL", "15m", 30, 60, "TREND", 88, 1.15),
    "V2_CHOP_BRK_3M": _meta("V2 Low-CHOP Brk 3m", "V2_VOL", "3m", 9, None, "BREAKOUT", 84, 1.08),
    "V2_CHOP_BRK_5M": _meta("V2 Low-CHOP Brk 5m", "V2_VOL", "5m", 15, None, "BREAKOUT", 86, 1.12),
    "V2_CHOP_BRK_15M": _meta("V2 Low-CHOP Brk 15m", "V2_VOL", "15m", 30, None, "BREAKOUT", 88, 1.15),

    # --- V2_DIV (20) ---
    "V2_RDIV10_3M": _meta("V2 RSI Div-10 3m", "V2_DIV", "3m", 6, None, "PA", 86, 1.12),
    "V2_RDIV10_5M": _meta("V2 RSI Div-10 5m", "V2_DIV", "5m", 15, None, "PA", 88, 1.15),
    "V2_RDIV10_15M": _meta("V2 RSI Div-10 15m", "V2_DIV", "15m", 30, None, "PA", 90, 1.20),
    "V2_MACDDIV_3M": _meta("V2 MACD Div 3m", "V2_DIV", "3m", 9, None, "PA", 85, 1.10),
    "V2_MACDDIV_5M": _meta("V2 MACD Div 5m", "V2_DIV", "5m", 15, None, "PA", 87, 1.15),
    "V2_MACDDIV_15M": _meta("V2 MACD Div 15m", "V2_DIV", "15m", 30, None, "PA", 89, 1.18),
    "V2_STDIV_3M": _meta("V2 Stoch+BB Div 3m", "V2_DIV", "3m", 6, None, "PA", 85, 1.10),
    "V2_STDIV_5M": _meta("V2 Stoch+BB Div 5m", "V2_DIV", "5m", 15, None, "PA", 87, 1.15),
    "V2_STDIV_15M": _meta("V2 Stoch+BB Div 15m", "V2_DIV", "15m", 30, None, "PA", 89, 1.18),
    "V2_CCIDIV_3M": _meta("V2 CCI Div 3m", "V2_DIV", "3m", 6, None, "PA", 85, 1.10),
    "V2_CCIDIV_5M": _meta("V2 CCI Div 5m", "V2_DIV", "5m", 15, None, "PA", 87, 1.15),
    "V2_CCIDIV_15M": _meta("V2 CCI Div 15m", "V2_DIV", "15m", 30, None, "PA", 89, 1.18),
    "V2_TRIPLE_1M": _meta("V2 RSI+CCI+WPR 1m", "V2_DIV", "1m", 3, None, "RANGE", 86, 1.12),
    "V2_TRIPLE_3M": _meta("V2 RSI+CCI+WPR 3m", "V2_DIV", "3m", 6, None, "RANGE", 87, 1.15),
    "V2_TRIPLE_5M": _meta("V2 RSI+CCI+WPR 5m", "V2_DIV", "5m", 10, None, "RANGE", 89, 1.18),
    "V2_TRIPLE_15M": _meta("V2 RSI+CCI+WPR 15m", "V2_DIV", "15m", 30, None, "RANGE", 91, 1.22),
    "V2_ZR9_1M": _meta("V2 ZScore+RSI9 1m", "V2_DIV", "1m", 3, None, "RANGE", 85, 1.10),
    "V2_ZR9_3M": _meta("V2 ZScore+RSI9 3m", "V2_DIV", "3m", 6, None, "RANGE", 86, 1.12),
    "V2_ZR9_5M": _meta("V2 ZScore+RSI9 5m", "V2_DIV", "5m", 10, None, "RANGE", 88, 1.15),
    "V2_ZR9_15M": _meta("V2 ZScore+RSI9 15m", "V2_DIV", "15m", 30, None, "RANGE", 90, 1.20),
}


def _prev(arr, k=1):
    out = np.empty_like(arr, dtype=float)
    out[:k] = np.nan
    out[k:] = arr[:-k]
    return out


def _sig(call_mask, put_mask) -> np.ndarray:
    c = np.asarray(call_mask, dtype=bool)
    p = np.asarray(put_mask, dtype=bool)
    out = np.zeros(len(c), dtype=np.int8)
    out[c & ~p] = 1
    out[p & ~c] = -1
    return out


def _ema(arr, span):
    return pd.Series(arr).ewm(span=span, adjust=False).mean().to_numpy(dtype=float)


def _roll_max(arr, w):
    return pd.Series(arr).rolling(w, min_periods=w).max().to_numpy(dtype=float)


def _roll_min(arr, w):
    return pd.Series(arr).rolling(w, min_periods=w).min().to_numpy(dtype=float)


def eval_extended_v2_strategy(df: pd.DataFrame, strategy_key: str, ind: dict, htf_trend: np.ndarray) -> np.ndarray:
    o, h, l, c = ind["o"], ind["h"], ind["l"], ind["c"]
    n = len(c)
    if n < 60:
        return np.zeros(n, dtype=np.int8)

    atr = np.maximum(ind["atr14"], 1e-9)
    sma20, std20 = ind["sma20"], ind["std20"]
    bb_up20, bb_lo20 = sma20 + 2.0 * std20, sma20 - 2.0 * std20
    bb_up25, bb_lo25 = sma20 + 2.5 * std20, sma20 - 2.5 * std20
    rsi7, rsi14 = ind["rsi7"], ind["rsi14"]
    adx, chop, vr = ind["adx"], ind["chop"], ind["vol_ratio"]
    ema8, ema21, ema50 = ind["ema8"], ind["ema21"], ind["ema50"]
    cci = ind["cci20"]
    wpr = ind["wpr14"]
    sk, sd = ind["stoch_k"], ind["stoch_d"]
    rng = np.maximum(h - l, 1e-12)
    body = np.abs(c - o)
    lw = np.minimum(o, c) - l
    uw = h - np.maximum(o, c)

    # --- V2_MR ---
    if strategy_key.startswith("V2_CCI150_"):
        return _sig((cci < -150.0) & (c > o), (cci > 150.0) & (c < o))
    if strategy_key.startswith("V2_CCI200_"):
        return _sig((cci < -200.0) & (c > o), (cci > 200.0) & (c < o))
    if strategy_key.startswith("V2_WPR92_"):
        return _sig((wpr < -92.0) & (c > o), (wpr > -8.0) & (c < o))
    if strategy_key.startswith("V2_WPR95_"):
        return _sig((wpr < -95.0) & (c > o), (wpr > -5.0) & (c < o))
    if strategy_key.startswith("V2_SRSI_"):
        r_min = _roll_min(rsi14, 14)
        r_max = _roll_max(rsi14, 14)
        srsi = (rsi14 - r_min) / np.maximum(r_max - r_min, 1e-9)
        return _sig((_prev(srsi) < 0.15) & (srsi >= 0.20) & (c > o), (_prev(srsi) > 0.85) & (srsi <= 0.80) & (c < o))
    if strategy_key.startswith("V2_BB25_R7_"):
        return _sig((c < bb_lo25) & (rsi7 < 25.0) & (c > o), (c > bb_up25) & (rsi7 > 75.0) & (c < o))
    if strategy_key.startswith("V2_MFI_BB_"):
        v = ind.get("v", np.ones(n))
        tp = (h + l + c) / 3.0
        mf = tp * np.maximum(v, 1.0)
        pos = pd.Series(np.where(tp > _prev(tp), mf, 0.0)).rolling(14, min_periods=14).sum().to_numpy()
        neg = pd.Series(np.where(tp < _prev(tp), mf, 0.0)).rolling(14, min_periods=14).sum().to_numpy()
        mfi = 100.0 - (100.0 / (1.0 + pos / np.maximum(neg, 1e-9)))
        return _sig((mfi < 20.0) & (c <= bb_lo20) & (c > o), (mfi > 80.0) & (c >= bb_up20) & (c < o))

    # --- V2_TR ---
    if strategy_key.startswith("V2_RIBBON_"):
        bull_r = (ema8 > ema21) & (ema21 > ema50) & (l <= ema21 + 0.15 * atr) & (c > ema8) & (c > o)
        bear_r = (ema8 < ema21) & (ema21 < ema50) & (h >= ema21 - 0.15 * atr) & (c < ema8) & (c < o)
        return _sig(bull_r, bear_r)
    if strategy_key.startswith("V2_SUPTR_"):
        mid = (h + l) / 2.0
        up_band = mid + 2.2 * atr
        dn_band = mid - 2.2 * atr
        return _sig((adx >= 22.0) & (_prev(c) <= _prev(up_band)) & (c > up_band), (adx >= 22.0) & (_prev(c) >= _prev(dn_band)) & (c < dn_band))
    if strategy_key.startswith("V2_DONMID_"):
        d_hi, d_lo = _roll_max(h, 20), _roll_min(l, 20)
        d_mid = (d_hi + d_lo) / 2.0
        return _sig((ema21 > ema50) & (l <= d_mid + 0.15 * atr) & (c > d_mid) & (c > o), (ema21 < ema50) & (h >= d_mid - 0.15 * atr) & (c < d_mid) & (c < o))
    if strategy_key.startswith("V2_MACD_PB_"):
        macd_line = _ema(c, 12) - _ema(c, 26)
        sig_line = _ema(macd_line, 9)
        hist = macd_line - sig_line
        return _sig((htf_trend == 1) & (macd_line > 0) & (_prev(hist) < 0) & (hist >= 0), (htf_trend == -1) & (macd_line < 0) & (_prev(hist) > 0) & (hist <= 0))
    if strategy_key.startswith("V2_EMA21_R45_"):
        return _sig((c > ema50) & (l <= ema21 + 0.2 * atr) & (rsi14 >= 38.0) & (rsi14 <= 50.0) & (c > o),
                    (c < ema50) & (h >= ema21 - 0.2 * atr) & (rsi14 >= 50.0) & (rsi14 <= 62.0) & (c < o))
    if strategy_key.startswith("V2_DI_CROSS_"):
        up_m, dn_m = h - _prev(h), _prev(l) - l
        pdm = pd.Series(np.where((up_m > dn_m) & (up_m > 0), up_m, 0.0)).rolling(14).mean().to_numpy() / atr
        ndm = pd.Series(np.where((dn_m > up_m) & (dn_m > 0), dn_m, 0.0)).rolling(14).mean().to_numpy() / atr
        return _sig((adx >= 20.0) & (_prev(pdm) <= _prev(ndm)) & (pdm > ndm) & (c > o), (adx >= 20.0) & (_prev(pdm) >= _prev(ndm)) & (pdm < ndm) & (c < o))
    if strategy_key.startswith("V2_KC_MID_"):
        kc_mid = ema21
        return _sig((ema21 > ema50) & (l <= kc_mid) & (c > kc_mid) & (c > o), (ema21 < ema50) & (h >= kc_mid) & (c < kc_mid) & (c < o))

    # --- V2_PA ---
    if strategy_key.startswith("V2_PIN_BB_"):
        bull_pin = (lw >= 2.0 * np.maximum(body, 1e-9)) & (uw <= 0.35 * rng) & (l <= bb_lo20)
        bear_pin = (uw >= 2.0 * np.maximum(body, 1e-9)) & (lw <= 0.35 * rng) & (h >= bb_up20)
        return _sig(bull_pin, bear_pin)
    if strategy_key.startswith("V2_ENG3_"):
        prev3_dn = (_prev(c, 1) < _prev(o, 1)) & (_prev(c, 2) < _prev(o, 2)) & (_prev(c, 3) < _prev(o, 3))
        prev3_up = (_prev(c, 1) > _prev(o, 1)) & (_prev(c, 2) > _prev(o, 2)) & (_prev(c, 3) > _prev(o, 3))
        bull_eng = prev3_dn & (c > o) & (c >= _prev(o, 1)) & (o <= _prev(c, 1))
        bear_eng = prev3_up & (c < o) & (c <= _prev(o, 1)) & (o >= _prev(c, 1))
        return _sig(bull_eng, bear_eng)
    if strategy_key.startswith("V2_IB_BRK_"):
        ib = (_prev(h, 1) < _prev(h, 2)) & (_prev(l, 1) > _prev(l, 2))
        return _sig(ib & (c > _prev(h, 2)) & (c > ema50), ib & (c < _prev(l, 2)) & (c < ema50))
    if strategy_key.startswith("V2_EXH3_"):
        dn3 = (_prev(c, 1) < _prev(o, 1)) & (_prev(c, 2) < _prev(o, 2)) & (_prev(c, 3) < _prev(o, 3)) & (rsi7 < 30.0) & (c > o)
        up3 = (_prev(c, 1) > _prev(o, 1)) & (_prev(c, 2) > _prev(o, 2)) & (_prev(c, 3) > _prev(o, 3)) & (rsi7 > 70.0) & (c < o)
        return _sig(dn3, up3)
    if strategy_key.startswith("V2_PIERCE_"):
        d_hi, d_lo = _roll_max(h, 20), _roll_min(l, 20)
        mid_prev = (_prev(o) + _prev(c)) / 2.0
        pierce = (_prev(c) < _prev(o)) & (_prev(l) <= _prev(d_lo) * 1.0005) & (c > o) & (c > mid_prev)
        dark = (_prev(c) > _prev(o)) & (_prev(h) >= _prev(d_hi) * 0.9995) & (c < o) & (c < mid_prev)
        return _sig(pierce, dark)
    if strategy_key.startswith("V2_TWEEZ_"):
        eq_lo = np.abs(l - _prev(l)) <= 0.12 * atr
        eq_hi = np.abs(h - _prev(h)) <= 0.12 * atr
        return _sig(eq_lo & (_prev(c) < _prev(o)) & (c > o) & (rsi14 < 42.0), eq_hi & (_prev(c) > _prev(o)) & (c < o) & (rsi14 > 58.0))

    # --- V2_VOL ---
    if strategy_key.startswith("V2_SQZ_REL_"):
        sqz_prev = _prev(ind["sqz_on"].astype(float)) > 0.5
        rel = (~ind["sqz_on"]) & sqz_prev
        return _sig(rel & (c > sma20) & (c > o), rel & (c < sma20) & (c < o))
    if strategy_key.startswith("V2_FAKE20_"):
        d_hi_prev, d_lo_prev = _prev(_roll_max(h, 20)), _prev(_roll_min(l, 20))
        return _sig((l < d_lo_prev) & (c > d_lo_prev) & (c > o), (h > d_hi_prev) & (c < d_hi_prev) & (c < o))
    if strategy_key.startswith("V2_ATRCMP_"):
        quiet_prev = _prev(vr) < 0.65
        return _sig(quiet_prev & (vr >= 1.2) & (c > ema21) & (c > o), quiet_prev & (vr >= 1.2) & (c < ema21) & (c < o))
    if strategy_key.startswith("V2_NR5_"):
        nr5 = _prev(rng, 1) < np.minimum(np.minimum(_prev(rng, 2), _prev(rng, 3)), np.minimum(_prev(rng, 4), _prev(rng, 5)))
        return _sig(nr5 & (c > _prev(h, 1)) & (c > o), nr5 & (c < _prev(l, 1)) & (c < o))
    if strategy_key.startswith("V2_ROC_EMA_"):
        roc = (c - _prev(c, 5)) / np.maximum(_prev(c, 5), 1e-9) * 100.0
        return _sig((c > ema21) & (roc > 0.08) & (_prev(roc) <= 0.05), (c < ema21) & (roc < -0.08) & (_prev(roc) >= -0.05))
    if strategy_key.startswith("V2_CHOP_BRK_"):
        return _sig((_prev(chop) >= 48.0) & (chop < 42.0) & (c > ema21) & (c > o), (_prev(chop) >= 48.0) & (chop < 42.0) & (c < ema21) & (c < o))

    # --- V2_DIV ---
    if strategy_key.startswith("V2_RDIV10_"):
        bull_d = (l < _prev(l, 10)) & (rsi14 > _prev(rsi14, 10) + 4.0) & (rsi14 < 42.0) & (c > o)
        bear_d = (h > _prev(h, 10)) & (rsi14 < _prev(rsi14, 10) - 4.0) & (rsi14 > 58.0) & (c < o)
        return _sig(bull_d, bear_d)
    if strategy_key.startswith("V2_MACDDIV_"):
        hist = (_ema(c, 12) - _ema(c, 26)) - _ema(_ema(c, 12) - _ema(c, 26), 9)
        return _sig((l < _prev(l, 12)) & (hist > _prev(hist, 12)) & (hist < 0) & (c > o),
                    (h > _prev(h, 12)) & (hist < _prev(hist, 12)) & (hist > 0) & (c < o))
    if strategy_key.startswith("V2_STDIV_"):
        return _sig((l <= bb_lo20) & (l < _prev(l, 8)) & (sk > _prev(sk, 8)) & (sk < 35.0) & (c > o),
                    (h >= bb_up20) & (h > _prev(h, 8)) & (sk < _prev(sk, 8)) & (sk > 65.0) & (c < o))
    if strategy_key.startswith("V2_CCIDIV_"):
        return _sig((l < _prev(l, 10)) & (cci > _prev(cci, 10) + 25.0) & (cci < -80.0) & (c > o),
                    (h > _prev(h, 10)) & (cci < _prev(cci, 10) - 25.0) & (cci > 80.0) & (c < o))
    if strategy_key.startswith("V2_TRIPLE_"):
        return _sig((rsi14 < 32.0) & (cci < -130.0) & (wpr < -85.0) & (c > o),
                    (rsi14 > 68.0) & (cci > 130.0) & (wpr > -15.0) & (c < o))
    if strategy_key.startswith("V2_ZR9_"):
        z = (c - sma20) / np.maximum(std20, 1e-9)
        rsi9 = (rsi7 + rsi14) / 2.0
        return _sig((z < -2.0) & (rsi9 < 28.0) & (c > o), (z > 2.0) & (rsi9 > 72.0) & (c < o))

    return np.zeros(n, dtype=np.int8)
