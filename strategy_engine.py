# -*- coding: utf-8 -*-
import json
import logging
import os
import statistics
import threading
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

import reversion_engine as rev
from config import CONFLUENCE_FAMILY_CAP, CONFLUENCE_REGIME_WEIGHTING
from strategies_100 import EXTENDED_CATEGORIES, EXTENDED_META, eval_extended_strategy
from strategies_100_v2 import EXTENDED_CATEGORIES_V2, EXTENDED_META_V2, eval_extended_v2_strategy
from strategies_patterns_v3 import V3_CATEGORIES, V3_META, eval_v3_strategy
from strategies_quant_v4 import V4_CATEGORIES, V4_META, eval_v4_strategy
from strategies_external_v6 import V6_CATEGORIES, V6_META, eval_v6_external_strategy
from strategies_yt8_v7 import V7_CATEGORIES, V7_META, eval_v7_yt8_strategy
from strategies_v8_channels import V8_CATEGORIES, V8_META, eval_v8_channel_strategy
from strategies_quant_v10 import V10_CATEGORIES, V10_META, eval_v10_strategy
from strategies_cross_v10 import XPR_CATEGORIES, XPR_META, compute_cross_signals
from strategies_bstart_v18 import BSTART_CATEGORIES, BSTART_META, eval_bstart_strategy
from strategies_v27_research import V27_CATEGORIES, V27_META, eval_v27_strategy
from strategies_v28_time_levels import V28_CATEGORIES, V28_META, eval_v28_strategy
from strategies_v28_4_research import V28_4_CATEGORIES, V28_4_META, eval_v28_4_strategy
from channels_patterns import CP_CATEGORIES, CP_META, evaluate_cp_series
from trading_sessions import LONDON, NEW_YORK, is_killzone, session_allowed, session_name

logger = logging.getLogger(__name__)

BASE_STRATEGY_CATEGORIES = {
    "CORE": "🎯 Ядро: MR + Pullback",
    "CLASSIC": "🏛 Класика (старий бот)",
    "REV": "↩️ Базові REV (5m)",
    "MEAN": "🧲 Mean Reversion і Канали",
    "TREND": "📈 Trend & MTF Pullback",
    "VOL": "💥 Волатильність і Сесії",
    "DIV": "📉 Дивергенції та Осцилятори",
    "SMC": "🏦 ICT / Smart Money",
    "PA": "🕯 Price Action (Свічки)",
}
_ALL_STRATEGY_CATEGORIES = {**BASE_STRATEGY_CATEGORIES, **EXTENDED_CATEGORIES, **EXTENDED_CATEGORIES_V2, **V3_CATEGORIES, **V4_CATEGORIES, **V6_CATEGORIES, **V7_CATEGORIES, **V8_CATEGORIES, **V10_CATEGORIES, **XPR_CATEGORIES, **BSTART_CATEGORIES, **CP_CATEGORIES, **V27_CATEGORIES, **V28_CATEGORIES, **V28_4_CATEGORIES}
STRATEGY_CATEGORIES = dict(_ALL_STRATEGY_CATEGORIES)

GLOBAL_FILTERS = {
    "session_filter": "🌐 Фільтр торгових сесій",
    "regime_filter": "🧭 Фільтр режиму (CHOP/ADX/ATR)",
    "auto_disable_49": "🛡 Авто-вимкнення за WR%",
}

CONFLUENCE_MODES = {
    "CONC": "🎯 Єдиний консенсус (без конфліктів)",
    "MAJ": "⚖️ Мажоритарний фільтр",
    "IND": "🔀 Незалежний (кожна окремо)",
}

EXPIRY_MODES = {
    "DYN": "⏱ Динамічна (Золота середина)",
    "FIX": "📌 Фіксована (по стратегії)",
}

BASE_STRATEGIES_META = {
    # --- CORE (4) ---
    "CORE_MR_5M": {"title": "Core MeanRev 5m", "category": "CORE", "tf": "5m", "tf_min": 5, "exp": 10, "htf": 15, "regime": "RANGE", "priority": 96, "weight": 1.35},
    "CORE_MR_15M": {"title": "Core MeanRev 15m", "category": "CORE", "tf": "15m", "tf_min": 15, "exp": 15, "htf": 60, "regime": "RANGE", "priority": 97, "weight": 1.40},
    "CORE_PB_5M": {"title": "Core Pullback 5m", "category": "CORE", "tf": "5m", "tf_min": 5, "exp": 15, "htf": 15, "regime": "TREND", "priority": 96, "weight": 1.35},
    "CORE_PB_15M": {"title": "Core Pullback 15m", "category": "CORE", "tf": "15m", "tf_min": 15, "exp": 30, "htf": 60, "regime": "TREND", "priority": 97, "weight": 1.40},
    # --- CLASSIC (2) ---
    "CLASSIC_FLAT_1M": {"title": "Класика Флет 1m (BB+RSI)", "category": "CLASSIC", "tf": "1m", "tf_min": 1, "exp": 5, "htf": None, "regime": "RANGE", "priority": 95, "weight": 1.30},
    "CLASSIC_TREND_5M": {"title": "Класика Тренд 5m (EMA+Pivot+RSI)", "category": "CLASSIC", "tf": "5m", "tf_min": 5, "exp": 10, "htf": 60, "regime": "TREND", "priority": 95, "weight": 1.30},
    "KC_RSI_5M": {"title": "Keltner+RSI 5m", "category": "MEAN", "tf": "5m", "tf_min": 5, "exp": 5, "htf": None, "regime": "RANGE", "priority": 88, "weight": 1.15},
    "STOCH_X_5M": {"title": "Stoch Cross 5m", "category": "MEAN", "tf": "5m", "tf_min": 5, "exp": 3, "htf": None, "regime": "RANGE", "priority": 78, "weight": 0.90},
    "STOCH_EMA_SR_5M": {"title": "Stoch+EMA+SR 5m", "category": "TREND", "tf": "5m", "tf_min": 5, "exp": 5, "htf": 15, "regime": "TREND", "priority": 91, "weight": 1.25},
    "ALLIGATOR_5M": {"title": "Williams Alligator 5m", "category": "TREND", "tf": "5m", "tf_min": 5, "exp": 7, "htf": 15, "regime": "TREND", "priority": 90, "weight": 1.20},
    "ALLIGATOR_15M": {"title": "Williams Alligator 15m", "category": "TREND", "tf": "15m", "tf_min": 15, "exp": 45, "htf": 60, "regime": "TREND", "priority": 92, "weight": 1.25},
    "LW_SNIPER_5M": {"title": "Larry Williams Sniper 5m", "category": "VOL", "tf": "5m", "tf_min": 5, "exp": 7, "htf": None, "regime": "PA", "priority": 90, "weight": 1.20},
    "LW_SNIPER_15M": {"title": "Larry Williams Sniper 15m", "category": "VOL", "tf": "15m", "tf_min": 15, "exp": 45, "htf": 60, "regime": "PA", "priority": 92, "weight": 1.25},
    "MA_STOCH_5M": {"title": "MA+Stochastic 5m", "category": "TREND", "tf": "5m", "tf_min": 5, "exp": 5, "htf": 15, "regime": "TREND", "priority": 89, "weight": 1.15},
    # --- REV (3) ---
    "REV_RSI14": {"title": "REV RSI14", "category": "REV", "tf": "5m", "tf_min": 5, "exp": 60, "htf": None, "regime": "ANY", "priority": 100, "weight": 1.40},
    "REV_BB3": {"title": "REV BB3", "category": "REV", "tf": "5m", "tf_min": 5, "exp": 60, "htf": None, "regime": "ANY", "priority": 99, "weight": 1.35},
    "REV_RSI7": {"title": "REV RSI7", "category": "REV", "tf": "5m", "tf_min": 5, "exp": 45, "htf": None, "regime": "ANY", "priority": 98, "weight": 1.25},
    # --- MEAN (15) ---
    "CRSI_5M": {"title": "Connors RSI 5m", "category": "MEAN", "tf": "5m", "tf_min": 5, "exp": 15, "htf": None, "regime": "RANGE", "priority": 86, "weight": 1.10},
    "CRSI_1M": {"title": "Connors RSI 1m", "category": "MEAN", "tf": "1m", "tf_min": 1, "exp": 3, "htf": None, "regime": "RANGE", "priority": 72, "weight": 0.85},
    "VALUE_CH_5M": {"title": "Value Chart 5m", "category": "MEAN", "tf": "5m", "tf_min": 5, "exp": 15, "htf": None, "regime": "RANGE", "priority": 85, "weight": 1.10},
    "VALUE_CH_1M": {"title": "Value Chart 1m", "category": "MEAN", "tf": "1m", "tf_min": 1, "exp": 3, "htf": None, "regime": "RANGE", "priority": 71, "weight": 0.85},
    "OSC_CONS_5M": {"title": "RSI+BB+Stoch 5m", "category": "MEAN", "tf": "5m", "tf_min": 5, "exp": 15, "htf": None, "regime": "RANGE", "priority": 87, "weight": 1.15},
    "OSC_CONS_3M": {"title": "RSI+BB+Stoch 3m", "category": "MEAN", "tf": "3m", "tf_min": 3, "exp": 6, "htf": None, "regime": "RANGE", "priority": 78, "weight": 0.95},
    "BB_KC_REV_5M": {"title": "BB+KC Envelope 5m", "category": "MEAN", "tf": "5m", "tf_min": 5, "exp": 15, "htf": 60, "regime": "RANGE", "priority": 84, "weight": 1.15},
    "BB_KC_REV_15M": {"title": "BB+KC Envelope 15m", "category": "MEAN", "tf": "15m", "tf_min": 15, "exp": 30, "htf": 60, "regime": "RANGE", "priority": 89, "weight": 1.25},
    "PIVOT_REV_5M": {"title": "Daily Pivot S/R 5m", "category": "MEAN", "tf": "5m", "tf_min": 5, "exp": 15, "htf": None, "regime": "RANGE", "priority": 83, "weight": 1.05},
    "EXH_STRK_1M": {"title": "Streak Exhaustion 1m", "category": "MEAN", "tf": "1m", "tf_min": 1, "exp": 3, "htf": None, "regime": "RANGE", "priority": 70, "weight": 0.85},
    "EXH_STRK_3M": {"title": "Streak Exhaustion 3m", "category": "MEAN", "tf": "3m", "tf_min": 3, "exp": 6, "htf": None, "regime": "RANGE", "priority": 76, "weight": 0.95},
    "STARC_5M": {"title": "STARC Bands 5m", "category": "MEAN", "tf": "5m", "tf_min": 5, "exp": 15, "htf": None, "regime": "RANGE", "priority": 86, "weight": 1.15},
    "STARC_15M": {"title": "STARC Bands 15m", "category": "MEAN", "tf": "15m", "tf_min": 15, "exp": 30, "htf": None, "regime": "RANGE", "priority": 90, "weight": 1.25},
    "LINREG_5M": {"title": "LinReg Channel 5m", "category": "MEAN", "tf": "5m", "tf_min": 5, "exp": 15, "htf": None, "regime": "RANGE", "priority": 85, "weight": 1.10},
    "HUBBA_5M": {"title": "Hubba Reversal 5m", "category": "MEAN", "tf": "5m", "tf_min": 5, "exp": 15, "htf": None, "regime": "RANGE", "priority": 84, "weight": 1.10},
    # --- TREND (14) ---
    "MTF_PB_1M_15": {"title": "MTF Pullback 1m/15m", "category": "TREND", "tf": "1m", "tf_min": 1, "exp": 5, "htf": 15, "regime": "TREND", "priority": 75, "weight": 0.90},
    "MTF_PB_3M_15": {"title": "MTF Pullback 3m/15m", "category": "TREND", "tf": "3m", "tf_min": 3, "exp": 10, "htf": 15, "regime": "TREND", "priority": 81, "weight": 1.05},
    "MTF_PB_5M_60": {"title": "MTF Pullback 5m/60m", "category": "TREND", "tf": "5m", "tf_min": 5, "exp": 15, "htf": 60, "regime": "TREND", "priority": 90, "weight": 1.20},
    "EMA_RIB_3M": {"title": "EMA Ribbon 3m", "category": "TREND", "tf": "3m", "tf_min": 3, "exp": 9, "htf": None, "regime": "TREND", "priority": 77, "weight": 0.95},
    "EMA_RIB_5M": {"title": "EMA Ribbon 5m", "category": "TREND", "tf": "5m", "tf_min": 5, "exp": 15, "htf": None, "regime": "TREND", "priority": 84, "weight": 1.10},
    "MACD_ADX_5M": {"title": "MACD+ADX Trend 5m", "category": "TREND", "tf": "5m", "tf_min": 5, "exp": 15, "htf": None, "regime": "TREND", "priority": 85, "weight": 1.15},
    "MACD_ADX_15M": {"title": "MACD+ADX Trend 15m", "category": "TREND", "tf": "15m", "tf_min": 15, "exp": 30, "htf": None, "regime": "TREND", "priority": 91, "weight": 1.25},
    "ST_MOM_3M": {"title": "Dual Supertrend 3m", "category": "TREND", "tf": "3m", "tf_min": 3, "exp": 9, "htf": None, "regime": "TREND", "priority": 79, "weight": 1.00},
    "ST_MOM_5M": {"title": "Dual Supertrend 5m", "category": "TREND", "tf": "5m", "tf_min": 5, "exp": 15, "htf": None, "regime": "TREND", "priority": 86, "weight": 1.15},
    "PSAR_EMA_5M": {"title": "PSAR+EMA200 5m", "category": "TREND", "tf": "5m", "tf_min": 5, "exp": 15, "htf": None, "regime": "TREND", "priority": 86, "weight": 1.15},
    "PSAR_EMA_15M": {"title": "PSAR+EMA200 15m", "category": "TREND", "tf": "15m", "tf_min": 15, "exp": 30, "htf": None, "regime": "TREND", "priority": 90, "weight": 1.25},
    "ICHI_TK_5M": {"title": "Ichimoku Kumo+TK 5m", "category": "TREND", "tf": "5m", "tf_min": 5, "exp": 15, "htf": None, "regime": "TREND", "priority": 88, "weight": 1.15},
    "ICHI_TK_15M": {"title": "Ichimoku Kumo+TK 15m", "category": "TREND", "tf": "15m", "tf_min": 15, "exp": 30, "htf": None, "regime": "TREND", "priority": 92, "weight": 1.25},
    "HA_EMA_5M": {"title": "Heikin Ashi+EMA50 5m", "category": "TREND", "tf": "5m", "tf_min": 5, "exp": 15, "htf": None, "regime": "TREND", "priority": 83, "weight": 1.05},
    # --- VOL (6) ---
    "TTM_SQZ_5M": {"title": "TTM Squeeze 5m", "category": "VOL", "tf": "5m", "tf_min": 5, "exp": 15, "htf": None, "regime": "BREAKOUT", "priority": 92, "weight": 1.20},
    "TTM_SQZ_15M": {"title": "TTM Squeeze 15m", "category": "VOL", "tf": "15m", "tf_min": 15, "exp": 30, "htf": None, "regime": "BREAKOUT", "priority": 94, "weight": 1.30},
    "ORB_LON_5M": {"title": "ORB London 5m", "category": "VOL", "tf": "5m", "tf_min": 5, "exp": 15, "htf": None, "regime": "BREAKOUT", "priority": 93, "weight": 1.20},
    "ORB_NY_5M": {"title": "ORB New York 5m", "category": "VOL", "tf": "5m", "tf_min": 5, "exp": 15, "htf": None, "regime": "BREAKOUT", "priority": 93, "weight": 1.20},
    "DONCH_BRK_5M": {"title": "Donchian Breakout 5m", "category": "VOL", "tf": "5m", "tf_min": 5, "exp": 15, "htf": None, "regime": "BREAKOUT", "priority": 82, "weight": 1.05},
    "JUDAS_LON_5M": {"title": "London Judas Swing 5m", "category": "VOL", "tf": "5m", "tf_min": 5, "exp": 15, "htf": None, "regime": "PA", "priority": 91, "weight": 1.20},
    # --- DIV (10) ---
    "DIV_RSI_5M": {"title": "RSI Divergence 5m", "category": "DIV", "tf": "5m", "tf_min": 5, "exp": 15, "htf": None, "regime": "PA", "priority": 91, "weight": 1.20},
    "DIV_RSI_15M": {"title": "RSI Divergence 15m", "category": "DIV", "tf": "15m", "tf_min": 15, "exp": 30, "htf": None, "regime": "PA", "priority": 94, "weight": 1.30},
    "DIV_MACD_5M": {"title": "MACD Divergence 5m", "category": "DIV", "tf": "5m", "tf_min": 5, "exp": 15, "htf": None, "regime": "PA", "priority": 90, "weight": 1.15},
    "DIV_MACD_15M": {"title": "MACD Divergence 15m", "category": "DIV", "tf": "15m", "tf_min": 15, "exp": 30, "htf": None, "regime": "PA", "priority": 93, "weight": 1.25},
    "AO_TWIN_5M": {"title": "AO Twin Peaks 5m", "category": "DIV", "tf": "5m", "tf_min": 5, "exp": 15, "htf": None, "regime": "PA", "priority": 87, "weight": 1.10},
    "AO_ZERO_3M": {"title": "AO Zero Cross 3m", "category": "DIV", "tf": "3m", "tf_min": 3, "exp": 9, "htf": None, "regime": "TREND", "priority": 80, "weight": 0.95},
    "CCI_WPR_5M": {"title": "CCI + Williams %R 5m", "category": "DIV", "tf": "5m", "tf_min": 5, "exp": 15, "htf": None, "regime": "RANGE", "priority": 87, "weight": 1.10},
    "CCI_WPR_3M": {"title": "CCI + Williams %R 3m", "category": "DIV", "tf": "3m", "tf_min": 3, "exp": 6, "htf": None, "regime": "RANGE", "priority": 79, "weight": 0.95},
    "DEM_BB_5M": {"title": "DeMarker + BB 5m", "category": "DIV", "tf": "5m", "tf_min": 5, "exp": 15, "htf": None, "regime": "RANGE", "priority": 86, "weight": 1.10},
    "WT_CROSS_5M": {"title": "WaveTrend Cross 5m", "category": "DIV", "tf": "5m", "tf_min": 5, "exp": 15, "htf": None, "regime": "RANGE", "priority": 88, "weight": 1.15},
    # --- SMC (4) ---
    "LIQ_SWP_3M": {"title": "ICT Liquidity Sweep 3m", "category": "SMC", "tf": "3m", "tf_min": 3, "exp": 9, "htf": None, "regime": "SMC", "priority": 80, "weight": 1.00},
    "LIQ_SWP_5M": {"title": "ICT Liquidity Sweep 5m", "category": "SMC", "tf": "5m", "tf_min": 5, "exp": 15, "htf": None, "regime": "SMC", "priority": 88, "weight": 1.15},
    "FVG_IMP_3M": {"title": "ICT Fair Value Gap 3m", "category": "SMC", "tf": "3m", "tf_min": 3, "exp": 9, "htf": 15, "regime": "SMC", "priority": 80, "weight": 1.00},
    "FVG_IMP_5M": {"title": "ICT Fair Value Gap 5m", "category": "SMC", "tf": "5m", "tf_min": 5, "exp": 15, "htf": 60, "regime": "SMC", "priority": 89, "weight": 1.20},
    # --- PA (5) ---
    "PA_PIN_BB_5M": {"title": "PA Pin Bar + BB 5m", "category": "PA", "tf": "5m", "tf_min": 5, "exp": 15, "htf": None, "regime": "PA", "priority": 84, "weight": 1.10},
    "PA_ENG_SR_5M": {"title": "PA Engulfing S/R 5m", "category": "PA", "tf": "5m", "tf_min": 5, "exp": 15, "htf": None, "regime": "PA", "priority": 85, "weight": 1.10},
    "PA_FAKEY_5M": {"title": "PA Fakey Trap 5m", "category": "PA", "tf": "5m", "tf_min": 5, "exp": 15, "htf": None, "regime": "PA", "priority": 88, "weight": 1.15},
    "PA_MHI_1M": {"title": "MHI 1m Minority", "category": "PA", "tf": "1m", "tf_min": 1, "exp": 1, "htf": None, "regime": "RANGE", "priority": 68, "weight": 0.80},
    "PA_3LS_5M": {"title": "Three Line Strike 5m", "category": "PA", "tf": "5m", "tf_min": 5, "exp": 15, "htf": None, "regime": "PA", "priority": 85, "weight": 1.10},
}

WINNING_39_STRATEGIES = {'PAT_SR_RET_3M', 'V2_SRSI_1M', 'SM_OB_RET_5M', 'INN_HURST_5M', 'CLASSIC_FLAT_1M', 'PAT_MW_SWP_5M', 'PAT_FLAG_PB_5M', 'MR_VWAP_Z_5M', 'PAT_PAR_CH_5M', 'INN_HURST_3M', 'PAT_SR_RET_5M', 'PAT_TRI_BRK_3M', 'INN_VWAP_DEV_1M', 'DV_OBV_5M', 'V2_RDIV10_3M', 'V2_PIN_BB_1M', 'INN_VWAP_DEV_3M', 'V2_CCI150_5M', 'REV_BB3', 'PA_OOPS_5M', 'INN_KALMAN_3M', 'INN_EHLERS_5M', 'PAT_PAR_CH_3M', 'PAT_MW_SWP_3M', 'INN_KALMAN_5M', 'INN_EHLERS_3M', 'V2_IB_BRK_3M', 'V2_CCI150_1M', 'V2_CCI150_3M', 'REV_RSI14', 'PAT_FLAG_PB_3M', 'V2_ENG3_3M', 'REV_RSI7', 'INN_SR_CONF_1M', 'FVG_IMP_5M', 'INN_SR_CONF_5M', 'PAT_TRI_BRK_5M', 'V2_RIBBON_3M', 'V2_NR5_3M'}
PRUNED_V4_WEAK = ['INN_EHLERS_3M', 'INN_HURST_3M', 'INN_VWAP_DEV_1M', 'INN_VWAP_DEV_3M', 'PAT_FLAG_PB_5M', 'PAT_MW_SWP_3M', 'PAT_TRI_BRK_5M', 'QNT_ENTROPY_REV_5M', 'QNT_VPIN_SR_1M', 'QNT_VPIN_SR_5M', 'V2_CCI150_3M', 'V2_PIN_BB_1M', 'V2_RIBBON_3M']
PRUNED_V10_WEAK = {"QNT_GK_EXP_5M", "SOROKIN_COMP_BRK_5M", "SOROKIN_SR_FLIP_5M"}
ACTIVE_STRATEGIES = set(BASE_STRATEGIES_META.keys()) | set(EXTENDED_META.keys()) | set(EXTENDED_META_V2.keys()) | set(V3_META.keys()) | set(V4_META.keys()) | set(V6_META.keys()) | set(V7_META.keys()) | set(V8_META.keys()) | set(V10_META.keys()) | set(XPR_META.keys()) | set(BSTART_META.keys()) | set(CP_META.keys()) | set(V27_META.keys()) | set(V28_META.keys()) | set(V28_4_META.keys())
FULL_STRATEGIES_META = {
    k: v for k, v in {**BASE_STRATEGIES_META, **EXTENDED_META, **EXTENDED_META_V2, **V3_META, **V4_META, **V6_META, **V7_META, **V8_META, **V10_META, **XPR_META, **BSTART_META, **CP_META, **V27_META, **V28_META, **V28_4_META}.items()
    if k in ACTIVE_STRATEGIES
}
COMPACT_CATEGORIES = {
    "MR_OSC": "🧲 Розворот і Осцилятори",
    "PA_SR": "🕯 Price Action і Рівні S/R",
    "SMC_FVG": "🏦 Smart Money і Ліквідність",
    "TREND_CH": "📈 Тренд, Канали та Стиснення",
    "QUANT_STAT": "🧬 Квантові і Математичні",
    "CROSS_PAIR": "🌐 Крос-парні (21 пара)",
    "BSTART_V18": "🧪 Тестові (BS + V10/V4)",
    "ARCH_BASE": "🏛 Базові архівні",
}
_COMPACT_MAP = {
    "CLASSIC_FLAT_1M": "MR_OSC", "REV_RSI14": "MR_OSC", "REV_BB3": "MR_OSC", "REV_RSI7": "MR_OSC",
    "MR_VWAP_Z_5M": "MR_OSC", "V2_CCI150_1M": "MR_OSC", "V2_CCI150_5M": "MR_OSC",
    "V2_RDIV10_3M": "MR_OSC", "V2_SRSI_1M": "MR_OSC", "DV_OBV_5M": "MR_OSC", "CH4_BB_STOCH_1M": "MR_OSC",
    "PA_OOPS_5M": "PA_SR", "V2_ENG3_3M": "PA_SR", "V2_IB_BRK_3M": "PA_SR", "V2_NR5_3M": "PA_SR",
    "PAT_PAR_CH_5M": "PA_SR", "PAT_PAR_CH_3M": "PA_SR", "PAT_MW_SWP_5M": "PA_SR",
    "PAT_SR_RET_5M": "PA_SR", "PAT_SR_RET_3M": "PA_SR", "PAT_TRI_BRK_3M": "PA_SR", "PAT_FLAG_PB_3M": "PA_SR",
    "FVG_IMP_5M": "SMC_FVG", "SM_OB_RET_5M": "SMC_FVG", "EXT_TN_SMC_5M": "SMC_FVG",
    "EXT_TN_SMC_3M": "SMC_FVG", "YT8_SWEEP_RSI_5M": "SMC_FVG", "YT8_SWEEP_RSI_1M": "SMC_FVG",
    "EXT_ST_SAR_5M": "TREND_CH", "EXT_ST_SAR_3M": "TREND_CH", "YT8_LVL_BB_5M": "TREND_CH",
    "YT8_LVL_BB_1M": "TREND_CH", "YT8_SQUEEZE_BRK_5M": "TREND_CH", "YT8_SQUEEZE_BRK_3M": "TREND_CH",
    "CH4_EMA_CTX_1M": "TREND_CH",
    "INN_KALMAN_5M": "QUANT_STAT", "INN_KALMAN_3M": "QUANT_STAT", "INN_EHLERS_5M": "QUANT_STAT",
    "INN_HURST_5M": "QUANT_STAT", "INN_SR_CONF_5M": "QUANT_STAT", "INN_SR_CONF_1M": "QUANT_STAT",
    "QNT_OU_ZSCORE_5M": "QUANT_STAT", "QNT_OU_ZSCORE_3M": "QUANT_STAT", "QNT_ENTROPY_REV_3M": "QUANT_STAT",
    "QNT_CUSUM_BRK_5M": "QUANT_STAT", "QNT_CUSUM_BRK_3M": "QUANT_STAT",
    "QNT_KAMA_ER_5M": "QUANT_STAT", "QNT_KAMA_ER_3M": "QUANT_STAT",
    "XPR_CCY_STR_5M": "CROSS_PAIR", "XPR_SPREAD_Z_5M": "CROSS_PAIR",
    "QNT_GK_EXP_5M": "BSTART_V18", "SOROKIN_COMP_BRK_5M": "BSTART_V18", "SOROKIN_SR_FLIP_5M": "BSTART_V18",
    "BSTART_7STEPS_1M": "BSTART_V18", "BSTART_4CANDLES_1M": "BSTART_V18", "BSTART_OSENILO_1M": "BSTART_V18",
    "BSTART_OSENILO_5M": "BSTART_V18", "BSTART_CONCEPT_1M": "BSTART_V18",
    "SOROKIN_FVG_FILL_3M": "BSTART_V18", "SOROKIN_FVG_REB_5M": "BSTART_V18",
    "INN_EHLERS_3M": "QUANT_STAT", "INN_HURST_3M": "QUANT_STAT", "INN_VWAP_DEV_1M": "QUANT_STAT",
    "INN_VWAP_DEV_3M": "QUANT_STAT", "PAT_FLAG_PB_5M": "PA_SR", "PAT_MW_SWP_3M": "PA_SR",
    "PAT_TRI_BRK_5M": "PA_SR", "QNT_ENTROPY_REV_5M": "QUANT_STAT", "QNT_VPIN_SR_1M": "QUANT_STAT",
    "QNT_VPIN_SR_5M": "QUANT_STAT", "V2_CCI150_3M": "MR_OSC", "V2_PIN_BB_1M": "PA_SR", "V2_RIBBON_3M": "TREND_CH",
}
for _sk, _sm in FULL_STRATEGIES_META.items():
    _sm.setdefault("family", _sm.get("category", "OTHER"))
    _ug = _COMPACT_MAP.get(_sk, "ARCH_BASE")
    _sm["ui_group"] = _ug
    _sm["category"] = _ug
STRATEGY_CATEGORIES = dict(COMPACT_CATEGORIES)
DELETED_FILE = Path(__file__).with_name("deleted_strategies.json")
_REG_LOCK = threading.RLock()


def load_deleted_strategies(path: str | Path | None = None) -> set[str]:
    p = Path(path) if path else DELETED_FILE
    if not p.exists():
        return set()
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return {str(x) for x in raw if str(x) in FULL_STRATEGIES_META}
    except Exception:
        pass
    return set()


def _save_deleted_strategies(deleted_set: set[str], path: str | Path | None = None):
    p = Path(path) if path else DELETED_FILE
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(sorted(deleted_set), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, p)


STRATEGIES_META = {}
ALL_STRATEGY_KEYS = []


def sync_registry_from_deleted(deleted_set: set[str] | None = None):
    with _REG_LOCK:
        dset = deleted_set if deleted_set is not None else load_deleted_strategies()
        STRATEGIES_META.clear()
        for k, v in FULL_STRATEGIES_META.items():
            if k not in dset:
                STRATEGIES_META[k] = v
        ALL_STRATEGY_KEYS[:] = list(STRATEGIES_META.keys())
        return set(dset)


sync_registry_from_deleted()


def delete_strategies_permanently(keys: list[str] | set[str], config_path: str | Path | None = None, deleted_path: str | Path | None = None) -> list[str]:
    targets = [str(k) for k in keys if str(k) in FULL_STRATEGIES_META]
    if not targets:
        return []
    with _REG_LOCK:
        dset = load_deleted_strategies(deleted_path)
        dset.update(targets)
        _save_deleted_strategies(dset, deleted_path)
        sync_registry_from_deleted(dset)

        cfg_p = Path(config_path) if config_path else Path(__file__).with_name("strategies_config.json")
        if cfg_p.exists():
            try:
                cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
                if isinstance(cfg, dict):
                    for k in targets:
                        cfg.pop(k, None)
                    tmp = cfg_p.with_suffix(".tmp")
                    tmp.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                    os.replace(tmp, cfg_p)
            except Exception:
                logger.exception("Помилка очищення strategies_config.json при видаленні")
    return targets


def restore_all_deleted_strategies(config_path: str | Path | None = None, deleted_path: str | Path | None = None) -> int:
    with _REG_LOCK:
        prev = load_deleted_strategies(deleted_path)
        _save_deleted_strategies(set(), deleted_path)
        sync_registry_from_deleted(set())
        cfg_p = Path(config_path) if config_path else Path(__file__).with_name("strategies_config.json")
        if cfg_p.exists() and prev:
            try:
                cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
                if isinstance(cfg, dict):
                    for k in prev:
                        cfg[k] = True
                    tmp = cfg_p.with_suffix(".tmp")
                    tmp.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                    os.replace(tmp, cfg_p)
            except Exception:
                pass
        return len(prev)


def is_known_strategy(cand: dict) -> bool:
    return cand.get("strategy") in STRATEGIES_META


def get_strategy_expiration(cand: dict) -> int:
    if cand.get("suggested_exp"):
        return int(cand["suggested_exp"])
    meta = STRATEGIES_META.get(cand.get("strategy", ""))
    return int(meta["exp"]) if meta else 15


def get_candidate_weight(cand: dict, strategy_weights: dict | None = None) -> float:
    strat = cand.get("strategy", "")
    if strategy_weights and strat in strategy_weights:
        base_w = float(strategy_weights[strat])
    elif "weight" in cand and cand["weight"] is not None:
        base_w = float(cand["weight"])
    else:
        base_w = float(STRATEGIES_META.get(strat, {}).get("weight", 1.0))
    if cand.get("confirmations", 0) > 0:
        base_w += 0.20
    return base_w


_TREND_IND_PREFIXES = ("PSAR_EMA", "ICHI_TK", "MACD_ADX", "ALLIGATOR", "AO_ZERO", "EMA_RIB")
_TREND_PB_PREFIXES = (
    "MTF_PB", "MA_STOCH", "CP_BULL_FLAG", "ST_MOM",
    "FIB_GOLDEN_PB", "STOCH_EMA_SR", "CP_PENNANT", "CP_CH_TREND",
)


def calculate_dynamic_expiration(candidates: list[dict], expiry_mode: str = "DYN", strategy_weights: dict | None = None) -> int:
    """V27.2 Regime x Volatility dynamic expiration matrix."""
    if not candidates:
        return 15
    if str(expiry_mode).upper() == "FIX":
        return get_strategy_expiration(candidates[0])
    if len(candidates) == 1 and int(candidates[0].get("suggested_exp", 15)) == 1 and int(candidates[0].get("tf_minutes", 5)) == 1:
        return 1

    vals, weights = [], []
    for c in candidates:
        strat = str(c.get("strategy") or "")
        meta = STRATEGIES_META.get(strat, {})
        tf_min = int(c.get("tf_minutes") or meta.get("tf_min", 5))
        regime = str(c.get("regime") or meta.get("regime", "ANY")).upper()
        vr = float(c.get("vol_ratio") or 1.0)

        if regime in ("BREAKOUT", "BOTH"):
            base_mult, high_vr_mult, low_vr_mult = 4.75, 0.80, 1.30
        elif regime == "TREND" or strat.startswith(_TREND_IND_PREFIXES) or strat.startswith(_TREND_PB_PREFIXES):
            if strat.startswith(_TREND_PB_PREFIXES) and not strat.startswith(_TREND_IND_PREFIXES):
                base_mult, high_vr_mult, low_vr_mult = 3.75, 0.80, 1.25
            else:
                base_mult, high_vr_mult, low_vr_mult = 2.25, 0.75, 1.15
        else:
            # RANGE / ANY
            base_mult, high_vr_mult, low_vr_mult = 2.50, 0.75, 1.25

        golden = tf_min * base_mult
        if vr > 1.3:
            golden *= high_vr_mult
        elif vr < 0.75:
            golden *= low_vr_mult

        w = get_candidate_weight(c, strategy_weights)
        vals.append(golden * w)
        weights.append(w)

    res = int(round(sum(vals) / max(sum(weights), 1e-9)))
    return max(3, min(res, 60))


def _median(vals: list[float]) -> float | None:
    return float(statistics.median(vals)) if vals else None


def regime_multiplier(cand: dict, adx_val: float | None, chop_val: float | None) -> tuple[float, str]:
    """Множник ваги стратегії залежно від режиму ринку: тренд / рейндж / змішаний."""
    if adx_val is None or chop_val is None:
        return 1.0, "NEUTRAL"
    meta = STRATEGIES_META.get(cand.get("strategy", ""), {})
    cat = cand.get("family") or meta.get("family") or cand.get("category") or meta.get("category", "OTHER")
    reg = cand.get("regime") or meta.get("regime", "ANY")

    if adx_val >= 26 and chop_val < 44:
        if cat in ("TREND", "VOL") or reg in ("TREND", "BREAKOUT"):
            return 1.15, "TREND"
        if cat in ("REV", "MEAN") or reg == "RANGE":
            return 0.45, "TREND"
        return 1.0, "TREND"
    if chop_val >= 52 and adx_val <= 23:
        if cat in ("REV", "MEAN", "PA") or reg == "RANGE":
            return 1.15, "RANGE"
        if cat == "TREND" or reg == "TREND":
            return 0.5, "RANGE"
        return 1.0, "RANGE"
    return 1.0, "MIXED"


def _effective_weight(cand: dict, med_adx, med_chop, strategy_weights, regime_weighting: bool) -> float:
    base = get_candidate_weight(cand, strategy_weights)
    if not regime_weighting:
        return base
    adx_v = cand.get("adx") if cand.get("adx") is not None else med_adx
    chop_v = cand.get("chop") if cand.get("chop") is not None else med_chop
    return base * regime_multiplier(cand, adx_v, chop_v)[0]


def side_confluence_score(side_cands: list[dict], med_adx, med_chop, family_cap: float, strategy_weights=None, regime_weighting: bool = True) -> tuple[float, dict, str]:
    """
    Сума ваг одного напрямку: вага кожної стратегії × режимний множник; внесок кожної
    «родини» (категорії) обмежений family_cap, щоб 10 схожих осциляторів не рахувались як 10 незалежних доказів;
    за кожну додаткову категорію — бонус різноманітності +0.15.
    """
    if not side_cands:
        return 0.0, {}, "NEUTRAL"
    by_cat: dict[str, float] = {}
    reg_ctx = "NEUTRAL"
    for c in side_cands:
        base_w = get_candidate_weight(c, strategy_weights)
        mult, ctx = 1.0, "NEUTRAL"
        if regime_weighting:
            adx_v = c.get("adx") if c.get("adx") is not None else med_adx
            chop_v = c.get("chop") if c.get("chop") is not None else med_chop
            mult, ctx = regime_multiplier(c, adx_v, chop_v)
        reg_ctx = ctx
        cat = c.get("family") or STRATEGIES_META.get(c.get("strategy", ""), {}).get("family") or c.get("category") or STRATEGIES_META.get(c.get("strategy", ""), {}).get("category", "OTHER")
        by_cat[cat] = by_cat.get(cat, 0.0) + max(0.05, base_w * mult)
    if family_cap and family_cap > 0:
        capped = sum(min(v, family_cap) for v in by_cat.values())
    else:
        capped = sum(by_cat.values())
    diversity_bonus = 0.15 * max(0, len(by_cat) - 1)
    return capped + diversity_bonus, by_cat, reg_ctx


def resolve_confluence(
    candidates: list[dict],
    conflict_mode: str = "CONC",
    threshold: float = 1.0,
    expiry_mode: str = "DYN",
    strategy_weights: dict | None = None,
    family_cap: float | None = None,
    regime_weighting: bool | None = None,
    sr_bonus: float = 0.0,
) -> tuple[list[dict], str]:
    if not candidates:
        return [], "Немає вхідних умов від стратегій"
    mode = str(conflict_mode or "CONC").upper()
    exp_mode = str(expiry_mode or "DYN").upper()
    th = 1.0 if threshold is None else float(threshold)
    cap = CONFLUENCE_FAMILY_CAP if family_cap is None else float(family_cap)
    cap = max(0.8, cap) if cap > 0 else 0.0
    reg_w = CONFLUENCE_REGIME_WEIGHTING if regime_weighting is None else bool(regime_weighting)

    if mode == "IND":
        out = []
        for c in candidates:
            c2 = dict(c)
            if exp_mode == "DYN":
                c2["suggested_exp"] = calculate_dynamic_expiration([c2], "DYN", strategy_weights)
                c2["exp_mode"] = "DYN"
            else:
                c2["exp_mode"] = "FIX"
            out.append(c2)
        return out, "OK"

    med_adx = _median([float(c["adx"]) for c in candidates if c.get("adx") is not None])
    med_chop = _median([float(c["chop"]) for c in candidates if c.get("chop") is not None])

    calls = [c for c in candidates if c.get("signal") == "CALL"]
    puts = [c for c in candidates if c.get("signal") == "PUT"]
    call_score, call_cats, call_ctx = side_confluence_score(calls, med_adx, med_chop, cap, strategy_weights, reg_w)
    put_score, put_cats, put_ctx = side_confluence_score(puts, med_adx, med_chop, cap, strategy_weights, reg_w)
    net = call_score - put_score

    if calls and puts and (abs(net) < 1e-9 or (len(calls) == len(puts) and abs(net) < 0.35)):
        return [], f"Конфлікт/нічия: {len(calls)} CALL ({call_score:.1f}) vs {len(puts)} PUT ({put_score:.1f})"
    eff_net = abs(net) + max(0.0, float(sr_bonus or 0.0))
    standalone_sr_ok = (
        max(0.0, float(sr_bonus or 0.0)) > 0.0
        and not (calls and puts)
        and any(str(c.get("strategy", "")).startswith(("CLASSIC_", "CORE_")) for c in (calls or puts))
    )
    if eff_net < th and not standalone_sr_ok:
        return [], f"Слабка конфлюентність: |{net:+.2f}| < порогу {th:.2f} ({len(calls)} CALL / {len(puts)} PUT)"

    win_dir = "CALL" if net > 0 else "PUT"
    win_cats = sorted((call_cats if net > 0 else put_cats).keys())
    reg_ctx = call_ctx if net > 0 else put_ctx
    winners = sorted(
        calls if net > 0 else puts,
        key=lambda c: (
            _effective_weight(c, med_adx, med_chop, strategy_weights, reg_w),
            c.get("priority", STRATEGIES_META.get(c.get("strategy", ""), {}).get("priority", 50)),
        ),
        reverse=True,
    )
    losers = puts if net > 0 else calls

    if mode == "MAJ":
        out = []
        for c in winners:
            c2 = dict(c)
            if exp_mode == "DYN":
                c2["suggested_exp"] = calculate_dynamic_expiration([c2], "DYN", strategy_weights)
                c2["exp_mode"] = "DYN"
            else:
                c2["exp_mode"] = "FIX"
            c2["call_votes"] = len(calls)
            c2["put_votes"] = len(puts)
            c2["confluence_score"] = round(abs(net), 2)
            c2["agreeing_categories"] = win_cats
            c2["regime_context"] = reg_ctx
            out.append(c2)
        return out, "OK"

    primary = dict(winners[0])
    primary["signal"] = win_dir
    primary["confluence_score"] = round(eff_net, 2)
    primary["sr_bonus"] = round(max(0.0, float(sr_bonus or 0.0)), 2)
    primary["net_score"] = round(net, 2)
    primary["call_votes"] = len(calls)
    primary["put_votes"] = len(puts)
    primary["call_score"] = round(call_score, 2)
    primary["put_score"] = round(put_score, 2)
    primary["agreeing_strategies"] = [c["strategy"] for c in winners]
    primary["opposing_strategies"] = [c["strategy"] for c in losers]
    primary["agreeing_categories"] = win_cats
    primary["regime_context"] = reg_ctx
    primary["confirmations"] = len(winners)
    if exp_mode == "DYN":
        primary["suggested_exp"] = calculate_dynamic_expiration(winners, "DYN", strategy_weights)
        primary["exp_mode"] = "DYN"
    else:
        primary["suggested_exp"] = get_strategy_expiration(primary)
        primary["exp_mode"] = "FIX"
    return [primary], "OK"


def load_all_strategy_config(path) -> dict:
    sync_registry_from_deleted()
    defaults = {k: True for k in ALL_STRATEGY_KEYS}
    defaults["session_filter"] = True
    defaults["regime_filter"] = True
    defaults["news_filter"] = True
    defaults["auto_disable_49"] = True
    p = Path(path)
    if not p.exists():
        return defaults
    try:
        saved = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(saved, dict):
            return defaults
        return {
            key: saved.get(key, val) if isinstance(saved.get(key, val), bool) else val
            for key, val in defaults.items()
        }
    except (OSError, ValueError, TypeError, AttributeError):
        logger.exception("Помилка читання конфігурації стратегій")
        return defaults


def wilder_rsi(series: pd.Series, length: int) -> pd.Series:
    delta = series.diff()
    up = delta.clip(lower=0.0).ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()
    down = (-delta).clip(lower=0.0).ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()
    denom = up + down
    rsi = pd.Series(np.where(denom > 1e-12, 100.0 * up / denom, 50.0), index=series.index)
    rsi.iloc[:length] = np.nan
    return rsi


def compute_true_range(df: pd.DataFrame) -> pd.Series:
    prev_c = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - prev_c).abs(), (df["low"] - prev_c).abs()], axis=1).max(axis=1)
    if len(tr):
        tr.iloc[0] = df["high"].iloc[0] - df["low"].iloc[0]
    return tr


def compute_choppiness(df: pd.DataFrame, tr: pd.Series, length: int = 14) -> pd.Series:
    sum_tr = tr.rolling(length, min_periods=length).sum()
    hh = df["high"].rolling(length, min_periods=length).max()
    ll = df["low"].rolling(length, min_periods=length).min()
    span = (hh - ll).replace(0.0, np.nan)
    chop = 100.0 * np.log10((sum_tr / span).clip(lower=1e-9)) / np.log10(float(length))
    return chop.fillna(50.0).clip(0.0, 100.0)


def compute_adx_di(df: pd.DataFrame, tr: pd.Series, length: int = 14) -> tuple[pd.Series, pd.Series, pd.Series]:
    up_move, dn_move = df["high"].diff(), -df["low"].diff()
    plus_dm = pd.Series(np.where((up_move > dn_move) & (up_move > 0), up_move, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((dn_move > up_move) & (dn_move > 0), dn_move, 0.0), index=df.index)
    atr = tr.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean()
    plus_di = 100.0 * plus_dm.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean() / (atr + 1e-12)
    minus_di = 100.0 * minus_dm.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean() / (atr + 1e-12)
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-12)
    return dx.ewm(alpha=1.0 / length, min_periods=length, adjust=False).mean(), plus_di, minus_di


def compute_connors_rsi(close: pd.Series, rsi_len: int = 3, streak_len: int = 2, rank_len: int = 100) -> pd.Series:
    rsi_price = wilder_rsi(close, rsi_len)
    diff = close.diff().to_numpy()
    streak = np.zeros(len(close), dtype=float)
    for i in range(1, len(close)):
        if diff[i] > 0:
            streak[i] = streak[i - 1] + 1.0 if streak[i - 1] > 0 else 1.0
        elif diff[i] < 0:
            streak[i] = streak[i - 1] - 1.0 if streak[i - 1] < 0 else -1.0
    rsi_streak = wilder_rsi(pd.Series(streak, index=close.index), streak_len)
    roc = close.pct_change(1).to_numpy() * 100.0
    pct_rank = np.full(len(close), np.nan, dtype=float)
    if len(roc) > rank_len:
        win = sliding_window_view(roc, rank_len + 1)
        prev, curr = win[:, :-1], win[:, -1:]
        cnt_valid = np.sum(~np.isnan(prev), axis=1)
        cnt_less = np.nansum(prev < curr, axis=1)
        valid_mask = (~np.isnan(curr[:, 0])) & (cnt_valid >= rank_len // 2)
        ranks = np.where(cnt_valid > 0, (cnt_less / np.maximum(cnt_valid, 1)) * 100.0, np.nan)
        pct_rank[rank_len:] = np.where(valid_mask, ranks, np.nan)
    return (rsi_price + rsi_streak + pd.Series(pct_rank, index=close.index)) / 3.0


def compute_value_chart(df: pd.DataFrame, length: int = 5) -> tuple[pd.Series, pd.Series, pd.Series]:
    hl2 = (df["high"] + df["low"]) / 2.0
    var_p = hl2.rolling(length, min_periods=length).mean()
    l_range = ((df["high"] - df["low"]).rolling(length, min_periods=length).mean() * 0.2).replace(0.0, np.nan)
    return (df["high"] - var_p) / l_range, (df["low"] - var_p) / l_range, (df["close"] - var_p) / l_range


def compute_supertrend(df: pd.DataFrame, tr: pd.Series, atr_len: int = 7, mult: float = 2.0) -> np.ndarray:
    n = len(df)
    if n < atr_len + 2:
        return np.zeros(n, dtype=np.int8)
    atr = tr.ewm(alpha=1.0 / atr_len, min_periods=atr_len, adjust=False).mean().to_numpy()
    hl2 = ((df["high"] + df["low"]) / 2.0).to_numpy()
    close = df["close"].to_numpy()
    basic_ub, basic_lb = hl2 + mult * atr, hl2 - mult * atr
    final_ub, final_lb = np.copy(basic_ub), np.copy(basic_lb)
    direction = np.zeros(n, dtype=np.int8)
    direction[atr_len] = 1
    for i in range(atr_len + 1, n):
        if np.isnan(atr[i]):
            continue
        final_ub[i] = basic_ub[i] if (basic_ub[i] < final_ub[i - 1] or close[i - 1] > final_ub[i - 1]) else final_ub[i - 1]
        final_lb[i] = basic_lb[i] if (basic_lb[i] > final_lb[i - 1] or close[i - 1] < final_lb[i - 1]) else final_lb[i - 1]
        prev_d = direction[i - 1]
        if prev_d == 1:
            direction[i] = -1 if close[i] < final_lb[i] else 1
        elif prev_d == -1:
            direction[i] = 1 if close[i] > final_ub[i] else -1
        else:
            direction[i] = 1 if close[i] >= final_lb[i] else -1
    return direction


def compute_ttm_squeeze(df: pd.DataFrame, tr: pd.Series, length: int = 20, bb_mult: float = 2.0, kc_mult: float = 1.5) -> tuple[pd.Series, pd.Series]:
    sma_c = df["close"].rolling(length, min_periods=length).mean()
    std_c = df["close"].rolling(length, min_periods=length).std(ddof=0)
    sqz_on = ((sma_c - bb_mult * std_c) > (sma_c - kc_mult * tr.rolling(length, min_periods=length).mean())) & \
             ((sma_c + bb_mult * std_c) < (sma_c + kc_mult * tr.rolling(length, min_periods=length).mean()))
    donch_mid = (df["high"].rolling(length, min_periods=length).max() + df["low"].rolling(length, min_periods=length).min()) / 2.0
    delta_src = (df["close"] - (donch_mid + sma_c) / 2.0).to_numpy()
    mom = np.full(len(df), np.nan, dtype=float)
    if len(delta_src) >= length:
        k = np.arange(length, dtype=float)
        weights = (1.0 / length) + (6.0 * (k - (length - 1.0) / 2.0)) / (length * (length + 1.0))
        mom[length - 1:] = np.einsum("ij,j->i", sliding_window_view(delta_src, length), weights)
    return sqz_on, pd.Series(mom, index=df.index)


def compute_psar_dir(high: np.ndarray, low: np.ndarray, af_step: float = 0.02, af_max: float = 0.20) -> np.ndarray:
    n = len(high)
    dirs = np.zeros(n, dtype=np.int8)
    if n < 3:
        return dirs
    bull, sar, ep, af = True, low[0], high[0], af_step
    dirs[0] = 1
    for i in range(1, n):
        sar = sar + af * (ep - sar)
        if bull:
            sar = min(sar, low[i - 1], low[i - 2]) if i >= 2 else min(sar, low[i - 1])
            if low[i] < sar:
                bull, sar, ep, af = False, ep, low[i], af_step
            elif high[i] > ep:
                ep, af = high[i], min(af + af_step, af_max)
        else:
            sar = max(sar, high[i - 1], high[i - 2]) if i >= 2 else max(sar, high[i - 1])
            if high[i] > sar:
                bull, sar, ep, af = True, ep, high[i], af_step
            elif low[i] < ep:
                ep, af = low[i], min(af + af_step, af_max)
        dirs[i] = 1 if bull else -1
    return dirs


def compute_linreg_channel(close: np.ndarray, atr: np.ndarray, length: int = 50) -> tuple[np.ndarray, np.ndarray]:
    n = len(close)
    z, slope_norm = np.full(n, np.nan, dtype=float), np.full(n, np.nan, dtype=float)
    if n < length:
        return z, slope_norm
    x = np.arange(length, dtype=float)
    x_mean = x.mean()
    dx = x - x_mean
    win = sliding_window_view(close, length)
    y_mean = win.mean(axis=1, keepdims=True)
    slope = np.sum((win - y_mean) * dx, axis=1) / float(np.sum(dx ** 2))
    fitted = slope[:, None] * x[None, :] + (y_mean[:, 0] - slope * x_mean)[:, None]
    z[length - 1:] = (win[:, -1] - fitted[:, -1]) / (np.std(win - fitted, axis=1, ddof=0) + 1e-12)
    slope_norm[length - 1:] = (slope * length) / (atr[length - 1:] + 1e-12)
    return z, slope_norm


def compute_cci(df: pd.DataFrame, length: int = 20) -> np.ndarray:
    tp = ((df["high"] + df["low"] + df["close"]) / 3.0).to_numpy(dtype=float)
    cci = np.full(len(tp), np.nan, dtype=float)
    if len(tp) < length:
        return cci
    win = sliding_window_view(tp, length)
    sma = win.mean(axis=1)
    cci[length - 1:] = (tp[length - 1:] - sma) / (0.015 * np.mean(np.abs(win - sma[:, None]), axis=1) + 1e-12)
    return cci


def compute_demarker(df: pd.DataFrame, length: int = 14) -> np.ndarray:
    dh = df["high"].diff().clip(lower=0.0)
    dl = (-df["low"].diff()).clip(lower=0.0)
    num = dh.rolling(length, min_periods=length).mean()
    return (num / (num + dl.rolling(length, min_periods=length).mean() + 1e-12)).to_numpy(dtype=float)


def compute_wavetrend(df: pd.DataFrame, n1: int = 10, n2: int = 21) -> tuple[np.ndarray, np.ndarray]:
    ap = (df["high"] + df["low"] + df["close"]) / 3.0
    esa = ap.ewm(span=n1, adjust=False).mean()
    d = (ap - esa).abs().ewm(span=n1, adjust=False).mean()
    wt1 = ((ap - esa) / (0.015 * d + 1e-12)).ewm(span=n2, adjust=False).mean()
    return wt1.to_numpy(dtype=float), wt1.rolling(4, min_periods=4).mean().to_numpy(dtype=float)


def compute_heikin_ashi(o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ha_c = (o + h + l + c) / 4.0
    ha_o = np.empty_like(ha_c)
    ha_o[0] = (o[0] + c[0]) / 2.0
    for i in range(1, len(ha_c)):
        ha_o[i] = (ha_o[i - 1] + ha_c[i - 1]) / 2.0
    return ha_o, ha_c


def compute_daily_pivots(df: pd.DataFrame, min_bars_per_day: int = 6) -> dict[str, np.ndarray]:
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    dates = idx.date
    daily = df.groupby(dates).agg({"high": "max", "low": "min", "close": "last", "open": "count"})
    daily = daily[daily["open"] >= min_bars_per_day].sort_index()
    if daily.empty:
        na = np.full(len(idx), np.nan)
        return {col: na for col in ("P", "R1", "S1", "R2", "S2")}
    vd = np.array(daily.index, dtype="datetime64[D]")
    bd = np.array(dates, dtype="datetime64[D]")
    pos = np.searchsorted(vd, bd, side="left") - 1
    ok = pos >= 0
    pc = np.maximum(pos, 0)
    dh = np.where(ok, daily["high"].to_numpy(float)[pc], np.nan)
    dl = np.where(ok, daily["low"].to_numpy(float)[pc], np.nan)
    dc = np.where(ok, daily["close"].to_numpy(float)[pc], np.nan)
    p = (dh + dl + dc) / 3.0
    return {"P": p, "R1": 2.0 * p - dl, "S1": 2.0 * p - dh, "R2": p + (dh - dl), "S2": p - (dh - dl)}


def compute_base_indicators(df: pd.DataFrame) -> dict:
    tr = compute_true_range(df)
    atr14 = tr.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    atr20 = tr.ewm(alpha=1.0 / 20.0, min_periods=20, adjust=False).mean()
    vol_ratio = atr14 / (atr14.rolling(200, min_periods=40).median() + 1e-12)

    close = df["close"]
    ema8 = close.ewm(span=8, adjust=False).mean()
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema21 = close.ewm(span=21, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    ema200 = close.ewm(span=200, adjust=False).mean()

    sma6 = close.rolling(6, min_periods=6).mean()
    sma20 = close.rolling(20, min_periods=20).mean()
    std20 = close.rolling(20, min_periods=20).std(ddof=0)
    sma24 = close.rolling(24, min_periods=24).mean()
    std24 = close.rolling(24, min_periods=24).std(ddof=0)
    sma30 = close.rolling(30, min_periods=30).mean()
    std30 = close.rolling(30, min_periods=30).std(ddof=0)

    macd = ema12 - ema26
    macd_hist = macd - macd.ewm(span=9, adjust=False).mean()
    rsi7, rsi14 = wilder_rsi(close, 7), wilder_rsi(close, 14)
    crsi = compute_connors_rsi(close)
    vc_h, vc_l, vc_c = compute_value_chart(df, 5)
    chop = compute_choppiness(df, tr, 14)
    adx, plus_di, minus_di = compute_adx_di(df, tr, 14)

    lo14, hi14 = df["low"].rolling(14, min_periods=14).min(), df["high"].rolling(14, min_periods=14).max()
    stoch_k = (100.0 * (close - lo14) / ((hi14 - lo14) + 1e-12)).rolling(3).mean()
    stoch_d = stoch_k.rolling(3).mean()
    wpr14 = -100.0 * (hi14 - close) / ((hi14 - lo14) + 1e-12)

    lo3, hi3 = df["low"].rolling(3, min_periods=3).min(), df["high"].rolling(3, min_periods=3).max()
    stoch3_k = (100.0 * (close - lo3) / ((hi3 - lo3) + 1e-12)).rolling(3).mean()
    stoch3_d = stoch3_k.rolling(3).mean()

    hl2 = (df["high"] + df["low"]) / 2.0
    ao = hl2.rolling(5, min_periods=5).mean() - hl2.rolling(34, min_periods=34).mean()
    tenkan = (df["high"].rolling(9, min_periods=9).max() + df["low"].rolling(9, min_periods=9).min()) / 2.0
    kijun = (df["high"].rolling(26, min_periods=26).max() + df["low"].rolling(26, min_periods=26).min()) / 2.0
    senkou_a = ((tenkan + kijun) / 2.0).shift(26)
    senkou_b = ((df["high"].rolling(52, min_periods=52).max() + df["low"].rolling(52, min_periods=52).min()) / 2.0).shift(26)

    o_np, h_np, l_np, c_np = df["open"].to_numpy(float), df["high"].to_numpy(float), df["low"].to_numpy(float), close.to_numpy(float)
    atr14_np = atr14.to_numpy(float)
    sqz_on, sqz_mom = compute_ttm_squeeze(df, tr, 20, 2.0, 1.5)
    lr_z, lr_slope = compute_linreg_channel(c_np, atr14_np, 50)
    wt1, wt2 = compute_wavetrend(df, 10, 21)
    ha_o, ha_c = compute_heikin_ashi(o_np, h_np, l_np, c_np)

    return {
        "o": o_np, "h": h_np, "l": l_np, "c": c_np,
        "v": df["volume"].to_numpy(float) if "volume" in df.columns else np.ones(len(df), dtype=float),
        "atr14": atr14_np, "atr20": atr20.to_numpy(float), "vol_ratio": vol_ratio.to_numpy(float),
        "ema8": ema8.to_numpy(float), "ema21": ema21.to_numpy(float), "ema50": ema50.to_numpy(float), "ema200": ema200.to_numpy(float),
        "sma6": sma6.to_numpy(float), "sma20": sma20.to_numpy(float), "std20": std20.to_numpy(float),
        "sma24": sma24.to_numpy(float), "std24": std24.to_numpy(float),
        "z30": ((close - sma30) / (std30 + 1e-12)).to_numpy(float),
        "kc_up_20": (ema21 + 2.0 * atr20).to_numpy(float), "kc_lo_20": (ema21 - 2.0 * atr20).to_numpy(float),
        "macd_hist": macd_hist.to_numpy(float), "rsi7": rsi7.to_numpy(float), "rsi14": rsi14.to_numpy(float),
        "crsi": crsi.to_numpy(float), "vc_h": vc_h.to_numpy(float), "vc_l": vc_l.to_numpy(float), "vc_c": vc_c.to_numpy(float),
        "chop": chop.to_numpy(float), "adx": adx.to_numpy(float), "plus_di": plus_di.to_numpy(float), "minus_di": minus_di.to_numpy(float),
        "stoch_k": stoch_k.to_numpy(float), "stoch_d": stoch_d.to_numpy(float), "stoch3_k": stoch3_k.to_numpy(float), "stoch3_d": stoch3_d.to_numpy(float),
        "wpr14": wpr14.to_numpy(float), "ao": ao.to_numpy(float), "tenkan": tenkan.to_numpy(float), "kijun": kijun.to_numpy(float),
        "cloud_top": np.maximum(senkou_a.to_numpy(float), senkou_b.to_numpy(float)),
        "cloud_bot": np.minimum(senkou_a.to_numpy(float), senkou_b.to_numpy(float)),
        "st_fast": compute_supertrend(df, tr, 7, 2.0), "st_slow": compute_supertrend(df, tr, 10, 3.0),
        "psar_dir": compute_psar_dir(h_np, l_np), "lr_z": lr_z, "lr_slope": lr_slope,
        "cci20": compute_cci(df, 20), "dem14": compute_demarker(df, 14), "wt1": wt1, "wt2": wt2,
        "ha_o": ha_o, "ha_c": ha_c, "sqz_on": sqz_on.fillna(False).to_numpy(bool), "sqz_mom": sqz_mom.to_numpy(float),
        "pivots": compute_daily_pivots(df),
        "donch_hi20": df["high"].rolling(20, min_periods=20).max().shift(1).to_numpy(float),
        "donch_lo20": df["low"].rolling(20, min_periods=20).min().shift(1).to_numpy(float),
        "swing_hi20": df["high"].rolling(20, min_periods=20).max().shift(2).to_numpy(float),
        "swing_lo20": df["low"].rolling(20, min_periods=20).min().shift(2).to_numpy(float),
        "index": df.index,
    }


def _minutes_of(index: pd.DatetimeIndex) -> np.ndarray:
    idx = pd.DatetimeIndex(index)
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    return idx.to_numpy().astype("datetime64[m]").astype(np.int64)


def htf_alignment(df_target: pd.DataFrame, df_htf: pd.DataFrame | None, tf_min: int, htf_min: int) -> dict[str, np.ndarray]:
    n = len(df_target)
    if df_htf is None or len(df_htf) < 60:
        return {"trend": np.zeros(n, dtype=np.int8), "rsi": np.full(n, 50.0, dtype=float)}
    close = df_htf["close"].astype(float)
    e21, e50 = close.ewm(span=21, adjust=False).mean().to_numpy(), close.ewm(span=50, adjust=False).mean().to_numpy()
    c = close.to_numpy()
    trend = np.where((e21 > e50) & (c > e50), 1, np.where((e21 < e50) & (c < e50), -1, 0)).astype(np.int8)
    rsi = wilder_rsi(close, 14).fillna(50.0).to_numpy()
    j = np.searchsorted(_minutes_of(df_htf.index) + htf_min, _minutes_of(df_target.index) + tf_min, side="right") - 1
    ok = j >= 0
    jc = np.maximum(j, 0)
    return {"trend": np.where(ok, trend[jc], 0).astype(np.int8), "rsi": np.where(ok, rsi[jc], 50.0)}


def _prev(arr: np.ndarray, k: int = 1) -> np.ndarray:
    out = np.full_like(arr, np.nan, dtype=float)
    if len(arr) > k:
        out[k:] = arr[:-k]
    return out


def _sig_array(call_mask: np.ndarray, put_mask: np.ndarray) -> np.ndarray:
    c, p = np.asarray(call_mask, dtype=bool), np.asarray(put_mask, dtype=bool)
    out = np.zeros(len(c), dtype=np.int8)
    out[c] = 1
    out[p & ~c] = -1
    return out


def _non_repainting_divergence(ind: dict, osc: np.ndarray, bull_max_osc=None, bear_min_osc=None, zero_split=False, left=5, right=2) -> np.ndarray:
    h, l, o, c = ind["h"], ind["l"], ind["o"], ind["c"]
    n = len(c)
    out = np.zeros(n, dtype=np.int8)
    low_pivots, high_pivots = [], []
    for i in range(left + right, n):
        p = i - right
        if np.isnan(osc[p]) or np.isnan(osc[i]) or np.isnan(osc[i - 1]):
            continue
        wl = l[p - left : p + right + 1]
        if l[p] == np.min(wl) and np.sum(wl == l[p]) == 1:
            low_pivots.append((p, l[p], osc[p]))
            if len(low_pivots) >= 2:
                pp, pl, po = low_pivots[-2]
                if 5 <= (p - pp) <= 45 and l[p] < pl and osc[p] > po:
                    ok_z = (bull_max_osc is None or (osc[p] <= bull_max_osc and po <= bull_max_osc)) and (not zero_split or (osc[p] < 0 and po < 0))
                    if ok_z and osc[i] > osc[i - 1] and c[i] > o[i]:
                        out[i] = 1
        wh = h[p - left : p + right + 1]
        if h[p] == np.max(wh) and np.sum(wh == h[p]) == 1:
            high_pivots.append((p, h[p], osc[p]))
            if len(high_pivots) >= 2:
                pp, ph, po = high_pivots[-2]
                if 5 <= (p - pp) <= 45 and h[p] > ph and osc[p] < po:
                    ok_z = (bear_min_osc is None or (osc[p] >= bear_min_osc and po >= bear_min_osc)) and (not zero_split or (osc[p] > 0 and po > 0))
                    if ok_z and osc[i] < osc[i - 1] and c[i] < o[i] and out[i] == 0:
                        out[i] = -1
    return out


def _ao_twin_peaks(ind: dict) -> np.ndarray:
    ao, o, c = ind["ao"], ind["o"], ind["c"]
    out = np.zeros(len(c), dtype=np.int8)
    troughs, peaks = [], []
    for i in range(40, len(c)):
        p = i - 1
        if np.isnan(ao[i]) or np.isnan(ao[p]) or np.isnan(ao[i - 2]):
            continue
        if ao[p] < ao[i - 2] and ao[p] < ao[i] and ao[p] < 0.0:
            troughs.append((p, ao[p]))
            if len(troughs) >= 2 and 5 <= (p - troughs[-2][0]) <= 35 and ao[p] > troughs[-2][1] and np.all(ao[troughs[-2][0] : i + 1] < 0.0) and c[i] > o[i]:
                out[i] = 1
        if ao[p] > ao[i - 2] and ao[p] > ao[i] and ao[p] > 0.0:
            peaks.append((p, ao[p]))
            if len(peaks) >= 2 and 5 <= (p - peaks[-2][0]) <= 35 and ao[p] < peaks[-2][1] and np.all(ao[peaks[-2][0] : i + 1] > 0.0) and c[i] < o[i] and out[i] == 0:
                out[i] = -1
    return out


def _judas_london_series(ind: dict) -> np.ndarray:
    idx = pd.DatetimeIndex(ind["index"])
    idx_utc = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    dates, hours = idx_utc.date, idx_utc.hour
    o, h, l, c, atr = ind["o"], ind["h"], ind["l"], ind["c"], ind["atr14"]
    out = np.zeros(len(c), dtype=np.int8)
    asia = {}
    for i in range(len(c)):
        if 0 <= hours[i] < 7:
            cur = asia.get(dates[i])
            if cur is None:
                asia[dates[i]] = [h[i], l[i], 1]
            else:
                cur[0], cur[1], cur[2] = max(cur[0], h[i]), min(cur[1], l[i]), cur[2] + 1
    triggered = set()
    for i in range(1, len(c)):
        if not (7 <= hours[i] < 10):
            continue
        rng = asia.get(dates[i])
        if not rng or rng[2] < 12 or np.isnan(atr[i]) or atr[i] <= 0 or not (0.8 * atr[i] <= (rng[0] - rng[1]) <= 8.0 * atr[i]):
            continue
        if (dates[i], 1) not in triggered and l[i] < rng[1] and c[i] > rng[1] and c[i] > o[i]:
            out[i] = 1
            triggered.add((dates[i], 1))
        elif (dates[i], -1) not in triggered and h[i] > rng[0] and c[i] < rng[0] and c[i] < o[i]:
            out[i] = -1
            triggered.add((dates[i], -1))
    return out


def _orb_series(ind: dict, zone, start_h: int, start_m: int, end_h: int) -> np.ndarray:
    idx = pd.DatetimeIndex(ind["index"])
    local = (idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")).tz_convert(zone)
    dates, hours, mins = local.date, local.hour, local.minute
    c, o, h, l, atr = ind["c"], ind["o"], ind["h"], ind["l"], ind["atr14"]
    out = np.zeros(len(c), dtype=np.int8)
    or_end_m = start_m + 15
    ranges = {}
    for i in range(len(c)):
        if hours[i] == start_h and start_m <= mins[i] < or_end_m:
            cur = ranges.get(dates[i])
            if cur is None:
                ranges[dates[i]] = [h[i], l[i], 1]
            else:
                cur[0], cur[1], cur[2] = max(cur[0], h[i]), min(cur[1], l[i]), cur[2] + 1
    triggered = set()
    for i in range(1, len(c)):
        rng = ranges.get(dates[i])
        if rng is None or rng[2] < 2 or not ((hours[i] > start_h or (hours[i] == start_h and mins[i] >= or_end_m)) and hours[i] < end_h):
            continue
        if np.isnan(atr[i]) or atr[i] <= 0 or not (0.8 * atr[i] <= (rng[0] - rng[1]) <= 6.0 * atr[i]):
            continue
        if abs(c[i] - o[i]) < 0.40 * max(h[i] - l[i], 1e-12):
            continue
        if (dates[i], 1) not in triggered and c[i] > rng[0] and c[i - 1] <= rng[0]:
            out[i] = 1
            triggered.add((dates[i], 1))
        elif (dates[i], -1) not in triggered and c[i] < rng[1] and c[i - 1] >= rng[1]:
            out[i] = -1
            triggered.add((dates[i], -1))
    return out


def _fvg_series(ind: dict, htf_trend: np.ndarray) -> np.ndarray:
    o, h, l, c, atr = ind["o"], ind["h"], ind["l"], ind["c"], ind["atr14"]
    out = np.zeros(len(c), dtype=np.int8)
    for i in range(25, len(c)):
        if np.isnan(atr[i]) or atr[i] <= 0:
            continue
        for k in range(2, 11):
            m = i - k
            if m < 2 or np.isnan(atr[m - 1]):
                continue
            if (l[m] - h[m - 2]) >= 0.25 * atr[m - 1] and htf_trend[i] >= 0 and np.all(c[m + 1 : i] >= h[m - 2]) and l[i] <= l[m] and c[i] > h[m - 2] and c[i] > o[i]:
                out[i] = 1
                break
            if (l[m - 2] - h[m]) >= 0.25 * atr[m - 1] and htf_trend[i] <= 0 and np.all(c[m + 1 : i] <= l[m - 2]) and h[i] >= h[m] and c[i] < l[m - 2] and c[i] < o[i]:
                out[i] = -1
                break
    return out


def _mhi_1m_series(ind: dict) -> np.ndarray:
    idx = pd.DatetimeIndex(ind["index"])
    end_mins = (idx + pd.Timedelta(minutes=1)).minute
    o, c, atr = ind["o"], ind["c"], ind["atr14"]
    out = np.zeros(len(c), dtype=np.int8)
    for i in range(10, len(c)):
        if end_mins[i] % 5 != 0 or np.isnan(atr[i]) or atr[i] <= 0 or (idx[i] - idx[i - 2]) != pd.Timedelta(minutes=2):
            continue
        greens = sum(1 for j in (i - 2, i - 1, i) if (c[j] - o[j]) >= 0.05 * atr[i])
        reds = sum(1 for j in (i - 2, i - 1, i) if (o[j] - c[j]) >= 0.05 * atr[i])
        if greens + reds >= 2 and greens != reds:
            out[i] = 1 if reds > greens else -1
    return out




def _alligator_series(ind: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    hl2 = pd.Series((ind["h"] + ind["l"]) / 2.0, index=ind["index"])
    jaw = hl2.ewm(alpha=1.0 / 13.0, min_periods=13, adjust=False).mean().shift(8).to_numpy(float)
    teeth = hl2.ewm(alpha=1.0 / 8.0, min_periods=8, adjust=False).mean().shift(5).to_numpy(float)
    lips = hl2.ewm(alpha=1.0 / 5.0, min_periods=5, adjust=False).mean().shift(3).to_numpy(float)
    return jaw, teeth, lips


def _lw_first_2h_mask(index: pd.DatetimeIndex) -> np.ndarray:
    idx = pd.DatetimeIndex(index)
    utc = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    lon = utc.tz_convert(LONDON)
    ny = utc.tz_convert(NEW_YORK)
    lon_ok = (lon.hour >= 8) & (lon.hour < 10)
    ny_mins = ny.hour * 60 + ny.minute
    ny_ok = (ny_mins >= 9 * 60 + 30) & (ny_mins < 11 * 60 + 30)
    return np.asarray(lon_ok | ny_ok, dtype=bool)


_CROSS_CLOSES_5M: dict[str, pd.Series] = {}
_CROSS_SIG_CACHE: dict[str, dict[str, np.ndarray]] = {}
_CROSS_CACHE_TS: float = 0.0
_CROSS_LOCK = threading.RLock()


def update_cross_5m_cache(pair_name: str, close_series: pd.Series) -> None:
    if close_series is None or close_series.empty:
        return
    with _CROSS_LOCK:
        _CROSS_CLOSES_5M[pair_name] = close_series.tail(360).copy()


def get_cross_signals_for_pair(pair_name: str) -> dict[str, np.ndarray] | None:
    import time as _t
    global _CROSS_SIG_CACHE, _CROSS_CACHE_TS
    with _CROSS_LOCK:
        if len(_CROSS_CLOSES_5M) < 6:
            return None
        now_t = _t.time()
        if (now_t - _CROSS_CACHE_TS) > 25.0 or pair_name not in _CROSS_SIG_CACHE:
            _CROSS_SIG_CACHE = compute_cross_signals(dict(_CROSS_CLOSES_5M))
            _CROSS_CACHE_TS = now_t
        return _CROSS_SIG_CACHE.get(pair_name)


def evaluate_strategy_series(df: pd.DataFrame, strategy_key: str, ind: dict | None = None, htf_ctx: dict | None = None, regime_filter: bool = True, cross_signals: dict | None = None, pair_name: str = "") -> np.ndarray:
    if strategy_key in rev.PRESETS:
        if len(df) < 201:
            return np.zeros(len(df), dtype=np.int8)
        return rev.calculate_indicators(df)[strategy_key].to_numpy(dtype=np.int8)

    n = len(df)
    if n < 60:
        return np.zeros(n, dtype=np.int8)
    if ind is None:
        ind = compute_base_indicators(df)

    o, h, l, c = ind["o"], ind["h"], ind["l"], ind["c"]
    atr14, vol_ratio, chop, adx = ind["atr14"], ind["vol_ratio"], ind["chop"], ind["adx"]
    rsi7, rsi14 = ind["rsi7"], ind["rsi14"]
    sma20, std20 = ind["sma20"], ind["std20"]
    bb_up20, bb_lo20 = sma20 + 2.0 * std20, sma20 - 2.0 * std20
    htf_trend = htf_ctx["trend"] if htf_ctx is not None else np.zeros(n, dtype=np.int8)
    htf_rsi = htf_ctx["rsi"] if htf_ctx is not None else np.full(n, 50.0)

    if strategy_key in ("CORE_MR_5M", "CORE_MR_15M"):
        rng = np.maximum(h - l, 1e-12)
        lw = np.minimum(o, c) - l
        uw = h - np.maximum(o, c)
        z20 = (c - sma20) / (std20 + 1e-12)
        bb_up22 = sma20 + 2.2 * std20
        bb_lo22 = sma20 - 2.2 * std20
        calm_htf = (htf_rsi > 35.0) & (htf_rsi < 65.0)
        flat_ok = (chop >= 52.0) & (adx <= 22.0) & (vol_ratio >= 0.50) & (vol_ratio <= 1.60)
        bull_rev = (c > o) | (lw >= 0.45 * rng)
        bear_rev = (c < o) | (uw >= 0.45 * rng)
        raw = _sig_array(
            flat_ok & calm_htf & (c < bb_lo22) & (z20 < -2.0) & (rsi14 < 32.0) & bull_rev,
            flat_ok & calm_htf & (c > bb_up22) & (z20 > 2.0) & (rsi14 > 68.0) & bear_rev,
        )
    elif strategy_key == "CLASSIC_FLAT_1M":
        raw = _sig_array(
            (adx < 22.0) & (c <= bb_lo20) & (rsi14 < 40.0),
            (adx < 22.0) & (c >= bb_up20) & (rsi14 > 60.0),
        )
    elif strategy_key == "CLASSIC_TREND_5M":
        piv = ind["pivots"]
        near_s1 = (~np.isnan(piv["S1"])) & (c <= piv["S1"] * 1.002)
        near_r1 = (~np.isnan(piv["R1"])) & (c >= piv["R1"] * 0.998)
        raw = _sig_array(
            (adx >= 22.0) & (htf_trend == 1) & (rsi14 < 65.0) & ((c <= bb_lo20 * 1.003) | near_s1 | (rsi14 < 45.0)),
            (adx >= 22.0) & (htf_trend == -1) & (rsi14 > 35.0) & ((c >= bb_up20 * 0.997) | near_r1 | (rsi14 > 55.0)),
        )
    elif strategy_key in ("CORE_PB_5M", "CORE_PB_15M"):
        trend_ok = (chop <= 48.0) & (adx >= 23.0) & (vol_ratio >= 0.50) & (vol_ratio <= 2.50)
        raw = _sig_array(
            trend_ok & (htf_trend == 1) & (c > ind["ema50"]) & (l <= ind["ema21"] + 0.25 * atr14) & (rsi7 < 42.0) & (c > o) & (c > ind["ema8"]),
            trend_ok & (htf_trend == -1) & (c < ind["ema50"]) & (h >= ind["ema21"] - 0.25 * atr14) & (rsi7 > 58.0) & (c < o) & (c < ind["ema8"]),
        )
    elif strategy_key == "KC_RSI_5M":
        raw = _sig_array((c < ind["kc_lo_20"]) & (rsi14 < 30.0) & (c > o),
                         (c > ind["kc_up_20"]) & (rsi14 > 70.0) & (c < o))
    elif strategy_key == "STOCH_X_5M":
        k, d = ind["stoch_k"], ind["stoch_d"]
        raw = _sig_array((k < 20.0) & (k > d) & (_prev(k) <= _prev(d)) & (c > o),
                         (k > 80.0) & (k < d) & (_prev(k) >= _prev(d)) & (c < o))
    elif strategy_key == "STOCH_EMA_SR_5M":
        k, d = ind["stoch_k"], ind["stoch_d"]
        piv = ind["pivots"]
        near_sup = (l <= ind["ema21"] + 0.25 * atr14) | ((~np.isnan(piv["S1"])) & (l <= piv["S1"] + 0.25 * atr14))
        near_res = (h >= ind["ema21"] - 0.25 * atr14) | ((~np.isnan(piv["R1"])) & (h >= piv["R1"] - 0.25 * atr14))
        raw = _sig_array((c > ind["ema50"]) & near_sup & (k < 30.0) & (k > d) & (_prev(k) <= _prev(d)) & (c > o),
                         (c < ind["ema50"]) & near_res & (k > 70.0) & (k < d) & (_prev(k) >= _prev(d)) & (c < o))
    elif strategy_key in ("ALLIGATOR_5M", "ALLIGATOR_15M"):
        jaw, teeth, lips = _alligator_series(ind)
        bull = (lips > teeth) & (teeth > jaw) & (c > lips) & (_prev(c) <= _prev(lips)) & (c > o)
        bear = (lips < teeth) & (teeth < jaw) & (c < lips) & (_prev(c) >= _prev(lips)) & (c < o)
        raw = _sig_array(bull, bear)
    elif strategy_key in ("LW_SNIPER_5M", "LW_SNIPER_15M"):
        wpr = ind["wpr14"]
        sess_ok = _lw_first_2h_mask(ind["index"])
        raw = _sig_array(sess_ok & (_prev(wpr) < -85.0) & (wpr >= -80.0) & (c > o),
                         sess_ok & (_prev(wpr) > -15.0) & (wpr <= -20.0) & (c < o))
    elif strategy_key == "MA_STOCH_5M":
        k, d = ind["stoch_k"], ind["stoch_d"]
        raw = _sig_array((ind["ema21"] > ind["ema50"]) & (c > ind["ema50"]) & (k < 35.0) & (k > d) & (_prev(k) <= _prev(d)) & (c > o),
                         (ind["ema21"] < ind["ema50"]) & (c < ind["ema50"]) & (k > 65.0) & (k < d) & (_prev(k) >= _prev(d)) & (c < o))
    elif strategy_key in EXTENDED_META:
        raw = eval_extended_strategy(df, strategy_key, ind, htf_trend)
    elif strategy_key in EXTENDED_META_V2:
        raw = eval_extended_v2_strategy(df, strategy_key, ind, htf_trend)
    elif strategy_key in V3_META:
        raw = eval_v3_strategy(df, strategy_key, ind, htf_trend)
    elif strategy_key in V4_META:
        raw = eval_v4_strategy(df, strategy_key, ind, htf_trend)
    elif strategy_key in V6_META:
        raw = eval_v6_external_strategy(df, strategy_key, ind, htf_trend)
    elif strategy_key in V7_META:
        raw = eval_v7_yt8_strategy(df, strategy_key, ind, htf_trend)
    elif strategy_key in V8_META:
        raw = eval_v8_channel_strategy(df, strategy_key, ind, htf_trend)
    elif strategy_key in V10_META:
        raw = eval_v10_strategy(df, strategy_key, ind, htf_trend)
    elif strategy_key in BSTART_META:
        raw = eval_bstart_strategy(df, strategy_key, ind, pair_name=pair_name)
    elif strategy_key in V27_META:
        raw = eval_v27_strategy(df, strategy_key, ind)
    elif strategy_key in V28_META:
        raw = eval_v28_strategy(df, strategy_key, ind, pair_name=pair_name)
    elif strategy_key in V28_4_META:
        raw = eval_v28_4_strategy(strategy_key, df, ind)
    elif strategy_key in CP_META:
        raw = evaluate_cp_series(df, strategy_key, ind)
    elif strategy_key in XPR_META:
        if cross_signals and strategy_key in cross_signals and len(cross_signals[strategy_key]) == n:
            raw = np.asarray(cross_signals[strategy_key], dtype=np.int8)
        else:
            raw = np.zeros(n, dtype=np.int8)
    elif strategy_key in ("CRSI_5M", "CRSI_1M"):
        raw = _sig_array((ind["crsi"] < 10.0) & (c > o), (ind["crsi"] > 90.0) & (c < o))
    elif strategy_key in ("VALUE_CH_5M", "VALUE_CH_1M"):
        raw = _sig_array((ind["vc_l"] <= -8.0) & (ind["vc_c"] <= -6.0), (ind["vc_h"] >= 8.0) & (ind["vc_c"] >= 6.0))
    elif strategy_key in ("OSC_CONS_5M", "OSC_CONS_3M"):
        k, d = ind["stoch_k"], ind["stoch_d"]
        raw = _sig_array((~ind["sqz_on"]) & (c < bb_lo20) & (rsi7 < 25.0) & (k < 25.0) & (k > d) & (_prev(k) <= _prev(d)),
                         (~ind["sqz_on"]) & (c > bb_up20) & (rsi7 > 75.0) & (k > 75.0) & (k < d) & (_prev(k) >= _prev(d)))
    elif strategy_key in ("BB_KC_REV_5M", "BB_KC_REV_15M"):
        calm = (htf_rsi > 38.0) & (htf_rsi < 62.0)
        raw = _sig_array(calm & (c < sma20 - 2.5 * std20) & (c < ind["kc_lo_20"]) & (ind["z30"] < -2.3),
                         calm & (c > sma20 + 2.5 * std20) & (c > ind["kc_up_20"]) & (ind["z30"] > 2.3))
    elif strategy_key == "PIVOT_REV_5M":
        piv = ind["pivots"]
        tol = 0.15 * atr14
        bull = ((~np.isnan(piv["S1"])) & (l <= piv["S1"] + tol) & (c > piv["S1"]) & (c > o) & (rsi14 < 38.0)) | \
               ((~np.isnan(piv["S2"])) & (l <= piv["S2"] + tol) & (c > piv["S2"]) & (c > o) & (rsi14 < 38.0))
        bear = ((~np.isnan(piv["R1"])) & (h >= piv["R1"] - tol) & (c < piv["R1"]) & (c < o) & (rsi14 > 62.0)) | \
               ((~np.isnan(piv["R2"])) & (h >= piv["R2"] - tol) & (c < piv["R2"]) & (c < o) & (rsi14 > 62.0))
        raw = _sig_array(bull, bear)
    elif strategy_key in ("EXH_STRK_1M", "EXH_STRK_3M"):
        g = pd.Series((c > o).astype(int)).rolling(4).sum().to_numpy() == 4
        r = pd.Series((c < o).astype(int)).rolling(4).sum().to_numpy() == 4
        raw = _sig_array(r & (c < bb_lo20) & (rsi7 < 20.0), g & (c > bb_up20) & (rsi7 > 80.0))
    elif strategy_key in ("STARC_5M", "STARC_15M"):
        raw = _sig_array((l < ind["sma6"] - 2.0 * atr14) & (c > ind["sma6"] - 2.0 * atr14) & (c > o) & (rsi14 < 38.0),
                         (h > ind["sma6"] + 2.0 * atr14) & (c < ind["sma6"] + 2.0 * atr14) & (c < o) & (rsi14 > 62.0))
    elif strategy_key == "LINREG_5M":
        flat_ch = np.abs(ind["lr_slope"]) < 2.5
        raw = _sig_array(flat_ch & (ind["lr_z"] < -2.0) & (rsi14 < 38.0) & (c > o), flat_ch & (ind["lr_z"] > 2.0) & (rsi14 > 62.0) & (c < o))
    elif strategy_key == "HUBBA_5M":
        sk, sd = ind["stoch3_k"], ind["stoch3_d"]
        raw = _sig_array((c < ind["sma24"] - 1.5 * ind["std24"]) & (ind["vc_l"] <= -7.5) & (sk > sd) & (_prev(sk) <= _prev(sd)) & (sk < 35.0),
                         (c > ind["sma24"] + 1.5 * ind["std24"]) & (ind["vc_h"] >= 7.5) & (sk < sd) & (_prev(sk) >= _prev(sd)) & (sk > 65.0))
    elif strategy_key in ("MTF_PB_1M_15", "MTF_PB_3M_15", "MTF_PB_5M_60"):
        raw = _sig_array((htf_trend == 1) & (c > ind["ema50"]) & (l <= ind["ema21"] + 0.25 * atr14) & (rsi7 < 35.0) & (c > o),
                         (htf_trend == -1) & (c < ind["ema50"]) & (h >= ind["ema21"] - 0.25 * atr14) & (rsi7 > 65.0) & (c < o))
    elif strategy_key in ("EMA_RIB_3M", "EMA_RIB_5M"):
        e8, e21, e50 = ind["ema8"], ind["ema21"], ind["ema50"]
        raw = _sig_array((e8 > e21) & (e21 > e50) & (l <= e8) & (c > e50) & (c > e8) & (_prev(c) <= _prev(e8)),
                         (e8 < e21) & (e21 < e50) & (h >= e8) & (c < e50) & (c < e8) & (_prev(c) >= _prev(e8)))
    elif strategy_key in ("MACD_ADX_5M", "MACD_ADX_15M"):
        hist, ph, e50 = ind["macd_hist"], _prev(ind["macd_hist"]), ind["ema50"]
        raw = _sig_array((c > e50) & (adx > 22.0) & (ind["plus_di"] > ind["minus_di"]) & (hist > 0.0) & (ph <= 0.0),
                         (c < e50) & (adx > 22.0) & (ind["minus_di"] > ind["plus_di"]) & (hist < 0.0) & (ph >= 0.0))
    elif strategy_key in ("ST_MOM_3M", "ST_MOM_5M"):
        stf, sts = ind["st_fast"], ind["st_slow"]
        pstf = _prev(stf.astype(float))
        raw = _sig_array((sts == 1) & (stf == 1) & (pstf == -1), (sts == -1) & (stf == -1) & (pstf == 1))
    elif strategy_key in ("PSAR_EMA_5M", "PSAR_EMA_15M"):
        psar, ppsar = ind["psar_dir"], _prev(ind["psar_dir"].astype(float))
        hist, ph = ind["macd_hist"], _prev(ind["macd_hist"])
        raw = _sig_array((c > ind["ema200"]) & (psar == 1) & ((ppsar == -1) | ((hist > 0.0) & (ph <= 0.0))),
                         (c < ind["ema200"]) & (psar == -1) & ((ppsar == 1) | ((hist < 0.0) & (ph >= 0.0))))
    elif strategy_key in ("ICHI_TK_5M", "ICHI_TK_15M"):
        tk, kj = ind["tenkan"], ind["kijun"]
        raw = _sig_array((c > ind["cloud_top"]) & (tk > kj) & (_prev(tk) <= _prev(kj)) & (c > _prev(c, 26)),
                         (c < ind["cloud_bot"]) & (tk < kj) & (_prev(tk) >= _prev(kj)) & (c < _prev(c, 26)))
    elif strategy_key == "HA_EMA_5M":
        hac, hao = ind["ha_c"], ind["ha_o"]
        sk, sd = ind["stoch_k"], ind["stoch_d"]
        raw = _sig_array((hac > hao) & (_prev(hac) <= _prev(hao)) & (c > ind["ema50"]) & (sk > sd) & (sk < 75.0) & (c > o),
                         (hac < hao) & (_prev(hac) >= _prev(hao)) & (c < ind["ema50"]) & (sk < sd) & (sk > 25.0) & (c < o))
    elif strategy_key in ("TTM_SQZ_5M", "TTM_SQZ_15M"):
        sqz, mom = ind["sqz_on"], ind["sqz_mom"]
        rel = (pd.Series(sqz.astype(int)).shift(1).rolling(3).sum().to_numpy() == 3) & (~sqz)
        raw = _sig_array(rel & (mom > 0.0) & (mom > _prev(mom)), rel & (mom < 0.0) & (mom < _prev(mom)))
    elif strategy_key == "ORB_LON_5M":
        raw = _orb_series(ind, LONDON, 8, 0, 12)
    elif strategy_key == "ORB_NY_5M":
        raw = _orb_series(ind, NEW_YORK, 9, 30, 13)
    elif strategy_key == "DONCH_BRK_5M":
        body = np.abs(c - o)
        rng = np.maximum(h - l, 1e-12)
        raw = _sig_array((c > ind["donch_hi20"]) & (_prev(c) <= ind["donch_hi20"]) & (body >= 0.55 * rng),
                         (c < ind["donch_lo20"]) & (_prev(c) >= ind["donch_lo20"]) & (body >= 0.55 * rng))
    elif strategy_key == "JUDAS_LON_5M":
        raw = _judas_london_series(ind)
    elif strategy_key in ("DIV_RSI_5M", "DIV_RSI_15M"):
        raw = _non_repainting_divergence(ind, rsi14, bull_max_osc=40.0, bear_min_osc=60.0)
    elif strategy_key in ("DIV_MACD_5M", "DIV_MACD_15M"):
        raw = _non_repainting_divergence(ind, ind["macd_hist"], zero_split=True)
    elif strategy_key == "AO_TWIN_5M":
        raw = _ao_twin_peaks(ind)
    elif strategy_key == "AO_ZERO_3M":
        ao = ind["ao"]
        raw = _sig_array((ao > 0.0) & (_prev(ao) <= 0.0) & (c > ind["ema50"]), (ao < 0.0) & (_prev(ao) >= 0.0) & (c < ind["ema50"]))
    elif strategy_key in ("CCI_WPR_5M", "CCI_WPR_3M"):
        cci, wpr = ind["cci20"], ind["wpr14"]
        raw = _sig_array((_prev(cci) < -100.0) & (cci >= -100.0) & (_prev(wpr) < -80.0) & (wpr > _prev(wpr)) & (c > o),
                         (_prev(cci) > 100.0) & (cci <= 100.0) & (_prev(wpr) > -20.0) & (wpr < _prev(wpr)) & (c < o))
    elif strategy_key == "DEM_BB_5M":
        dem = ind["dem14"]
        raw = _sig_array((dem < 0.30) & ((l <= bb_lo20) | (_prev(l) <= _prev(bb_lo20))) & (c > bb_lo20) & (c > o),
                         (dem > 0.70) & ((h >= bb_up20) | (_prev(h) >= _prev(bb_up20))) & (c < bb_up20) & (c < o))
    elif strategy_key == "WT_CROSS_5M":
        wt1, wt2 = ind["wt1"], ind["wt2"]
        raw = _sig_array((_prev(wt1) <= _prev(wt2)) & (wt1 > wt2) & (wt1 < -53.0) & (c > o),
                         (_prev(wt1) >= _prev(wt2)) & (wt1 < wt2) & (wt1 > 53.0) & (c < o))
    elif strategy_key in ("LIQ_SWP_3M", "LIQ_SWP_5M"):
        rng = np.maximum(h - l, 1e-12)
        lw, uw = np.minimum(o, c) - l, h - np.maximum(o, c)
        sh, sl = ind["swing_hi20"], ind["swing_lo20"]
        raw = _sig_array((l < sl) & (c > sl) & ((sl - l) >= 0.1 * atr14) & ((sl - l) <= 2.0 * atr14) & ((c > o) | (lw >= 0.45 * rng)),
                         (h > sh) & (c < sh) & ((h - sh) >= 0.1 * atr14) & ((h - sh) <= 2.0 * atr14) & ((c < o) | (uw >= 0.45 * rng)))
    elif strategy_key in ("FVG_IMP_3M", "FVG_IMP_5M"):
        raw = _fvg_series(ind, htf_trend)
    elif strategy_key == "PA_PIN_BB_5M":
        rng, body = np.maximum(h - l, 1e-12), np.abs(c - o)
        lw, uw = np.minimum(o, c) - l, h - np.maximum(o, c)
        raw = _sig_array((lw > 2.0 * body) & (lw > 0.60 * rng) & (l < bb_lo20) & (c > bb_lo20) & (rsi14 < 35.0),
                         (uw > 2.0 * body) & (uw > 0.60 * rng) & (h > bb_up20) & (c < bb_up20) & (rsi14 > 65.0))
    elif strategy_key == "PA_ENG_SR_5M":
        po, pc = _prev(o), _prev(c)
        raw = _sig_array((pc < po) & (c > o) & (c >= po) & (o <= pc) & (np.abs(c - o) >= 0.5 * atr14) & ((l <= bb_lo20) | (l <= ind["swing_lo20"] + 0.15 * atr14)),
                         (pc > po) & (c < o) & (c <= po) & (o >= pc) & (np.abs(c - o) >= 0.5 * atr14) & ((h >= bb_up20) | (h >= ind["swing_hi20"] - 0.15 * atr14)))
    elif strategy_key == "PA_FAKEY_5M":
        inside = (_prev(h, 1) <= _prev(h, 2)) & (_prev(l, 1) >= _prev(l, 2))
        raw = _sig_array(inside & (l < _prev(l, 2)) & (c > _prev(l, 1)) & (c > o), inside & (h > _prev(h, 2)) & (c < _prev(h, 1)) & (c < o))
    elif strategy_key == "PA_MHI_1M":
        raw = _mhi_1m_series(ind)
    elif strategy_key == "PA_3LS_5M":
        o1, c1, o2, c2, o3, c3 = _prev(o, 1), _prev(c, 1), _prev(o, 2), _prev(c, 2), _prev(o, 3), _prev(c, 3)
        raw = _sig_array((c3 < o3) & (c2 < o2) & (c1 < o1) & (c2 < c3) & (c1 < c2) & (c > o) & (c > o3) & (rsi14 < 55.0),
                         (c3 > o3) & (c2 > o2) & (c1 > o1) & (c2 > c3) & (c1 > c2) & (c < o) & (c < o3) & (rsi14 > 45.0))
    else:
        raw = np.zeros(n, dtype=np.int8)

    if len(raw):
        raw[:min(200 if strategy_key.startswith("PSAR_EMA") else 120, n - 1)] = 0
    if not regime_filter:
        return raw

    reg_type = STRATEGIES_META.get(strategy_key, {}).get("regime", "ANY")
    liq_ok = (~np.isnan(vol_ratio)) & (vol_ratio >= 0.40) & (vol_ratio <= 3.20)
    if reg_type == "RANGE":
        reg_ok = liq_ok & (chop >= 50.0) & (adx <= 24.0)
    elif reg_type == "TREND":
        not_exhausted = (np.abs(c - o) <= 2.2 * atr14) & ((h - l) <= 2.2 * atr14)
        reg_ok = liq_ok & (chop <= 50.0) & (adx >= 18.0) & not_exhausted
    elif reg_type == "BREAKOUT":
        not_exhausted = (np.abs(c - o) <= 2.2 * atr14) & ((h - l) <= 2.2 * atr14)
        reg_ok = (liq_ok if strategy_key.startswith("TTM_SQZ") else (liq_ok & (chop <= 55.0))) & not_exhausted
    elif reg_type == "SMC":
        if strategy_key.startswith(("LIQ_SWP", "VL_ASIA", "VL_NY")):
            reg_ok = liq_ok & (vol_ratio >= 0.50) & np.array([is_killzone(ts) for ts in ind["index"]], dtype=bool)
        else:
            reg_ok = liq_ok & (adx >= 16.0)
    elif reg_type == "PA":
        reg_ok = liq_ok & (vol_ratio >= 0.50)
    else:
        reg_ok = liq_ok
    return np.where(reg_ok, raw, 0).astype(np.int8)


def _normalize_frame(df: pd.DataFrame | None) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if out.index.tz is not None:
        out.index = out.index.tz_convert("UTC").tz_localize(None)
    return out.sort_index()


def build_candidate(pair_name, strategy_key, meta, bar_open, close_price, sig_val, atr_val, rsi_val, adx_val, chop_val, vr_val, bar_end, age, has_htf) -> dict:
    """Єдине місце, де формується кандидат: ним користуються і живий скан, і повний бектест."""
    tf_name, tf_min, htf_min = meta["tf"], meta["tf_min"], meta.get("htf")
    exp = int(meta["exp"])
    if strategy_key == "CORE_MR_5M":
        exp = 5 if vr_val >= 1.15 else (15 if vr_val <= 0.80 else 10)
    elif strategy_key == "CORE_MR_15M":
        exp = 15 if vr_val >= 1.10 else 30
    elif strategy_key == "CORE_PB_5M":
        exp = 10 if vr_val >= 1.15 else 15
    elif strategy_key == "CORE_PB_15M":
        exp = 30 if vr_val >= 1.10 else 45
    return {
        "pair": pair_name, "tf": tf_name, "tf_minutes": tf_min, "strategy": strategy_key,
        "strategy_title": meta["title"], "category": meta["category"], "family": meta.get("family", meta["category"]), "ui_group": meta.get("ui_group", meta["category"]),
        "signal": "CALL" if sig_val > 0 else "PUT", "current_price": close_price,
        "atr": atr_val, "rsi": rsi_val, "adx": adx_val, "chop": chop_val, "vol_ratio": vr_val,
        "weight": meta.get("weight", 1.0), "bar_id": f"{pair_name}|{tf_name}|{bar_open}",
        "bar_end": bar_end, "bar_age_sec": age, "exp_range": (exp, exp), "suggested_exp": exp,
        "session": session_name(bar_end), "confirmations": 1 if has_htf else 0,
        "confirmation_names": [f"HTF_{htf_min}m"] if htf_min else [],
        "regime": meta["regime"], "priority": meta["priority"],
        "reason": f"{meta['title']} ({tf_name}), CHOP={chop_val:.1f}, ADX={adx_val:.1f}, exp={exp} хв",
    }


def generate_all_candidates(pair_name: str, frames: dict[str, pd.DataFrame], now, strategies_status: dict | None = None, pair_enabled=None) -> list[dict]:
    now_ts = pd.Timestamp(now)
    if now_ts.tzinfo is not None:
        now_ts = now_ts.tz_convert("UTC").tz_localize(None)
    status = strategies_status if strategies_status is not None else {}
    use_session = bool(status.get("session_filter", False))
    use_regime = bool(status.get("regime_filter", True))
    candidates = []

    if any(status.get(k, True) for k in rev.PRESETS if k in STRATEGIES_META):
        for rc in rev.generate_candidates(pair_name, {"5m": frames.get("5m")}, now_ts, status, pair_enabled=pair_enabled, collect_all=True):
            if rc["strategy"] not in STRATEGIES_META:
                continue
            meta = STRATEGIES_META[rc["strategy"]]
            rc.setdefault("weight", meta.get("weight", 1.3))
            rc.setdefault("priority", meta.get("priority", 98))
            rc.setdefault("category", "REV")
            rc.setdefault("vol_ratio", 1.0)
            candidates.append(rc)

    closed_by_tf, ind_by_tf, htf_cache = {}, {}, {}
    for tf_name, tf_min in (("1m", 1), ("3m", 3), ("5m", 5), ("15m", 15), ("60m", 60)):
        raw_df = _normalize_frame(frames.get(tf_name))
        if not raw_df.empty:
            closed = raw_df.loc[raw_df.index + pd.Timedelta(minutes=tf_min) <= now_ts]
            if not closed.empty:
                closed_by_tf[tf_name] = closed
                if tf_name == "5m":
                    update_cross_5m_cache(pair_name, closed["close"])

    for strategy_key, meta in list(STRATEGIES_META.items()):
        if strategy_key in rev.PRESETS or not status.get(strategy_key, False):
            continue
        tf_name, tf_min = meta["tf"], meta["tf_min"]
        closed = closed_by_tf.get(tf_name)
        min_bars = 201 if (tf_min == 5 or strategy_key.startswith("PSAR_EMA")) else 120
        if closed is None or len(closed) < min_bars:
            continue
        bar_end = closed.index[-1] + pd.Timedelta(minutes=tf_min)
        age = (now_ts - bar_end).total_seconds()
        max_age = 45 if tf_min <= 1 else (90 if tf_min <= 3 else 180)
        if not (0.0 <= age <= max_age):
            continue
        if use_session and not session_allowed(strategy_key, bar_end):
            continue
        if pair_enabled is not None and not pair_enabled(pair_name, strategy_key):
            continue

        if tf_name not in ind_by_tf:
            ind_by_tf[tf_name] = compute_base_indicators(closed)
        ind = ind_by_tf[tf_name]
        htf_min = meta.get("htf")
        htf_ctx = None
        if htf_min:
            htf_key = (tf_name, htf_min)
            if htf_key not in htf_cache:
                htf_cache[htf_key] = htf_alignment(closed, closed_by_tf.get(f"{htf_min}m"), tf_min, htf_min)
            htf_ctx = htf_cache[htf_key]

        xsig = get_cross_signals_for_pair(pair_name) if strategy_key in XPR_META else None
        sig_series = evaluate_strategy_series(closed, strategy_key, ind=ind, htf_ctx=htf_ctx, regime_filter=use_regime, cross_signals=xsig, pair_name=pair_name)
        sig_val = int(sig_series[-1]) if len(sig_series) else 0
        if sig_val == 0:
            continue

        atr_val = float(ind["atr14"][-1]) if not np.isnan(ind["atr14"][-1]) else 0.0
        if atr_val <= 0:
            continue
        rsi_val = float(ind["rsi14"][-1]) if not np.isnan(ind["rsi14"][-1]) else 50.0
        chop_val = float(ind["chop"][-1]) if not np.isnan(ind["chop"][-1]) else 50.0
        adx_val = float(ind["adx"][-1]) if not np.isnan(ind["adx"][-1]) else 20.0
        vr_val = float(ind["vol_ratio"][-1]) if not np.isnan(ind["vol_ratio"][-1]) else 1.0
        candidates.append(build_candidate(
            pair_name, strategy_key, meta, closed.index[-1], float(closed["close"].iloc[-1]), sig_val,
            atr_val, rsi_val, adx_val, chop_val, vr_val, bar_end, age, htf_ctx is not None,
        ))

    candidates.sort(key=lambda c: (c.get("priority", 50), c.get("confirmations", 0)), reverse=True)
    return candidates


def diagnose_pair_market(pair_name: str, frames: dict[str, pd.DataFrame], now, strategies_status: dict, pair_enabled=None, mute_check=None) -> dict:
    now_ts = pd.Timestamp(now)
    if now_ts.tzinfo is not None:
        now_ts = now_ts.tz_convert("UTC").tz_localize(None)
    df_5m = _normalize_frame(frames.get("5m"))
    closed_5m = df_5m.loc[df_5m.index + pd.Timedelta(minutes=5) <= now_ts] if not df_5m.empty else pd.DataFrame()
    chop = adx = rsi14 = price = vol_ratio = None
    sess = session_name(now_ts)
    if len(closed_5m) >= 60:
        ind = compute_base_indicators(closed_5m)
        chop, adx, rsi14, vol_ratio = float(ind["chop"][-1]), float(ind["adx"][-1]), float(ind["rsi14"][-1]), float(ind["vol_ratio"][-1])
        price = float(closed_5m["close"].iloc[-1])
        sess = session_name(closed_5m.index[-1] + pd.Timedelta(minutes=5))

    def _trend_label(df_htf):
        df_h = _normalize_frame(df_htf)
        if df_h.empty or len(df_h) < 55:
            return "—"
        cl = df_h["close"].astype(float)
        e21, e50, last_c = float(cl.ewm(span=21, adjust=False).mean().iloc[-1]), float(cl.ewm(span=50, adjust=False).mean().iloc[-1]), float(cl.iloc[-1])
        return "🟢 Висхідний" if (e21 > e50 and last_c > e50) else ("🔴 Низхідний" if (e21 < e50 and last_c < e50) else "🟡 Боковий")

    checked = off_global = off_pair = off_session = muted = 0
    for key in list(STRATEGIES_META):
        if not strategies_status.get(key, False):
            off_global += 1
        elif pair_enabled is not None and not pair_enabled(pair_name, key):
            off_pair += 1
        elif mute_check is not None and mute_check(key)[0]:
            muted += 1
        elif strategies_status.get("session_filter", False) and not session_allowed(key, now_ts):
            off_session += 1
        else:
            checked += 1
    return {
        "pair": pair_name, "session": sess, "price": price, "chop": chop, "adx": adx, "rsi14": rsi14, "vol_ratio": vol_ratio,
        "trend_15m": _trend_label(frames.get("15m")), "trend_60m": _trend_label(frames.get("60m")),
        "checked": checked, "off_global": off_global, "off_pair": off_pair, "off_session": off_session, "muted": muted,
    }


def preview_pair_signals(pair_name: str, frames: dict[str, pd.DataFrame], now, strategies_status: dict | None = None, pair_enabled=None) -> dict:
    """Швидкий знімок для Радара: хто голосує на останній закритій свічці та наскільки близько осцилятори до зони входу."""
    now_ts = pd.Timestamp(now)
    if now_ts.tzinfo is not None:
        now_ts = now_ts.tz_convert("UTC").tz_localize(None)
    status = strategies_status if strategies_status is not None else {}
    use_session = bool(status.get("session_filter", False))
    use_regime = bool(status.get("regime_filter", True))

    closed_by_tf, ind_by_tf, htf_cache = {}, {}, {}
    for tf_name, tf_min in (("1m", 1), ("3m", 3), ("5m", 5), ("15m", 15), ("60m", 60)):
        raw_df = _normalize_frame(frames.get(tf_name))
        if not raw_df.empty:
            closed = raw_df.loc[raw_df.index + pd.Timedelta(minutes=tf_min) <= now_ts]
            if not closed.empty:
                closed_by_tf[tf_name] = closed

    call_strats, put_strats = [], []
    if any(status.get(k, True) for k in rev.PRESETS if k in STRATEGIES_META) and "5m" in closed_by_tf:
        df5 = closed_by_tf["5m"]
        if len(df5) >= 201:
            ind_rev = rev.calculate_indicators(df5)
            last_r = ind_rev.iloc[-1]
            bar_end = df5.index[-1] + pd.Timedelta(minutes=5)
            chop_v = float(last_r["chop"]) if pd.notna(last_r.get("chop")) else 50.0
            adx_v = float(last_r["adx"]) if pd.notna(last_r.get("adx")) else 20.0
            reg_ok = (not use_regime) or (chop_v >= 50.0 and adx_v <= 24.0)
            if reg_ok:
                for sk in rev.PRESETS:
                    if sk not in STRATEGIES_META or not status.get(sk, True) or not last_r[sk]:
                        continue
                    if use_session and not session_allowed(sk, bar_end):
                        continue
                    if pair_enabled is not None and not pair_enabled(pair_name, sk):
                        continue
                    (call_strats if last_r[sk] > 0 else put_strats).append(sk)

    for strategy_key, meta in list(STRATEGIES_META.items()):
        if strategy_key in rev.PRESETS or not status.get(strategy_key, False):
            continue
        tf_name, tf_min = meta["tf"], meta["tf_min"]
        closed = closed_by_tf.get(tf_name)
        min_bars = 201 if (tf_min == 5 or strategy_key.startswith("PSAR_EMA")) else 120
        if closed is None or len(closed) < min_bars:
            continue
        bar_end = closed.index[-1] + pd.Timedelta(minutes=tf_min)
        if use_session and not session_allowed(strategy_key, bar_end):
            continue
        if pair_enabled is not None and not pair_enabled(pair_name, strategy_key):
            continue
        if tf_name not in ind_by_tf:
            ind_by_tf[tf_name] = compute_base_indicators(closed)
        ind = ind_by_tf[tf_name]
        htf_min = meta.get("htf")
        htf_ctx = None
        if htf_min:
            htf_key = (tf_name, htf_min)
            if htf_key not in htf_cache:
                htf_cache[htf_key] = htf_alignment(closed, closed_by_tf.get(f"{htf_min}m"), tf_min, htf_min)
            htf_ctx = htf_cache[htf_key]
        sig_series = evaluate_strategy_series(closed, strategy_key, ind=ind, htf_ctx=htf_ctx, regime_filter=use_regime, pair_name=pair_name)
        sv = int(sig_series[-1]) if len(sig_series) else 0
        if sv > 0:
            call_strats.append(strategy_key)
        elif sv < 0:
            put_strats.append(strategy_key)

    near_notes = []
    if "5m" in ind_by_tf or "5m" in closed_by_tf:
        ind5 = ind_by_tf.get("5m") or compute_base_indicators(closed_by_tf["5m"])
        r7 = float(ind5["rsi7"][-1]) if not np.isnan(ind5["rsi7"][-1]) else 50.0
        r14 = float(ind5["rsi14"][-1]) if not np.isnan(ind5["rsi14"][-1]) else 50.0
        z30 = float(ind5["z30"][-1]) if not np.isnan(ind5["z30"][-1]) else 0.0
        if r7 <= 22.0 or r14 <= 28.0:
            near_notes.append(f"Перепроданість (RSI7={r7:.0f}, RSI14={r14:.0f})")
        elif r7 >= 78.0 or r14 >= 72.0:
            near_notes.append(f"Перекупленість (RSI7={r7:.0f}, RSI14={r14:.0f})")
        if abs(z30) >= 1.8:
            near_notes.append(f"Z-Score={z30:+.1f}")

    return {
        "call_strats": call_strats,
        "put_strats": put_strats,
        "near_notes": near_notes,
    }


def generate_early_sr_candidates(
    pair_name: str,
    frames: dict[str, pd.DataFrame],
    now,
    strategies_status: dict | None = None,
    sr_plan: dict | None = None,
    pair_enabled=None,
) -> list[dict]:
    """⚡ Ранній S/R-вхід на поточній свічці: лише при GO (<=0.45 ATR), запасі >=1.5 ATR, 2+ голосах і підтвердженні 1m або останніх 90с 5m."""
    if not sr_plan or not sr_plan.get("ok"):
        return []
    if sr_plan.get("readiness") != "GO":
        return []
    rec_dir = sr_plan.get("recommended_direction")
    if rec_dir not in ("CALL", "PUT"):
        return []
    dist_atr = sr_plan.get("best_dist_atr")
    room_atr = sr_plan.get("room_atr")
    if dist_atr is None or dist_atr > 0.45 or room_atr is None or room_atr < 1.5:
        return []

    now_ts = pd.Timestamp(now)
    if now_ts.tzinfo is not None:
        now_ts = now_ts.tz_convert("UTC").tz_localize(None)

    df5 = _normalize_frame(frames.get("5m"))
    if df5.empty or len(df5) < 201:
        return []

    bar_end_5m = df5.index[-1] + pd.Timedelta(minutes=5)
    secs_to_close = (bar_end_5m - now_ts).total_seconds()
    if secs_to_close < 0:
        return []  # поточної свічки немає (дані відстають) — ранній вхід неможливий
    late_candle_ok = secs_to_close <= 90

    df1 = _normalize_frame(frames.get("1m"))
    m1_ok = False
    if not df1.empty:
        closed1 = df1.loc[df1.index + pd.Timedelta(minutes=1) <= now_ts]
        if not closed1.empty:
            last1 = closed1.iloc[-1]
            m1_ok = (float(last1["close"]) > float(last1["open"])) if rec_dir == "CALL" else (float(last1["close"]) < float(last1["open"]))

    if not (late_candle_ok or m1_ok):
        return []

    status = strategies_status if strategies_status is not None else {}
    use_session = bool(status.get("session_filter", False))
    use_regime = bool(status.get("regime_filter", True))

    ind5 = compute_base_indicators(df5)
    df15 = _normalize_frame(frames.get("15m"))
    htf_ctx = htf_alignment(df5, df15 if not df15.empty else None, 5, 15)

    agreeing, opposing = [], []
    for strategy_key, meta in list(STRATEGIES_META.items()):
        if meta.get("tf") != "5m" or not status.get(strategy_key, False):
            continue
        if strategy_key in rev.PRESETS:
            continue
        if use_session and not session_allowed(strategy_key, now_ts):
            continue
        if pair_enabled is not None and not pair_enabled(pair_name, strategy_key):
            continue
        sig_series = evaluate_strategy_series(df5, strategy_key, ind=ind5, htf_ctx=htf_ctx, regime_filter=use_regime, pair_name=pair_name)
        sv = int(sig_series[-1]) if len(sig_series) else 0
        if sv > 0:
            (agreeing if rec_dir == "CALL" else opposing).append(strategy_key)
        elif sv < 0:
            (agreeing if rec_dir == "PUT" else opposing).append(strategy_key)

    is_strong_global = (sr_plan.get("recommended_scope") == "GLOBAL") and (int(sr_plan.get("best_touches") or 0) >= 5) and m1_ok
    min_votes = 1 if is_strong_global else 2
    if len(agreeing) < min_votes or opposing:
        return []

    primary_key = agreeing[0]
    meta = STRATEGIES_META.get(primary_key, {})
    last_close = float(ind5["c"][-1])
    atr_v = float(ind5["atr14"][-1]) if not np.isnan(ind5["atr14"][-1]) else float(sr_plan.get("atr_5m") or 0.0005)
    rsi_v = float(ind5["rsi14"][-1]) if not np.isnan(ind5["rsi14"][-1]) else 50.0
    adx_v = float(ind5["adx"][-1]) if not np.isnan(ind5["adx"][-1]) else 20.0
    chop_v = float(ind5["chop"][-1]) if not np.isnan(ind5["chop"][-1]) else 50.0
    vr_v = float(ind5["vol_ratio"][-1]) if not np.isnan(ind5["vol_ratio"][-1]) else 1.0

    return [{
        "pair": pair_name,
        "bar_id": f"{pair_name}|5m|{df5.index[-1]}",
        "strategy": primary_key,
        "strategy_title": meta.get("title", primary_key),
        "title": meta.get("title", primary_key),
        "category": meta.get("category", "CORE"),
        "signal": rec_dir,
        "tf": "5m",
        "tf_minutes": 5,
        "current_price": last_close,
        "atr": atr_v,
        "rsi": rsi_v,
        "adx": adx_v,
        "chop": chop_v,
        "vol_ratio": vr_v,
        "regime": meta.get("regime", "RANGE"),
        "priority": int(meta.get("priority", 90)) + 5,
        "weight": float(meta.get("weight", 1.1)),
        "bar_end": now_ts.to_pydatetime(),
        "confirmations": len(agreeing),
        "agreeing_strategies": agreeing,
        "opposing_strategies": [],
        "confluence_score": round(len(agreeing) + 0.5, 2),
        "suggested_exp": int(sr_plan.get("recommended_exp") or meta.get("exp") or 5),
        "exp_mode": "FIX",
        "early_sr": True,
        "sr_note": f"⚡ Ранній S/R вхід ({dist_atr:.2f} ATR · запас {room_atr:.1f} ATR)",
    }]
