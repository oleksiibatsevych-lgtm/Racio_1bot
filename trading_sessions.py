# -*- coding: utf-8 -*-
from datetime import datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

UTC = timezone.utc
KYIV = ZoneInfo("Europe/Kyiv")
LONDON = ZoneInfo("Europe/London")
NEW_YORK = ZoneInfo("America/New_York")

SUPPORTED_TIMEZONES = {
    "Europe/Kyiv": ("Київ", KYIV),
    "UTC": ("UTC", UTC),
    "Europe/London": ("Лондон", LONDON),
    "America/New_York": ("Нью-Йорк", NEW_YORK),
}

ALLOWED_SESSIONS = {
    "REV_RSI14": {"London", "Overlap", "Other"},
    "REV_BB3": {"NY", "Other"},
    "REV_RSI7": {"London", "NY", "Overlap", "Other"},
}

ACTIVE_FLOW = {"London", "Overlap", "NY"}
ALL_EXCEPT_DEAD = {"London", "Overlap", "NY", "Other"}
ANY_SESSION = {"London", "Overlap", "NY", "Asia", "Other"}

STRATEGY_SESSIONS = {
    "KC_RSI_5M": ALL_EXCEPT_DEAD,
    "STOCH_X_5M": ALL_EXCEPT_DEAD,
    "STOCH_EMA_SR_5M": ACTIVE_FLOW,
    "ALLIGATOR_5M": ACTIVE_FLOW,
    "ALLIGATOR_15M": ACTIVE_FLOW,
    "LW_SNIPER_5M": ACTIVE_FLOW,
    "LW_SNIPER_15M": ACTIVE_FLOW,
    "MA_STOCH_5M": ACTIVE_FLOW,
    "CORE_MR_5M": ALL_EXCEPT_DEAD,
    "CORE_MR_15M": ALL_EXCEPT_DEAD,
    "CORE_PB_5M": ACTIVE_FLOW,
    "CORE_PB_15M": ACTIVE_FLOW,
    "CLASSIC_FLAT_1M": ALL_EXCEPT_DEAD,
    "CLASSIC_TREND_5M": ALL_EXCEPT_DEAD,
    "CRSI_5M": ALL_EXCEPT_DEAD,
    "CRSI_1M": ACTIVE_FLOW,
    "VALUE_CH_5M": ALL_EXCEPT_DEAD,
    "VALUE_CH_1M": ACTIVE_FLOW,
    "OSC_CONS_5M": ALL_EXCEPT_DEAD,
    "OSC_CONS_3M": ACTIVE_FLOW,
    "BB_KC_REV_5M": ALL_EXCEPT_DEAD,
    "BB_KC_REV_15M": ALL_EXCEPT_DEAD,
    "PIVOT_REV_5M": ALL_EXCEPT_DEAD,
    "EXH_STRK_1M": ACTIVE_FLOW,
    "EXH_STRK_3M": ALL_EXCEPT_DEAD,
    "STARC_5M": ALL_EXCEPT_DEAD,
    "STARC_15M": ALL_EXCEPT_DEAD,
    "LINREG_5M": ALL_EXCEPT_DEAD,
    "HUBBA_5M": ALL_EXCEPT_DEAD,
    "MTF_PB_1M_15": ACTIVE_FLOW,
    "MTF_PB_3M_15": ACTIVE_FLOW,
    "MTF_PB_5M_60": ACTIVE_FLOW,
    "EMA_RIB_3M": ACTIVE_FLOW,
    "EMA_RIB_5M": ACTIVE_FLOW,
    "MACD_ADX_5M": ACTIVE_FLOW,
    "MACD_ADX_15M": ACTIVE_FLOW,
    "ST_MOM_3M": ACTIVE_FLOW,
    "ST_MOM_5M": ACTIVE_FLOW,
    "PSAR_EMA_5M": ACTIVE_FLOW,
    "PSAR_EMA_15M": ACTIVE_FLOW,
    "ICHI_TK_5M": ACTIVE_FLOW,
    "ICHI_TK_15M": ACTIVE_FLOW,
    "HA_EMA_5M": ACTIVE_FLOW,
    "TTM_SQZ_5M": ACTIVE_FLOW,
    "TTM_SQZ_15M": ACTIVE_FLOW,
    "ORB_LON_5M": {"London", "Overlap"},
    "ORB_NY_5M": {"Overlap", "NY"},
    "DONCH_BRK_5M": ACTIVE_FLOW,
    "JUDAS_LON_5M": {"London", "Other"},
    "DIV_RSI_5M": ALL_EXCEPT_DEAD,
    "DIV_RSI_15M": ALL_EXCEPT_DEAD,
    "DIV_MACD_5M": ALL_EXCEPT_DEAD,
    "DIV_MACD_15M": ALL_EXCEPT_DEAD,
    "AO_TWIN_5M": ALL_EXCEPT_DEAD,
    "AO_ZERO_3M": ACTIVE_FLOW,
    "CCI_WPR_5M": ALL_EXCEPT_DEAD,
    "CCI_WPR_3M": ACTIVE_FLOW,
    "DEM_BB_5M": ALL_EXCEPT_DEAD,
    "WT_CROSS_5M": ALL_EXCEPT_DEAD,
    "LIQ_SWP_3M": ACTIVE_FLOW,
    "LIQ_SWP_5M": ACTIVE_FLOW,
    "FVG_IMP_3M": ACTIVE_FLOW,
    "FVG_IMP_5M": ACTIVE_FLOW,
    "PA_PIN_BB_5M": ALL_EXCEPT_DEAD,
    "PA_ENG_SR_5M": ALL_EXCEPT_DEAD,
    "PA_FAKEY_5M": ACTIVE_FLOW,
    "PA_MHI_1M": ANY_SESSION,
    "PA_3LS_5M": ALL_EXCEPT_DEAD,
    "VL_ASIA_SWP_5M": {"London", "Overlap"},
    "VL_NY_SWP_5M": {"Overlap", "NY"},
    "VL_ORB_NY30_5M": {"Overlap", "NY"},
    "VL_ORB_LN30_5M": {"London", "Overlap"},
    "V2_CCI150_1M": ALL_EXCEPT_DEAD,
    "V2_CCI150_3M": ALL_EXCEPT_DEAD,
    "V2_CCI150_5M": ALL_EXCEPT_DEAD,
    "V2_CCI200_5M": ALL_EXCEPT_DEAD,
    "V2_CCI200_15M": ALL_EXCEPT_DEAD,
    "V2_WPR92_1M": ALL_EXCEPT_DEAD,
    "V2_WPR92_3M": ALL_EXCEPT_DEAD,
    "V2_WPR92_5M": ALL_EXCEPT_DEAD,
    "V2_WPR95_15M": ALL_EXCEPT_DEAD,
    "V2_SRSI_1M": ALL_EXCEPT_DEAD,
    "V2_SRSI_3M": ALL_EXCEPT_DEAD,
    "V2_SRSI_5M": ALL_EXCEPT_DEAD,
    "V2_SRSI_15M": ALL_EXCEPT_DEAD,
    "V2_BB25_R7_1M": ALL_EXCEPT_DEAD,
    "V2_BB25_R7_3M": ALL_EXCEPT_DEAD,
    "V2_BB25_R7_5M": ALL_EXCEPT_DEAD,
    "V2_BB25_R7_15M": ALL_EXCEPT_DEAD,
    "V2_MFI_BB_3M": ALL_EXCEPT_DEAD,
    "V2_MFI_BB_5M": ALL_EXCEPT_DEAD,
    "V2_MFI_BB_15M": ALL_EXCEPT_DEAD,
    "V2_RIBBON_3M": ACTIVE_FLOW,
    "V2_RIBBON_5M": ACTIVE_FLOW,
    "V2_RIBBON_15M": ACTIVE_FLOW,
    "V2_SUPTR_3M": ACTIVE_FLOW,
    "V2_SUPTR_5M": ACTIVE_FLOW,
    "V2_SUPTR_15M": ACTIVE_FLOW,
    "V2_DONMID_3M": ACTIVE_FLOW,
    "V2_DONMID_5M": ACTIVE_FLOW,
    "V2_DONMID_15M": ACTIVE_FLOW,
    "V2_MACD_PB_5M": ACTIVE_FLOW,
    "V2_MACD_PB_15M": ACTIVE_FLOW,
    "V2_EMA21_R45_3M": ACTIVE_FLOW,
    "V2_EMA21_R45_5M": ACTIVE_FLOW,
    "V2_EMA21_R45_15M": ACTIVE_FLOW,
    "V2_DI_CROSS_3M": ACTIVE_FLOW,
    "V2_DI_CROSS_5M": ACTIVE_FLOW,
    "V2_DI_CROSS_15M": ACTIVE_FLOW,
    "V2_KC_MID_3M": ACTIVE_FLOW,
    "V2_KC_MID_5M": ACTIVE_FLOW,
    "V2_KC_MID_15M": ACTIVE_FLOW,
    "V2_PIN_BB_1M": ALL_EXCEPT_DEAD,
    "V2_PIN_BB_3M": ALL_EXCEPT_DEAD,
    "V2_PIN_BB_5M": ALL_EXCEPT_DEAD,
    "V2_PIN_BB_15M": ALL_EXCEPT_DEAD,
    "V2_ENG3_1M": ALL_EXCEPT_DEAD,
    "V2_ENG3_3M": ALL_EXCEPT_DEAD,
    "V2_ENG3_5M": ALL_EXCEPT_DEAD,
    "V2_ENG3_15M": ALL_EXCEPT_DEAD,
    "V2_IB_BRK_3M": ACTIVE_FLOW,
    "V2_IB_BRK_5M": ACTIVE_FLOW,
    "V2_IB_BRK_15M": ACTIVE_FLOW,
    "V2_EXH3_1M": ALL_EXCEPT_DEAD,
    "V2_EXH3_3M": ALL_EXCEPT_DEAD,
    "V2_EXH3_5M": ALL_EXCEPT_DEAD,
    "V2_EXH3_15M": ALL_EXCEPT_DEAD,
    "V2_PIERCE_5M": ALL_EXCEPT_DEAD,
    "V2_PIERCE_15M": ALL_EXCEPT_DEAD,
    "V2_TWEEZ_3M": ALL_EXCEPT_DEAD,
    "V2_TWEEZ_5M": ALL_EXCEPT_DEAD,
    "V2_TWEEZ_15M": ALL_EXCEPT_DEAD,
    "V2_SQZ_REL_3M": ACTIVE_FLOW,
    "V2_SQZ_REL_5M": ACTIVE_FLOW,
    "V2_SQZ_REL_15M": ACTIVE_FLOW,
    "V2_FAKE20_1M": ACTIVE_FLOW,
    "V2_FAKE20_3M": ACTIVE_FLOW,
    "V2_FAKE20_5M": ACTIVE_FLOW,
    "V2_FAKE20_15M": ACTIVE_FLOW,
    "V2_ATRCMP_3M": ACTIVE_FLOW,
    "V2_ATRCMP_5M": ACTIVE_FLOW,
    "V2_ATRCMP_15M": ACTIVE_FLOW,
    "V2_NR5_3M": ACTIVE_FLOW,
    "V2_NR5_5M": ACTIVE_FLOW,
    "V2_NR5_15M": ACTIVE_FLOW,
    "V2_ROC_EMA_1M": ACTIVE_FLOW,
    "V2_ROC_EMA_3M": ACTIVE_FLOW,
    "V2_ROC_EMA_5M": ACTIVE_FLOW,
    "V2_ROC_EMA_15M": ACTIVE_FLOW,
    "V2_CHOP_BRK_3M": ACTIVE_FLOW,
    "V2_CHOP_BRK_5M": ACTIVE_FLOW,
    "V2_CHOP_BRK_15M": ACTIVE_FLOW,
    "V2_RDIV10_3M": ALL_EXCEPT_DEAD,
    "V2_RDIV10_5M": ALL_EXCEPT_DEAD,
    "V2_RDIV10_15M": ALL_EXCEPT_DEAD,
    "V2_MACDDIV_3M": ALL_EXCEPT_DEAD,
    "V2_MACDDIV_5M": ALL_EXCEPT_DEAD,
    "V2_MACDDIV_15M": ALL_EXCEPT_DEAD,
    "V2_STDIV_3M": ALL_EXCEPT_DEAD,
    "V2_STDIV_5M": ALL_EXCEPT_DEAD,
    "V2_STDIV_15M": ALL_EXCEPT_DEAD,
    "V2_CCIDIV_3M": ALL_EXCEPT_DEAD,
    "V2_CCIDIV_5M": ALL_EXCEPT_DEAD,
    "V2_CCIDIV_15M": ALL_EXCEPT_DEAD,
    "V2_TRIPLE_1M": ALL_EXCEPT_DEAD,
    "V2_TRIPLE_3M": ALL_EXCEPT_DEAD,
    "V2_TRIPLE_5M": ALL_EXCEPT_DEAD,
    "V2_TRIPLE_15M": ALL_EXCEPT_DEAD,
    "V2_ZR9_1M": ALL_EXCEPT_DEAD,
    "V2_ZR9_3M": ALL_EXCEPT_DEAD,
    "V2_ZR9_5M": ALL_EXCEPT_DEAD,
    "V2_ZR9_15M": ALL_EXCEPT_DEAD,
}


def utc_datetime(value):
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def get_tz_info(tz_name: str = "Europe/Kyiv"):
    return SUPPORTED_TIMEZONES.get(tz_name, ("Київ", KYIV))


def london_time(value):
    return utc_datetime(value).astimezone(LONDON)


def ny_time(value):
    return utc_datetime(value).astimezone(NEW_YORK)


def session_name(value):
    value = utc_datetime(value)
    london = 8 <= value.astimezone(LONDON).hour < 16
    ny = 8 <= value.astimezone(NEW_YORK).hour < 16
    if london and ny:
        return "Overlap"
    if london:
        return "London"
    if ny:
        return "NY"
    return "Asia" if value.hour < 7 else "Other"


def is_killzone(value):
    return session_name(value) in ACTIVE_FLOW


def session_allowed(preset, value):
    if preset in ALLOWED_SESSIONS:
        return session_name(value) in ALLOWED_SESSIONS[preset]
    if preset in STRATEGY_SESSIONS:
        return session_name(value) in STRATEGY_SESSIONS[preset]
    if str(preset).startswith(("MR_", "DV_", "PA_", "QN_HURST", "QN_ENTROPY", "QN_SKEW", "QN_KURT", "QN_MULT")):
        return session_name(value) in ALL_EXCEPT_DEAD
    return session_name(value) in ACTIVE_FLOW


def next_daily_report(now):
    local = utc_datetime(now).astimezone(KYIV)
    day = local.date() + timedelta(days=local.time() >= time(21))
    return datetime.combine(day, time(21), KYIV).astimezone(UTC)


def period_start(period, now):
    now = utc_datetime(now)
    if period == "today":
        return datetime.combine(now.astimezone(KYIV).date(), time(), KYIV).astimezone(UTC).replace(tzinfo=None)
    if period in ("7", "30"):
        return (now - timedelta(days=int(period))).replace(tzinfo=None)
    if period == "all":
        return None
    raise ValueError("Unknown statistics period")
