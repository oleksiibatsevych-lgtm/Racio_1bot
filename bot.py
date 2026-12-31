# -*- coding: utf-8 -*-
import csv
import html
import io
import json
import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
from pathlib import Path

from dotenv import load_dotenv
import pandas as pd
import requests
import yfinance as yf
from telegram import Bot, InlineKeyboardButton, InlineKeyboardMarkup, KeyboardButton, ReplyKeyboardMarkup, Update
from telegram.ext import CallbackQueryHandler, CommandHandler, DispatcherHandlerStop, Filters, MessageHandler, TypeHandler, Updater

load_dotenv()
import database
import db_reset
from bot_presets import SETTINGS_PRESETS, compute_backtest_metadata, detect_preset
import manual_queue
import sr_levels
import chart_generator
import channels_patterns as cp
import v20_features as v20
import journal_manager
import tick_candles
from ai_advisor import ai_advisor_instance
from calendar_filter import get_upcoming_news, is_high_impact_news_time
from config import (
    ALLOW_OPEN_ADMIN,
    ALLOWED_CHAT_IDS,
    ANTI_TILT_MAX_STREAK,
    ANTI_TILT_PAUSE_MIN,
    AUTO_DISABLE_WR_THRESHOLD,
    BIQUOTE_ENABLED,
    CONFLUENCE_MODE,
    CONFLUENCE_THRESHOLD,
    DEFAULT_TIMEZONE,
    DISABLE_FINNHUB_CANDLES,
    EARLY_SR_ENABLED,
    EXPIRY_MODE,
    FINNHUB_API_KEY,
    FINNHUB_TOKEN,
    LAB_DAYS,
    LAB_SOURCE,
    MAX_ACTIVE_PER_CURRENCY,
    MAX_FAVORABLE_SLIP_ATR,
    META_FILTER_ENABLED,
    MIN_CONFIDENCE_PCT,
    NEWS_BLACKOUT_MINS,
    PAIRS_MAP,
    PAYOUT,
    PRUNE_MIN_TRADES,
    PRUNE_WR_THRESHOLD,
    SR_BOOST_ATR,
    SR_LIVE_FILTER_ENABLED,
    SR_REQUIRE_NEAR,
    SR_VETO_ATR,
    YAHOO_PAIRS_MAP,
    normalize_pair_name,
)
from finnhub_ws import get_data_through, get_live_price, get_live_quote, get_price_at, start_finnhub_ws, stop_finnhub_ws
from market_data import fetch_biquote_ohlc, fetch_biquote_quote
from meta_filter import MetaFilter
from quality_gate import AntiTiltGuard, SegmentFilter, SignalGate
from reversion_engine import ReversionGuard
from strategy_engine import (
    ALL_STRATEGY_KEYS,
    CONFLUENCE_MODES,
    EXPIRY_MODES,
    GLOBAL_FILTERS,
    STRATEGIES_META,
    STRATEGY_CATEGORIES,
    delete_strategies_permanently,
    diagnose_pair_market,
    generate_early_sr_candidates,
    generate_all_candidates as generate_candidates,
    calculate_dynamic_expiration,
    get_strategy_expiration,
    is_known_strategy,
    load_all_strategy_config,
    load_deleted_strategies,
    preview_pair_signals,
    resolve_confluence,
    restore_all_deleted_strategies,
)
from telegram_views import (
    PERIODS,
    active_text,
    auto_disabled_text,
    compute_signal_confidence,
    format_wr_tag,
    history_text,
    localized_session_name,
    pair_radar_text,
    radar_screener_text,
    settlement_text,
    signal_card,
    stats_matrix_text,
    stats_text,
    strategy_ranks_text,
    strategy_stat_text,
    time_stats_text,
    preset_stats_text, shadow_stats_text,
    wr_line,
)
from trading_sessions import SUPPORTED_TIMEZONES, next_daily_report, period_start, session_allowed, session_name, utc_datetime

logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", level=logging.INFO)
logger = logging.getLogger(__name__)
ADMIN_IDS = {int(v.strip()) for v in os.environ.get("ADMIN_IDS", "").split(",") if v.strip().lstrip("-").isdigit()}
STRATEGIES_CONFIG_FILE = Path(__file__).with_name("strategies_config.json")
_CFG_LOCK = threading.RLock()
strategies_status = load_all_strategy_config(STRATEGIES_CONFIG_FILE)
AUTO_SCAN_CHATS = set()
_PAIR_LOSS_STREAK = {}
_PAIR_COOLDOWN_UNTIL = {}
_LAST_SENT = {}
signal_queue = manual_queue.ManualQueue()

# Кнопки "увімк/вимк" у Telegram: ключ -> (назва, значення за замовчуванням)
TOGGLES = {
    "early_sr": ("⚡ Ранній S/R-вхід", EARLY_SR_ENABLED),
    "sr_filter": ("📐 S/R-фільтр біля рівнів", SR_LIVE_FILTER_ENABLED),
    "meta_ml": ("🧠 Meta-ML фільтр", META_FILTER_ENABLED),
    "anti_tilt": ("🛑 Anti-Tilt (пауза автоскану)", True),
    "news_filter": ("📰 Пауза під час новин", True),
    "approved_only": ("✅ Лише перевірені пара+стратегія", False),
}

BT_DELAYS = ("5", "15", "30", "45", "60")  # секунд від закриття свічки до відкриття угоди вручну
FULL_BACKTEST_TIMEOUT_SEC = 12 * 3600
BT_TIERS = ("v24", "med", "lb50", "oos57")
BT_TIER_SHORT = {"v24": "WR≥50%", "med": "WR≥55%", "lb50": "LB≥50%", "oos57": "OOS≥57%"}


def _pair_strategies_header(pair: str) -> str:
    info = _approved_info()
    rt = _get_runtime_settings()
    app = sorted(k for p, k in info["items"] if p == pair)
    mode = "УВІМК" if rt.get("approved_only") else "ВИМК"
    if app:
        names = ", ".join(app[:6]) + (f" (+{len(app) - 6})" if len(app) > 6 else "")
        note = f"\n✅ Перевірено бектестом ({len(app)}): <code>{html.escape(names)}</code>"
    else:
        note = "\n⚠️ Перевірених бектестом зв'язок для цієї пари немає."
    return f"🎯 Стратегії для <b>{html.escape(pair)}</b>{note}\n<i>Режим «Лише перевірені»: {mode}</i>"


def _approved_info() -> dict:
    """Список пар "пара + стратегія", що пройшли повний бектест на нових даних."""
    try:
        raw = database.get_all_bot_settings().get("approved_segments")
        data = json.loads(raw) if raw else {}
        return {
            "items": {(str(p), str(k)) for p, k in data.get("items", [])},
            "created": str(data.get("created") or ""),
            "best_expiry": dict(data.get("best_expiry") or {}),
            "best_exp_min": dict(data.get("best_exp_min") or {}),
        }
    except Exception:
        return {"items": set(), "created": "", "best_expiry": {}, "best_exp_min": {}}


_PAIR_MANUAL_PAUSED: set[str] | None = None


def _load_manual_paused_pairs() -> set[str]:
    global _PAIR_MANUAL_PAUSED
    if _PAIR_MANUAL_PAUSED is not None:
        return _PAIR_MANUAL_PAUSED
    try:
        raw = database.get_bot_setting("manual_paused_pairs") or "[]"
        data = json.loads(raw)
        _PAIR_MANUAL_PAUSED = {normalize_pair_name(x) for x in data if isinstance(x, str)} if isinstance(data, list) else set()
    except Exception:
        _PAIR_MANUAL_PAUSED = set()
    return _PAIR_MANUAL_PAUSED


def _set_pair_manual_pause(pair_name: str, paused: bool):
    key = normalize_pair_name(pair_name)
    with _CFG_LOCK:
        s = _load_manual_paused_pairs()
        if paused:
            s.add(key)
        else:
            s.discard(key)
            _PAIR_LOSS_STREAK[key] = 0
        _PAIR_COOLDOWN_UNTIL.pop(key, None)
        snap = sorted(s)
    database.set_bot_setting("manual_paused_pairs", json.dumps(snap, ensure_ascii=False))


def _is_pair_cooled_down(pair_name: str):
    key = normalize_pair_name(pair_name)
    with _CFG_LOCK:
        if key in _load_manual_paused_pairs():
            return True, 0
    until = _PAIR_COOLDOWN_UNTIL.get(key)
    if not until:
        return False, 0
    rem = (until - get_utc_now()).total_seconds()
    if rem > 0:
        return True, max(1, int((rem + 59) // 60))
    _PAIR_COOLDOWN_UNTIL.pop(key, None)
    return False, 0


_HS_STATE_CACHE = None
_HS_COMBOS_CACHE = None
_HS_COMBOS_TS = 0.0
_CACHE_TTL_60 = 60.0


def _get_high_streak_combos() -> set:
    global _HS_COMBOS_CACHE
    with _CFG_LOCK:
        if _HS_COMBOS_CACHE is not None:
            return _HS_COMBOS_CACHE
    combos = set()
    try:
        raw = database.get_all_bot_settings().get("approved_segments")
        if raw:
            data = json.loads(raw)
            hs = data.get("high_streak_combos")
            if isinstance(hs, list):
                combos = {str(x) for x in hs}
    except Exception:
        logger.debug("ignored exception", exc_info=True)
    if not combos:
        try:
            wl_path = Path(__file__).resolve().parent / "live_v26_whitelist.json"
            if wl_path.exists():
                wl = json.loads(wl_path.read_text(encoding="utf-8"))
                combos = {str(x) for x in (wl.get("high_streak_combos") or [])}
        except Exception:
            logger.debug("ignored exception", exc_info=True)
    with _CFG_LOCK:
        _HS_COMBOS_CACHE = combos
    return combos


def _load_hs_state() -> dict:
    global _HS_STATE_CACHE
    if _HS_STATE_CACHE is not None:
        return _HS_STATE_CACHE
    state = {"streaks": {}, "until": {}, "reasons": {}}
    try:
        raw = database.get_bot_setting("high_streak_cooldown_state")
        if raw:
            loaded = json.loads(raw)
            if isinstance(loaded, dict):
                state["streaks"] = dict(loaded.get("streaks") or {})
                state["until"] = dict(loaded.get("until") or {})
                state["reasons"] = dict(loaded.get("reasons") or {})
    except Exception:
        logger.debug("ignored exception", exc_info=True)
    _HS_STATE_CACHE = state
    return state


def _save_hs_state(state: dict):
    global _HS_STATE_CACHE
    _HS_STATE_CACHE = state
    try:
        database.set_bot_setting("high_streak_cooldown_state", json.dumps(state, ensure_ascii=False))
    except Exception:
        logger.debug("ignored exception", exc_info=True)


def _next_local_midnight_ts() -> float:
    try:
        from zoneinfo import ZoneInfo
        from config import DEFAULT_TIMEZONE
        tz = ZoneInfo(DEFAULT_TIMEZONE)
        now_local = datetime.now(tz)
        tomorrow = (now_local + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
        return tomorrow.timestamp()
    except Exception:
        now_utc = get_utc_now()
        tomorrow = (now_utc + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
        return tomorrow.replace(tzinfo=timezone.utc).timestamp()


def _is_high_streak_cooled_down(pair_name: str, strategy_key: str):
    key = f"{normalize_pair_name(pair_name)}|{strategy_key}"
    if key not in _get_high_streak_combos():
        return False, 0, ""
    now_ts = time.time()
    with _CFG_LOCK:
        st = _load_hs_state()
        until = float(st["until"].get(key) or 0)
        if not until:
            return False, 0, ""
        rem = until - now_ts
        if rem > 0:
            reason = str(st["reasons"].get(key) or "1h")
            return True, max(1, int((rem + 59) // 60)), reason
        # Pause expired; keep streak==2 so next consecutive LOSS escalates to 3 (end of day).
        st["until"].pop(key, None)
        st["reasons"].pop(key, None)
        _save_hs_state(st)
        return False, 0, ""


def _record_high_streak_outcome(pair_name: str, strategy_key: str, result: str, chat_id=None):
    if not strategy_key:
        return
    pair_norm = normalize_pair_name(pair_name)
    key = f"{pair_norm}|{strategy_key}"
    if key not in _get_high_streak_combos():
        return
    action = None
    with _CFG_LOCK:
        st = _load_hs_state()
        if result == "WIN":
            if st["streaks"].get(key) or st["until"].get(key):
                st["streaks"][key] = 0
                st["until"].pop(key, None)
                st["reasons"].pop(key, None)
                _save_hs_state(st)
            return
        if result == "LOSS":
            streak = int(st["streaks"].get(key) or 0) + 1
            if streak >= 3:
                st["streaks"][key] = 0
                st["until"][key] = _next_local_midnight_ts()
                st["reasons"][key] = "eod"
                action = ("eod", streak)
            elif streak == 2:
                st["streaks"][key] = 2
                st["until"][key] = time.time() + 3600
                st["reasons"][key] = "1h"
                action = ("1h", streak)
            else:
                st["streaks"][key] = streak
            _save_hs_state(st)
    if action and chat_id and bot is not None:
        kind, streak_n = action
        try:
            if kind == "eod":
                txt = (
                    f"🛑 <b>Автостоп {html.escape(pair_norm)} · {html.escape(strategy_key)}</b> "
                    f"(стрік&gt;7): {streak_n} LOSS поспіль → вимкнено до кінця доби."
                )
            else:
                txt = (
                    f"⏸ <b>Автопауза {html.escape(pair_norm)} · {html.escape(strategy_key)}</b> "
                    f"(стрік&gt;7): {streak_n} LOSS поспіль → вимкнено на 1 годину."
                )
            bot.send_message(chat_id=chat_id, text=txt, parse_mode="HTML")
        except Exception:
            logger.debug("ignored exception", exc_info=True)


_CONF_WEIGHTS_CACHE = None
_CONF_WEIGHTS_TS = 0.0


def _get_pair_confluence_weights(pair_name: str) -> dict:
    global _CONF_WEIGHTS_CACHE
    with _CFG_LOCK:
        if _CONF_WEIGHTS_CACHE is None:
            cw = {}
            try:
                raw = database.get_all_bot_settings().get("approved_segments")
                if raw:
                    data = json.loads(raw)
                    if isinstance(data.get("confluence_weights"), dict):
                        cw = {str(k): float(v) for k, v in data["confluence_weights"].items()}
            except Exception:
                logger.debug("ignored exception", exc_info=True)
            if not cw:
                try:
                    wl_path = Path(__file__).resolve().parent / "live_v26_whitelist.json"
                    if wl_path.exists():
                        wl = json.loads(wl_path.read_text(encoding="utf-8"))
                        if isinstance(wl.get("confluence_weights"), dict):
                            cw = {str(k): float(v) for k, v in wl["confluence_weights"].items()}
                except Exception:
                    logger.debug("ignored exception", exc_info=True)
            _CONF_WEIGHTS_CACHE = cw
        cw_all = _CONF_WEIGHTS_CACHE
    prefix = f"{normalize_pair_name(pair_name)}|"
    return {k[len(prefix):]: v for k, v in cw_all.items() if k.startswith(prefix)}


def _today_stats_line(chat_id) -> str:
    try:
        rows = database.get_chat_signals(chat_id, since=period_start("today", get_utc_now()))
        dec = [r for r in (rows or []) if r.get("status") == "CLOSED" and r.get("result") in ("WIN", "LOSS")]
        if not dec:
            return "ще немає закритих угод сьогодні"
        w = sum(1 for r in dec if r["result"] == "WIN")
        l = len(dec) - w
        return f"{w} WIN / {l} LOSS ({w / len(dec) * 100:.0f}% WR)"
    except Exception:
        return "невідомо"


def _pair_stats_line(chat_id, pair_name: str) -> str:
    try:
        key = normalize_pair_name(pair_name)
        rows = database.get_chat_signals(chat_id, since=period_start("all", get_utc_now()))
        dec = [
            r for r in (rows or [])
            if r.get("status") == "CLOSED" and r.get("result") in ("WIN", "LOSS")
            and normalize_pair_name(r.get("ticker") or "") == key
        ]
        if not dec:
            return "немає закритих угод"
        w = sum(1 for r in dec if r["result"] == "WIN")
        l = len(dec) - w
        return f"{w / len(dec) * 100:.1f}% WR ({w}✅ / {l}❌ · {len(dec)} угод)"
    except Exception:
        return "невідомо"


def _record_pair_outcome(pair_name: str, result: str, chat_id=None):
    key = normalize_pair_name(pair_name)
    rt = _get_runtime_settings()
    limit = int(rt.get("loss_cooldown_limit", 2))
    triggered_streak = 0
    with _CFG_LOCK:
        if result == "WIN":
            _PAIR_LOSS_STREAK[key] = 0
            return
        if result == "LOSS":
            if key in _load_manual_paused_pairs():
                return
            streak = int(_PAIR_LOSS_STREAK.get(key, 0)) + 1
            _PAIR_LOSS_STREAK[key] = streak
            if limit > 0 and streak >= limit:
                _PAIR_LOSS_STREAK[key] = 0
                triggered_streak = streak
    if triggered_streak and chat_id and bot is not None:
        try:
            pstat = _pair_stats_line(chat_id, key)
            kb = InlineKeyboardMarkup([[
                InlineKeyboardButton(f"⏸ Поставити паузу {key}", callback_data=f"pair_pause|{key}"),
                InlineKeyboardButton("▶️ Залишити ON", callback_data=f"pair_resume|{key}"),
            ]])
            bot.send_message(
                chat_id=chat_id,
                text=(
                    f"⚠️ <b>Серія невдач по <code>{html.escape(key)}</code>:</b> {triggered_streak} LOSS поспіль.\n"
                    f"📊 Статистика пари: <b>{html.escape(pstat)}</b>\n"
                    f"Авто-пауза вимкнена — поставити пару на ручну паузу?"
                ),
                parse_mode="HTML",
                reply_markup=kb,
            )
        except Exception:
            logger.debug("ignored exception", exc_info=True)
        if rt.get("ai_mode", "on") != "off" and (ai_advisor_instance.api_key or ai_advisor_instance.openrouter_key):
            def _send_tilt_coach():
                try:
                    msg = ai_advisor_instance.anti_tilt_coach(key, triggered_streak, _today_stats_line(chat_id))
                    bot.send_message(chat_id=chat_id, text=f"🧠 <b>Порада коуча:</b> {html.escape(msg)}", parse_mode="HTML")
                except Exception:
                    logger.debug("ignored exception", exc_info=True)
            threading.Thread(target=_send_tilt_coach, daemon=True).start()


_detect_preset = detect_preset


_RT_SETTINGS_CACHE = None
_RT_SETTINGS_TS = 0.0
_RT_SETTINGS_TTL = 20.0


def _invalidate_rt_cache():
    global _RT_SETTINGS_CACHE, _RT_SETTINGS_TS
    with _CFG_LOCK:
        _RT_SETTINGS_CACHE = None
        _RT_SETTINGS_TS = 0.0


# Auto-invalidate runtime settings cache on every DB setting write
_orig_set_bot_setting = database.set_bot_setting


def _cached_set_bot_setting(key, value):
    res = _orig_set_bot_setting(key, value)
    _invalidate_rt_cache()
    return res


database.set_bot_setting = _cached_set_bot_setting


def _get_runtime_settings():
    global _RT_SETTINGS_CACHE, _RT_SETTINGS_TS
    now_ts = time.monotonic()
    with _CFG_LOCK:
        if _RT_SETTINGS_CACHE is not None and (now_ts - _RT_SETTINGS_TS) < _RT_SETTINGS_TTL:
            return dict(_RT_SETTINGS_CACHE)
    defaults = {
        "wr_threshold": float(AUTO_DISABLE_WR_THRESHOLD),
        "prune_threshold": float(PRUNE_WR_THRESHOLD),
        "prune_min_trades": int(PRUNE_MIN_TRADES),
        "bt_source": str(LAB_SOURCE),
        "bt_days": int(LAB_DAYS),
        "confluence_threshold": float(CONFLUENCE_THRESHOLD),
        "conflict_mode": str(CONFLUENCE_MODE),
        "expiry_mode": str(EXPIRY_MODE),
        "news_blackout_mins": int(NEWS_BLACKOUT_MINS),
        "payout": float(PAYOUT),
        "timezone": str(DEFAULT_TIMEZONE),
        "min_confidence": int(MIN_CONFIDENCE_PCT),
        "sr_require_near": bool(SR_REQUIRE_NEAR),
        "autoscan_schedule": "day_window",
        "autoscan_offset_sec": 1,
        "loss_cooldown_limit": 2,
        "loss_cooldown_mins": 30,
        "ai_mode": "on",
        "queue_wait": 5,
        "bt_delay": 15,
        "bt_tier": "v24",
        "bt_wf_mode": True,
        "bt_mtf_cp": True,
    }
    defaults.update({key: default for key, (_, default) in TOGGLES.items()})
    try:
        raw = database.get_all_bot_settings()
        if not isinstance(raw, dict):
            return defaults
        if "wr_threshold" in raw:
            defaults["wr_threshold"] = float(raw["wr_threshold"])
        if "prune_threshold" in raw:
            defaults["prune_threshold"] = float(raw["prune_threshold"])
        if "prune_min_trades" in raw:
            defaults["prune_min_trades"] = int(float(raw["prune_min_trades"]))
        if raw.get("bt_source") in ("yahoo", "dukascopy"):
            defaults["bt_source"] = raw["bt_source"]
        if "bt_days" in raw:
            defaults["bt_days"] = int(float(raw["bt_days"]))
        if raw.get("bt_tier") == "top5":
            defaults["bt_tier"] = "lb50"
        elif raw.get("bt_tier") in BT_TIERS:
            defaults["bt_tier"] = raw["bt_tier"]
        if "bt_wf_mode" in raw:
            defaults["bt_wf_mode"] = raw["bt_wf_mode"] == "1"
        if "bt_mtf_cp" in raw:
            defaults["bt_mtf_cp"] = raw["bt_mtf_cp"] == "1"
        if "confluence_threshold" in raw:
            defaults["confluence_threshold"] = float(raw["confluence_threshold"])
        if raw.get("conflict_mode") in CONFLUENCE_MODES:
            defaults["conflict_mode"] = raw["conflict_mode"]
        if raw.get("expiry_mode") in EXPIRY_MODES:
            defaults["expiry_mode"] = raw["expiry_mode"]
        if "news_blackout_mins" in raw:
            defaults["news_blackout_mins"] = int(float(raw["news_blackout_mins"]))
        if "payout" in raw:
            defaults["payout"] = float(raw["payout"])
        if raw.get("timezone") in SUPPORTED_TIMEZONES:
            defaults["timezone"] = raw["timezone"]
        if "min_confidence" in raw:
            defaults["min_confidence"] = max(0, min(90, int(float(raw["min_confidence"]))))
        if "sr_require_near" in raw:
            defaults["sr_require_near"] = str(raw["sr_require_near"]).lower() in ("1", "true", "yes")
        if raw.get("autoscan_schedule") in ("day_window", "24_5", "active_sessions"):
            defaults["autoscan_schedule"] = raw["autoscan_schedule"]
        if str(raw.get("autoscan_offset_sec")) in ("1", "3", "5"):
            defaults["autoscan_offset_sec"] = int(raw["autoscan_offset_sec"])
        if "loss_cooldown_limit" in raw:
            defaults["loss_cooldown_limit"] = max(0, min(5, int(float(raw["loss_cooldown_limit"]))))
        if "loss_cooldown_mins" in raw:
            defaults["loss_cooldown_mins"] = max(5, min(180, int(float(raw["loss_cooldown_mins"]))))
        if raw.get("ai_mode") in ("on", "antitilt", "off"):
            defaults["ai_mode"] = raw["ai_mode"]
        for key in TOGGLES:
            if key in raw:
                defaults[key] = str(raw[key]).lower() in ("1", "true", "yes")
        if str(raw.get("queue_wait")) in ("0", "5", "15"):
            defaults["queue_wait"] = int(raw["queue_wait"])
        if str(raw.get("bt_delay")) in BT_DELAYS:
            defaults["bt_delay"] = int(raw["bt_delay"])
    except Exception:
        logger.debug("ignored exception", exc_info=True)
    with _CFG_LOCK:
        _RT_SETTINGS_CACHE = dict(defaults)
        _RT_SETTINGS_TS = time.monotonic()
    return defaults


signal_gate = SignalGate(max_ccy_exposure=MAX_ACTIVE_PER_CURRENCY)
reversion_guard = ReversionGuard()
segment_filter = SegmentFilter(database, break_even=0.50, min_trades=40)
anti_tilt = AntiTiltGuard(ANTI_TILT_MAX_STREAK, ANTI_TILT_PAUSE_MIN)
meta_filter = MetaFilter(database.get_closed_signals_for_ml)
bot = None
_LAB_LOCK = threading.Lock()
_LAB_RUNNING = False

_DATA_LOCK = threading.Lock()
_FINNHUB_CANDLE_DISABLED_UNTIL = 0.0
_YAHOO_CACHE = {}
_MERGED_1M_CACHE = {}
_YF_TTL_BY_INTERVAL = {"1m": 45, "5m": 120, "15m": 600, "60m": 1800, "1h": 1800}


def _tfs_15m():
    return tuple(k for k, m in STRATEGIES_META.items() if m["tf"] == "15m" or m.get("htf") == 15)


def _tfs_60m():
    return tuple(k for k, m in STRATEGIES_META.items() if m.get("htf") == 60)


def is_allowed(user_id, chat_id=None):
    """Якщо задано ADMIN_IDS або ALLOWED_CHAT_IDS — бот працює лише для них."""
    if not ADMIN_IDS and not ALLOWED_CHAT_IDS:
        return bool(ALLOW_OPEN_ADMIN)
    return user_id in ADMIN_IDS or user_id in ALLOWED_CHAT_IDS or chat_id in ALLOWED_CHAT_IDS


def access_gate(update, context):
    uid = getattr(update.effective_user, "id", None)
    chat = update.effective_chat
    if is_allowed(uid, getattr(chat, "id", None)):
        return
    try:
        if update.callback_query is not None:
            update.callback_query.answer("⛔ Приватний бот.", show_alert=True)
        elif update.effective_message is not None and getattr(chat, "type", "") == "private":
            update.effective_message.reply_text(f"⛔ Приватний бот. Ваш ID: {uid}")
    except Exception:
        logger.debug("ignored exception", exc_info=True)
    raise DispatcherHandlerStop()


def require_admin(update):
    uid = getattr(getattr(update, "effective_user", None), "id", None)
    if (ADMIN_IDS and uid in ADMIN_IDS) or (not ADMIN_IDS and ALLOW_OPEN_ADMIN):
        return True
    cq = getattr(update, "callback_query", None)
    if cq is not None and getattr(cq, "data", None):
        try:
            cq.answer("⛔ Ця дія доступна лише адміністратору.", show_alert=True)
        except Exception:
            logger.debug("ignored exception", exc_info=True)
    elif getattr(update, "effective_message", None):
        update.effective_message.reply_text("⛔ Ця дія доступна лише адміністратору.")
    return False


def save_strategies_config(cfg):
    with _CFG_LOCK:
        tmp = STRATEGIES_CONFIG_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, STRATEGIES_CONFIG_FILE)
        _persist_strategies_status(cfg)


def _persist_strategies_status(cfg):
    """Копія галочок у БД: файл конфігурації губиться при передеплої."""
    database.set_bot_setting("strategies_status", json.dumps({k: bool(v) for k, v in cfg.items()}))


def _restore_strategies_status():
    try:
        saved = json.loads(database.get_bot_setting("strategies_status") or "{}")
        strategies_status.update({k: v for k, v in saved.items() if k in strategies_status and isinstance(v, bool)})
    except Exception:
        logger.warning("Не вдалося відновити галочки стратегій із БД", exc_info=True)


def _migrate_auto_disable_48():
    """Одноразово (атомарно): ставить поріг 48% і повертає вимкнене за старим, суворішим порогом."""
    if database.get_bot_setting("auto_disable_48_applied") == "1":
        return
    approved = _approved_info()["items"]
    approved_keys = {k for _p, k in approved}
    lifted = database.migrate_auto_disable_threshold(AUTO_DISABLE_WR_THRESHOLD, approved_pairs=approved or None)
    if lifted is None:
        return  # транзакцію відкочено — повторимо при наступному запуску
    changed = False
    with _CFG_LOCK:
        for scope, _pair, key in lifted:
            if scope == "GLOBAL" and key in strategies_status and (not approved or key in approved_keys):
                strategies_status[key] = True
                changed = True
        cfg_snap = dict(strategies_status) if changed else None
    if cfg_snap is not None:
        save_strategies_config(cfg_snap)
    database.set_bot_setting("wr_threshold", f"{AUTO_DISABLE_WR_THRESHOLD:.2f}")
    database.set_bot_setting("auto_disable_48_applied", "1")
    logger.info("Авто-вимкнення 48%%: знято %d старих блокувань", len(lifted))


def _safe_edit(query, text, parse_mode=None, reply_markup=None):
    msg = getattr(query, "message", None)
    if msg is not None and (getattr(msg, "photo", None) or getattr(msg, "document", None) or getattr(msg, "video", None)):
        bot.send_message(chat_id=msg.chat_id, text=text, parse_mode=parse_mode, reply_markup=reply_markup)
        return
    try:
        query.edit_message_text(text=text, parse_mode=parse_mode, reply_markup=reply_markup)
    except Exception as e:
        low = str(e).lower()
        if "not modified" in low:
            return
        if "no text in the message" in low and msg is not None:
            bot.send_message(chat_id=msg.chat_id, text=text, parse_mode=parse_mode, reply_markup=reply_markup)
            return
        raise


def get_utc_now():
    return datetime.now(timezone.utc).replace(tzinfo=None)


def parse_dt(value):
    return get_utc_now() if not value else utc_datetime(pd.Timestamp(value).to_pydatetime()).replace(tzinfo=None)


def normalize_yahoo_ticker(ticker, name=""):
    if name and name in YAHOO_PAIRS_MAP:
        return YAHOO_PAIRS_MAP[name]
    clean = ticker.replace("OANDA:", "").replace("IC MARKETS:", "").replace("_", "").replace("/", "")
    return f"{clean}=X" if len(clean) == 6 and not clean.endswith("=X") else ticker


def _closed_only(df, minutes, as_of_ts):
    """Лишає тільки свічки, які повністю завершились на момент запиту даних."""
    if df is None or df.empty:
        return pd.DataFrame()
    as_of = datetime.fromtimestamp(as_of_ts, timezone.utc).replace(tzinfo=None)
    return df[df.index + pd.Timedelta(minutes=minutes) <= as_of]


def _drop_unfinished(df, minutes, data_end, now):
    """
    Прибирає свічку, яка за годинником уже закрилась, а даних до її кінця ще немає.
    Поточну (ще відкриту) свічку не чіпає — вона потрібна для S/R і раннього входу.
    """
    if df is None or df.empty or data_end is None:
        return df
    ends = df.index + pd.Timedelta(minutes=minutes)
    return df[~((ends <= now) & (ends > data_end))]


def _interval_minutes(interval):
    return {"1m": 1, "5m": 5, "15m": 15, "60m": 60, "1h": 60}.get(interval, 1)


def _cache_fresh(stamp, interval, now_ts, df=None):
    """Кеш дійсний, лише поки не минув TTL і не закрилась нова свічка цього інтервалу."""
    if interval == "1m" and df is not None and not df.empty and now_ts - stamp >= 12:
        stamp_minute = datetime.fromtimestamp(stamp // 60 * 60, timezone.utc).replace(tzinfo=None)
        if df.index[-1] + pd.Timedelta(minutes=1) < stamp_minute:
            return False  # остання хвилина ще не з'явилась у джерелі — спитати ще раз
    bar_sec = _interval_minutes(interval) * 60
    return (now_ts - stamp) < _YF_TTL_BY_INTERVAL.get(interval, 60) and int(stamp // bar_sec) == int(now_ts // bar_sec)


def fetch_finnhub_candles(symbol, resolution="1", count_candles=500):
    global _FINNHUB_CANDLE_DISABLED_UNTIL
    if DISABLE_FINNHUB_CANDLES:
        return pd.DataFrame()
    with _DATA_LOCK:
        if time.time() < _FINNHUB_CANDLE_DISABLED_UNTIL:
            return pd.DataFrame()
    token = FINNHUB_API_KEY or FINNHUB_TOKEN
    if not token:
        return pd.DataFrame()
    end_time = int(time.time())
    mult = 60 if resolution == "1" else (3600 if resolution == "60" else (86400 if resolution == "D" else 300))
    try:
        resp = requests.get("https://finnhub.io/api/v1/forex/candle", params={"symbol": str(symbol).strip(), "resolution": str(resolution).strip(), "from": end_time - count_candles * mult, "to": end_time, "token": str(token).strip()}, timeout=6)
        if resp.status_code in (401, 403):
            with _DATA_LOCK:
                _FINNHUB_CANDLE_DISABLED_UNTIL = time.time() + 21600
            return pd.DataFrame()
        if resp.status_code == 200:
            data = resp.json()
            if data.get("s") == "ok":
                df = pd.DataFrame({"open": data["o"], "high": data["h"], "low": data["l"], "close": data["c"], "volume": data["v"]}, index=pd.to_datetime(data["t"], unit="s"))
                df.dropna(subset=["open", "high", "low", "close"], inplace=True)
                return _closed_only(df, _interval_minutes("1m" if resolution == "1" else "5m"), end_time)
    except Exception:
        logger.debug("ignored exception", exc_info=True)
    return pd.DataFrame()


def _clean_yf_df(df_yf):
    if df_yf is None or df_yf.empty:
        return pd.DataFrame()
    df_out = df_yf.copy()
    if isinstance(df_out.columns, pd.MultiIndex):
        df_out.columns = df_out.columns.get_level_values(0)
    df_out = df_out.rename(columns={"Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"})
    if len([c for c in ("open", "high", "low", "close") if c in df_out.columns]) < 4:
        return pd.DataFrame()
    if "volume" not in df_out.columns:
        df_out["volume"] = 0.0
    df_out = df_out[["open", "high", "low", "close", "volume"]].dropna(subset=["open", "high", "low", "close"])
    if df_out.index.tz is not None:
        df_out.index = df_out.index.tz_convert("UTC").tz_localize(None)
    return df_out.sort_index()


def fetch_yahoo_fallback(ticker, interval="1m", range_period="5d"):
    cache_key = (ticker, interval)
    minutes = _interval_minutes(interval)
    started = time.time()
    with _DATA_LOCK:
        cached = _YAHOO_CACHE.get(cache_key)
        if cached and _cache_fresh(cached[0], interval, started, cached[1]):
            return cached[1].copy()
    try:
        df_yf = yf.Ticker(ticker).history(period=range_period, interval=interval, auto_adjust=True)
        if df_yf is None or df_yf.empty:
            df_yf = yf.download(tickers=ticker, period=range_period, interval=interval, progress=False, auto_adjust=True)
        cleaned = _closed_only(_clean_yf_df(df_yf), minutes, started)
        if not cleaned.empty:
            with _DATA_LOCK:
                _YAHOO_CACHE[cache_key] = (started, cleaned)
            return cleaned.copy()
    except Exception:
        logger.debug("ignored exception", exc_info=True)
    if BIQUOTE_ENABLED:
        pair_clean = normalize_pair_name(ticker)
        if pair_clean:
            bq = _closed_only(fetch_biquote_ohlc(pair_clean, interval=interval, limit=500), minutes, started)
            if not bq.empty:
                with _DATA_LOCK:
                    _YAHOO_CACHE[cache_key] = (started, bq)
                return bq.copy()
    return pd.DataFrame()


def prefetch_yahoo_batch(interval="1m", range_period="5d"):
    now_ts = time.time()
    minutes = _interval_minutes(interval)
    with _DATA_LOCK:
        needed = [y for y in YAHOO_PAIRS_MAP.values() if not _YAHOO_CACHE.get((y, interval)) or not _cache_fresh(_YAHOO_CACHE[(y, interval)][0], interval, now_ts, _YAHOO_CACHE[(y, interval)][1])]
    if not needed:
        return
    try:
        raw = yf.download(tickers=" ".join(needed), period=range_period, interval=interval, group_by="ticker", threads=True, progress=False, auto_adjust=True)
        if raw is None or raw.empty:
            return
        stamp = now_ts
        with _DATA_LOCK:
            if isinstance(raw.columns, pd.MultiIndex):
                top = set(raw.columns.get_level_values(0))
                for y in needed:
                    if y in top:
                        cleaned = _closed_only(_clean_yf_df(raw[y]), minutes, now_ts)
                        if not cleaned.empty:
                            _YAHOO_CACHE[(y, interval)] = (stamp, cleaned)
            elif len(needed) == 1:
                cleaned = _closed_only(_clean_yf_df(raw), minutes, now_ts)
                if not cleaned.empty:
                    _YAHOO_CACHE[(needed[0], interval)] = (stamp, cleaned)
    except Exception:
        logger.debug("ignored exception", exc_info=True)


def resample_candles(df_1m, rule):
    if df_1m is None or df_1m.empty:
        return pd.DataFrame()
    return df_1m.resample(rule, label="left", closed="left").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna(subset=["open", "high", "low", "close"])


def _candle_exit(df, minute, expires_at):
    """Ціна з хвилинної свічки: відкриття, якщо експірація в першій половині хвилини, інакше закриття."""
    col = "open" if expires_at.second < 30 and "open" in df.columns else "close"
    return float(df.loc[minute, col])


_EXIT_SRC = threading.local()


def get_exit_price(ticker, expires_at, name=""):
    """Ціна виходу + джерело у _EXIT_SRC.value (finnhub_tick / finnhub_quote / tick_candle / yahoo / biquote)."""
    _EXIT_SRC.value = None
    exact = get_price_at(ticker, expires_at.replace(tzinfo=timezone.utc).timestamp())
    if exact:
        _EXIT_SRC.value = "finnhub_tick"
        return float(exact)
    quote = get_live_quote(ticker)
    now = get_utc_now()
    if quote:
        price, ts = quote
        quote_time = datetime.fromtimestamp(ts, timezone.utc).replace(tzinfo=None)
        if price > 0 and 0 <= (now - quote_time).total_seconds() <= 20 and abs((quote_time - expires_at).total_seconds()) <= 20:
            _EXIT_SRC.value = "finnhub_quote"
            return float(price)
    minute = pd.Timestamp(expires_at).floor("min")
    ticks = tick_candles.get_1m(ticker, now_ts=now.replace(tzinfo=timezone.utc).timestamp())
    if ticks is not None and not ticks.empty and minute in ticks.index and ticks.loc[minute, "volume"] > 0 and minute + pd.Timedelta(minutes=1) <= now:
        _EXIT_SRC.value = "tick_candle"
        return _candle_exit(ticks, minute, expires_at)
    yahoo_ticker = normalize_yahoo_ticker(ticker, name)
    if yahoo_ticker:
        df_yf = fetch_yahoo_fallback(yahoo_ticker, interval="1m", range_period="1d")
        if df_yf is not None and not df_yf.empty and minute in df_yf.index and minute + pd.Timedelta(minutes=1) <= now:
            _EXIT_SRC.value = "yahoo"
            return _candle_exit(df_yf, minute, expires_at)
    if BIQUOTE_ENABLED and abs((now - expires_at).total_seconds()) <= 15:
        bq_p = fetch_biquote_quote(name or ticker, allow_stale=False)
        if bq_p:
            _EXIT_SRC.value = "biquote"
            return float(bq_p)
    return None


def schedule_signal_timer(sig_id, timestamp_val, expiration_mins):
    try:
        delay = max(1, (parse_dt(timestamp_val) + timedelta(minutes=expiration_mins) - get_utc_now()).total_seconds())
        t = threading.Timer(delay, process_signal_expiration, args=[sig_id])
        t.daemon = True
        t.start()
    except Exception:
        logger.debug("ignored exception", exc_info=True)


def _recover_pending_timers():
    try:
        for row in database.get_pending_signals():
            exp_dt = parse_dt(row["expires_at"]) if row.get("expires_at") else parse_dt(row["timestamp_str"]) + timedelta(minutes=row["expiration_mins"])
            t = threading.Timer(max(1, (exp_dt - get_utc_now()).total_seconds()), process_signal_expiration, args=[row["id"]])
            t.daemon = True
            t.start()
    except Exception:
        logger.debug("ignored exception", exc_info=True)


_SHADOW_DEDUP = {}


def _log_shadow(pair_name: str, ticker_finnhub: str, cand: dict, reason: str, live_price=None):
    try:
        strat = str(cand.get("strategy") or "")
        key = (str(pair_name), strat, str(reason))
        now_t = time.time()
        last_t = _SHADOW_DEDUP.get(key, 0.0)
        if now_t - last_t < 180.0:
            return
        _SHADOW_DEDUP[key] = now_t
        if len(_SHADOW_DEDUP) > 500:
            _SHADOW_DEDUP.clear()
        entry_p = float(live_price or cand.get("current_price") or 0.0)
        if entry_p <= 0:
            return
        exp_m = int(get_strategy_expiration(cand) or 5)
        database.add_shadow_signal(pair_name, ticker_finnhub, strat, str(cand.get("signal") or "CALL"), entry_p, exp_m, reason, ts_open=now_t)
    except Exception:
        logger.debug("shadow log skipped", exc_info=True)


def start_background_checker():
    def loop():
        _tick_n = 0
        while True:
            try:
                for row in database.get_pending_signals():
                    expiry = parse_dt(row["expires_at"]) if row.get("expires_at") else parse_dt(row["timestamp_str"]) + timedelta(minutes=row["expiration_mins"])
                    if get_utc_now() >= expiry:
                        process_signal_expiration(row["id"])
                _tick_n += 1
                if _tick_n % 3 == 0:
                    database.close_due_shadow_signals(get_price_at)
            except Exception:
                logger.debug("ignored exception", exc_info=True)
            time.sleep(20)
    threading.Thread(target=loop, daemon=True).start()


def _warm_scan_caches():
    prefetch_yahoo_batch("1m", "5d")
    if any(strategies_status.get(k, False) for k in _tfs_15m()):
        prefetch_yahoo_batch("15m", "30d")
    if any(strategies_status.get(k, False) for k in _tfs_60m()):
        prefetch_yahoo_batch("60m", "60d")


def start_auto_scanner_loop():
    def loop():
        while True:
            try:
                if AUTO_SCAN_CHATS:
                    rt_as = _get_runtime_settings()
                    _sched_mode = rt_as.get("autoscan_schedule", "day_window")
                    try:
                        _now_loc = datetime.now(ZoneInfo(rt_as.get("timezone") or "Europe/Kyiv"))
                    except Exception:
                        _now_loc = datetime.now(ZoneInfo("Europe/Kyiv"))
                    _is_weekend = _now_loc.weekday() >= 5
                    _is_night = (_now_loc.hour, _now_loc.minute) >= (22, 30) or (_now_loc.hour, _now_loc.minute) < (8, 0)
                    if _is_weekend or (_sched_mode == "day_window" and _is_night) or (_sched_mode == "active_sessions" and session_name(get_utc_now()) not in ("London", "Overlap", "NY")):
                        time.sleep(max(1.0, (60.0 + float(_get_runtime_settings().get("autoscan_offset_sec", 1))) - (time.time() % 60)))
                        continue
                    tilt_ok, tilt_reason = anti_tilt.check(database.get_recent_closed_signals) if rt_as.get("anti_tilt", True) else (True, "OK")
                    if not tilt_ok:
                        if tilt_reason.startswith("Anti-Tilt:"):
                            for chat_id in list(AUTO_SCAN_CHATS):
                                try:
                                    bot.send_message(chat_id=chat_id, text=f"🛑 <b>{html.escape(tilt_reason)}</b>\nАвтоскан призупинено. Ручний «📡 Сигнал зараз» працює.", parse_mode="HTML")
                                except Exception:
                                    logger.debug("ignored exception", exc_info=True)
                        time.sleep(max(1.0, (60.0 + float(_get_runtime_settings().get("autoscan_offset_sec", 1))) - (time.time() % 60)))
                        continue
                    _warm_scan_caches()
                    for chat_id in list(AUTO_SCAN_CHATS):
                        with ThreadPoolExecutor(max_workers=8) as executor:
                            for f in [executor.submit(analyze_single_pair, chat_id, p, t, auto_mode=True) for p, t in PAIRS_MAP.items()]:
                                try:
                                    f.result(timeout=30)
                                except Exception:
                                    logger.debug("ignored exception", exc_info=True)
            except Exception:
                logger.debug("ignored exception", exc_info=True)
            time.sleep(max(1.0, (60.0 + float(_get_runtime_settings().get("autoscan_offset_sec", 1))) - (time.time() % 60)))
    threading.Thread(target=loop, daemon=True).start()


def _sync_auto_disable_events(events, notify_chat_id=None, wr_threshold=None):
    if not isinstance(events, dict):
        return ""
    th = float(wr_threshold) if isinstance(wr_threshold, (int, float)) else _get_runtime_settings()["wr_threshold"]
    lines = []
    disabled_global = events.get("disabled_global") or []
    if disabled_global:
        with _CFG_LOCK:
            changed = dict(strategies_status)
            for ev in disabled_global:
                s_key = ev["strategy"]
                if s_key in changed:
                    changed[s_key] = False
                lines.append(f"⛔ Глобально вимкнено <code>{html.escape(s_key)}</code>: {ev['wr'] * 100:.1f}% ({ev['wins']}/{ev['total']}) &lt; {th * 100:.0f}%")
            save_strategies_config(changed)
            strategies_status.update(changed)
    for ev in (events.get("disabled_pair") or []):
        lines.append(f"⛔ По парі <b>{html.escape(ev['pair'])}</b> вимкнено <code>{html.escape(ev['strategy'])}</code>: {ev['wr'] * 100:.1f}% ({ev['wins']}/{ev['total']})")
    summary = "\n".join(lines)
    if summary and notify_chat_id and bot is not None:
        try:
            bot.send_message(chat_id=notify_chat_id, text=f"🛡 <b>Авто-контроль (&lt;{th * 100:.0f}% WR):</b>\n{summary}", parse_mode="HTML")
        except Exception:
            logger.debug("ignored exception", exc_info=True)
    return summary


def _apply_live_auto_disable(sig):
    try:
        if not isinstance(sig, dict) or not sig.get("strategy") or not strategies_status.get("auto_disable_49", True):
            return
        rt = _get_runtime_settings()
        events = database.evaluate_and_apply_auto_disable(source="LIVE", pair_filter=sig.get("ticker"), strategy_filter=sig.get("strategy"), threshold=rt["wr_threshold"])
        _sync_auto_disable_events(events, notify_chat_id=sig.get("chat_id"), wr_threshold=rt["wr_threshold"])
    except Exception:
        logger.debug("ignored exception", exc_info=True)



_ADR10_CACHE: dict[str, tuple[float, float]] = {}
_ADR10_TTL_SEC = 6 * 3600


def _get_daily_adr10(yahoo_ticker: str) -> float | None:
    """Кешований 10-денний середній денний діапазон (ADR10) по завершених днях (без неділь і поточного дня)."""
    now_ts = time.time()
    with _DATA_LOCK:
        cached = _ADR10_CACHE.get(yahoo_ticker)
        if cached and (now_ts - cached[0]) < _ADR10_TTL_SEC:
            return cached[1]
    try:
        daily = fetch_yahoo_fallback(yahoo_ticker, interval="1d", range_period="1mo")
        if daily is None or daily.empty or len(daily) < 6:
            return None
        d_utc = daily.index.tz_localize("UTC") if daily.index.tz is None else daily.index.tz_convert("UTC")
        today_utc = pd.Timestamp.now(tz="UTC").normalize()
        # Exclude today's incomplete bar and short Sunday bars
        mask = (d_utc.normalize() < today_utc) & (d_utc.weekday < 5)
        done = daily.loc[mask]
        if len(done) < 5:
            return None
        rng = (done["high"].astype(float) - done["low"].astype(float)).tail(10)
        val = float(rng.mean())
        if val > 0:
            with _DATA_LOCK:
                _ADR10_CACHE[yahoo_ticker] = (now_ts, val)
            return val
    except Exception:
        logger.debug("ADR10 fetch skipped for %s", yahoo_ticker, exc_info=True)
    return None


def fetch_5m(ticker, yahoo):
    history = fetch_finnhub_candles(ticker, count_candles=1500)
    if history.empty:
        history = fetch_yahoo_fallback(yahoo, interval="1m", range_period="5d")
    data_end = None if history.empty else history.index[-1] + pd.Timedelta(minutes=1)
    tick_through = get_data_through(ticker)
    if tick_through:
        tick_end = pd.Timestamp(datetime.fromtimestamp(tick_through, timezone.utc).replace(tzinfo=None))
        data_end = tick_end if data_end is None else max(data_end, tick_end)
    minute = tick_candles.merge_with_history(ticker, history)
    if minute is not None and not minute.empty:
        with _DATA_LOCK:
            _MERGED_1M_CACHE[ticker] = (time.time(), minute, data_end)
        _out_5m = _drop_unfinished(resample_candles(minute, "5min"), 5, data_end, get_utc_now())
        if isinstance(_out_5m, pd.DataFrame) and not _out_5m.empty:
            _adr10 = _get_daily_adr10(yahoo)
            if _adr10:
                _out_5m.attrs["adr10"] = _adr10
        return _out_5m
    return pd.DataFrame()


def build_mtf_frames(ticker, yahoo, df_5m, include_all_tfs=False):
    frames = {"5m": df_5m}
    now = get_utc_now()
    data_end = None
    with _DATA_LOCK:
        cached = _MERGED_1M_CACHE.get(ticker)
        if cached and (time.time() - cached[0]) < 120:
            df_1m, data_end = cached[1], cached[2]
        else:
            df_1m = pd.DataFrame()
    if (df_1m is None or df_1m.empty) and (df_5m is None or df_5m.empty):
        return frames
    if df_1m is not None and not df_1m.empty:
        frames["1m"] = _drop_unfinished(df_1m, 1, data_end, now)
        frames["3m"] = _drop_unfinished(resample_candles(df_1m, "3min"), 3, data_end, now)
        if df_5m is None or df_5m.empty:
            frames["5m"] = _drop_unfinished(resample_candles(df_1m, "5min"), 5, data_end, now)
    if include_all_tfs or any(strategies_status.get(k, False) for k in _tfs_15m()):
        df_15m = fetch_yahoo_fallback(yahoo, interval="15m", range_period="30d")
        if df_15m.empty and df_1m is not None and not df_1m.empty:
            df_15m = _drop_unfinished(resample_candles(df_1m, "15min"), 15, data_end, now)
        frames["15m"] = df_15m
    if include_all_tfs or any(strategies_status.get(k, False) for k in _tfs_60m()):
        df_60m = fetch_yahoo_fallback(yahoo, interval="60m", range_period="60d")
        if not df_60m.empty:
            frames["60m"] = df_60m
    return frames


_PRE_ALERT_TS = {}
JOURNAL_INPUT_STATE = {}


def _send_signal_chart_async(chat_id, pair_name, df, direction=None, entry_price=None, sr_plan=None, tf_label="5M", subtitle="", reply_to_message_id=None, poc_price=None, tf_lights=None, channel=None):
    def _worker():
        try:
            buf = chart_generator.render_signal_chart(
                pair_name=pair_name, df=df, direction=direction,
                entry_price=entry_price, sr_plan=sr_plan, tf_label=tf_label, subtitle=subtitle,
                poc_price=poc_price, tf_lights=tf_lights, channel=channel,
            )
            if buf:
                cap = f"📊 <b>{html.escape(pair_name)}</b> · {html.escape(tf_label)}"
                if direction:
                    cap += f" · <b>{html.escape(str(direction))}</b>"
                if subtitle:
                    cap += f" | {html.escape(subtitle)}"
                bot.send_photo(
                    chat_id=chat_id, photo=buf, caption=cap[:1000], parse_mode="HTML",
                    reply_to_message_id=reply_to_message_id, allow_sending_without_reply=True,
                )
        except Exception as e:
            logger.debug(f"Chart send skip for {pair_name}: {e}")
    threading.Thread(target=_worker, daemon=True).start()


def journal_menu_keyboard(settings: dict) -> InlineKeyboardMarkup:
    rem_on = bool(settings.get("reminder_enabled", True))
    rem_lbl = "⏰ Нагадування: ON" if rem_on else "⏰ Нагадування: OFF"
    return InlineKeyboardMarkup([
        [InlineKeyboardButton("📅 За день", callback_data="jrn|day"), InlineKeyboardButton("📈 За весь цикл", callback_data="jrn|cycle")],
        [InlineKeyboardButton("🔍 Розбір помилок", callback_data="jrn|errors"), InlineKeyboardButton("💰 Депозит і ціль", callback_data="jrn|dep_menu")],
        [InlineKeyboardButton("🚀 План розгону (таблиця)", callback_data="jrn|ramp_menu")],
        [InlineKeyboardButton(rem_lbl, callback_data="jrn|rem_tog"), InlineKeyboardButton("📥 Експорт CSV", callback_data="jrn|export_csv")],
        [InlineKeyboardButton("🏠 Меню", callback_data="main_menu")],
    ])


def _dual_deposits_text(user_id: int) -> str:
    deps = database.get_dual_deposits(user_id)
    return f"💼 <b>Окремі депозити:</b>\n• 💵 USD: <b>{deps['USD']:.2f} $</b>\n• ₴ UAH: <b>{deps['UAH']:.2f} ₴</b>"


def journal_deposit_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([
        [InlineKeyboardButton("💵 Депозит (USD)", callback_data="jrn|set_dep_usd"), InlineKeyboardButton("₴ Депозит (UAH)", callback_data="jrn|set_dep_uah")],
        [InlineKeyboardButton("➖ Вивід / + поповнення", callback_data="jrn|adj_dep")],
        [InlineKeyboardButton("🎯 Задати ціль ($)", callback_data="jrn|set_goal_amt"), InlineKeyboardButton("🎯 Задати ціль (%)", callback_data="jrn|set_goal_pct")],
        [InlineKeyboardButton("🚀 План розгону (таблиця)", callback_data="jrn|ramp_menu")],
        [InlineKeyboardButton("🔄 Обнулити цикл (новий старт)", callback_data="jrn|reset_cycle")],
        [InlineKeyboardButton("⬅️ До щоденника", callback_data="jrn|menu")],
    ])




def journal_ramp_keyboard(cur_bal: float = 0.0, has_active: bool = False, plans: list | None = None, cur_pref: str = "USD") -> InlineKeyboardMarkup:
    rows = []
    p_list = plans if plans is not None else []
    for pl in p_list:
        sid = int(pl.get("slot_id") or 1)
        pcur = str(pl.get("currency") or "USD")
        done_cnt = len({int(x) for x in (pl.get("done_days") or [])})
        tot_d = int(pl.get("days") or 0)
        sb = pl.get("start_balance", pl.get("start", 0))
        tb = pl.get("target_balance", pl.get("target", 0))
        rows.append([
            InlineKeyboardButton(f"📋 #{sid} ({sb}→{tb} {pcur}, {done_cnt}/{tot_d}д)", callback_data=f"jrn|ramp_show|{sid}"),
            InlineKeyboardButton(f"🗑 #{sid}", callback_data=f"jrn|ramp_del|{sid}"),
        ])
    _cp = "UAH" if str(cur_pref or "USD").upper() == "UAH" else "USD"
    rows.append([
        InlineKeyboardButton(("• 💵 USD •" if _cp == "USD" else "💵 USD"), callback_data="jrn|ramp_set_cur|USD"),
        InlineKeyboardButton(("• ₴ UAH •" if _cp == "UAH" else "₴ UAH"), callback_data="jrn|ramp_set_cur|UAH"),
    ])
    if p_list or has_active:
        rows.append([
            InlineKeyboardButton("📊 Розгін", callback_data="jrn|ramp_stats"),
            InlineKeyboardButton(f"➕ Новий ({_cp})", callback_data=f"jrn|ramp_cur|{_cp}"),
        ])
    rows.append([
        InlineKeyboardButton("⚔️ Бот vs Я", callback_data="jrn|bvm"),
        InlineKeyboardButton("🟩 Дисципліна", callback_data="jrn|heatmap"),
    ])
    rows.append([InlineKeyboardButton("🧠 ШІ-аудит", callback_data="v20|ai_audit")])
    rows += [
        [InlineKeyboardButton("✏️ Свій розрахунок (сума / ціль / дні)", callback_data="jrn|ramp_custom")],
        [InlineKeyboardButton("100 → 500 (14д)", callback_data="jrn|ramp_p|100|500|14"), InlineKeyboardButton("500 → 2 500 (14д)", callback_data="jrn|ramp_p|500|2500|14")],
        [InlineKeyboardButton("1 000 → 10 000 (21д)", callback_data="jrn|ramp_p|1000|10000|21"), InlineKeyboardButton("10 000 → 160 000 (14д)", callback_data="jrn|ramp_p|10000|160000|14")],
    ]
    if cur_bal > 0:
        b = round(cur_bal, 2)
        rows.insert(1, [
            InlineKeyboardButton(f"Від балансу x2 (14д)", callback_data=f"jrn|ramp_p|{b}|{round(b*2, 2)}|14"),
            InlineKeyboardButton(f"Від балансу x3 (20д)", callback_data=f"jrn|ramp_p|{b}|{round(b*3, 2)}|20"),
        ])
    rows.append([InlineKeyboardButton("⬅️ До щоденника", callback_data="jrn|menu")])
    return InlineKeyboardMarkup(rows)


def _ramp_progress_keyboard(plan: dict) -> InlineKeyboardMarkup:
    sid = int(plan.get("slot_id") or 1)
    done = sorted({int(x) for x in (plan.get("done_days") or [])})
    total_days = int(plan.get("days") or 0)
    next_day = next((d for d in range(1, total_days + 1) if d not in done), None)
    rows = []
    if next_day is not None:
        rows.append([InlineKeyboardButton(f"✅ День {next_day} виконано!", callback_data=f"jrn|ramp_done|{next_day}|{sid}")])
    if done:
        last_d = done[-1]
        rows.append([InlineKeyboardButton(f"↩️ Відмінити день {last_d}", callback_data=f"jrn|ramp_undo|{last_d}|{sid}")])
    rows.append([
        InlineKeyboardButton(f"📊 Звіт #{sid}", callback_data=f"jrn|ramp_stats|{sid}"),
        InlineKeyboardButton(f"🗑 Видалити #{sid}", callback_data=f"jrn|ramp_del|{sid}"),
    ])
    rows.append([
        InlineKeyboardButton("🔄 Всі плани", callback_data="jrn|ramp_menu"),
        InlineKeyboardButton("📒 До щоденника", callback_data="jrn|menu"),
    ])
    return InlineKeyboardMarkup(rows)


def _send_ramp_plan_obj(chat_id: int, plan: dict, currency: str = ""):
    cur = currency or str(plan.get("currency") or "")
    done = sorted({int(x) for x in (plan.get("done_days") or [])})
    total_days = int(plan.get("days") or 0)
    caption = journal_manager.format_ramp_plan_text(plan, currency=cur)
    if done:
        caption += f"\n✅ <b>Виконано: {len(done)}/{total_days} дн.</b>"
    if total_days > 0 and len(done) >= total_days:
        caption += "\n🏆 <b>Вітаю! Ціль плану розгону повністю досягнуто!</b>"
    buf = chart_generator.render_ramp_plan_png(plan, currency=cur)
    kb = _ramp_progress_keyboard(plan)
    if buf:
        bot.send_photo(chat_id=chat_id, photo=buf, caption=caption, parse_mode="HTML", reply_markup=kb)
    else:
        bot.send_message(chat_id=chat_id, text=caption, parse_mode="HTML", reply_markup=kb)


def _send_ramp_plan(chat_id: int, start_b: float, target_b: float, days: int, currency: str = ""):
    try:
        cur_pref = currency or database.get_bot_setting(f"ramp_cur_{chat_id}") or "USD"
        plans = database.get_ramp_plans(chat_id)
        used_ids = {int(p.get("slot_id") or 1) for p in plans}
        next_sid = next((i for i in range(1, 10) if i not in used_ids), len(plans) + 1)
        plan = journal_manager.calculate_ramp_plan(start_b, target_b, days)
        plan["done_days"] = []
        plan["currency"] = cur_pref
        plan["slot_id"] = next_sid
        plan["start_balance"] = start_b
        plan["target_balance"] = target_b
        plan.setdefault("started_at", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"))
        max_cid = max((int(p.get("cycle_id") or 0) for p in plans), default=0)
        plan["cycle_id"] = max_cid + 1
        plans.append(plan)
        database.save_ramp_plans(chat_id, plans)
        _send_ramp_plan_obj(chat_id, plan, currency=cur_pref)
    except Exception as e:
        bot.send_message(chat_id=chat_id, text=f"⚠️ Не вдалося побудувати план: {html.escape(str(e)[:140])}", parse_mode="HTML")


def _journal_overview_text(user_id: int) -> tuple[str, dict]:
    rt = _get_runtime_settings()
    settings = database.get_journal_settings(user_id)
    trades = database.get_journal_trades(user_id)
    adjs = database.get_journal_adjustments(user_id)
    info = journal_manager.compute_deposit_and_goal(trades, settings, adjs, tz_name=rt["timezone"])
    cur = html.escape(info["currency"])
    lines = [
        "📒 <b>Щоденник трейдера</b>",
        "Просто надішліть у чат файл виписки брокера <b>.xlsx</b> — можна кілька разів на день після кожної сесії (дублікати автоматично відсіюються).",
        "",
        f"• Сьогодні: <b>{info['day']['wins']}W/{info['day']['losses']}L</b> ({info['day']['wr']:.1f}%) · <b>{info['day']['net']:+.2f} {cur}</b>"
        + (f" ({info['day']['pct']:+.2f}%)" if info["day"]["pct"] is not None else ""),
        f"• Тиждень: <b>{info['week']['wins']}W/{info['week']['losses']}L</b> ({info['week']['wr']:.1f}%) · <b>{info['week']['net']:+.2f} {cur}</b>"
        + (f" ({info['week']['pct']:+.2f}%)" if info["week"]["pct"] is not None else ""),
        f"• Цикл: <b>{info['cycle']['wins']}W/{info['cycle']['losses']}L</b> ({info['cycle']['wr']:.1f}%) · <b>{info['cycle']['net']:+.2f} {cur}</b>"
        + (f" ({info['cycle']['pct']:+.2f}%)" if info["cycle"]["pct"] is not None else ""),
    ]
    if info["deposit_start"] > 0:
        lines.append(f"💰 Баланс: <b>{info['current_balance']:.2f} {cur}</b> (старт циклу: {info['deposit_start']:.2f} {cur})")
    return "\n".join(lines), settings


def signal_action_keyboard(strategy_key):
    return InlineKeyboardMarkup([
        [
            InlineKeyboardButton("🔕 Пауза 1г", callback_data=f"mute1h|{strategy_key}"),
            InlineKeyboardButton("📊 Стат. стратегії", callback_data=f"st_stat|{strategy_key}"),
        ],
        [InlineKeyboardButton("🏠 Меню", callback_data="main_menu")],
    ])


def notify_settlement(sig, result, exit_price, pips):
    report = settlement_text(result, exit_price, pips, pair=sig.get("ticker"), entry_price=sig.get("entry_price"), signal_type=sig.get("signal_type"))
    pair_lbl = normalize_pair_name(sig.get("ticker") or "")
    btns = []
    if pair_lbl in PAIRS_MAP:
        btns.append(InlineKeyboardButton(f"🔍 Радар {pair_lbl}", callback_data=f"check_go|{pair_lbl}"))
    if ai_advisor_instance.api_key and result in ("WIN", "LOSS", "NEUTRAL"):
        btns.append(InlineKeyboardButton("🤖 AI-розбір", callback_data=f"review|{sig['id']}"))
    markup = InlineKeyboardMarkup([btns]) if btns else None
    updated_text = (sig.get("message_text") or "") + "\n\n" + report
    try:
        bot.edit_message_caption(chat_id=sig["chat_id"], message_id=sig["message_id"], caption=updated_text[:1024], parse_mode="HTML", reply_markup=markup)
        return
    except Exception:
        pass
    try:
        bot.edit_message_text(chat_id=sig["chat_id"], message_id=sig["message_id"], text=updated_text, parse_mode="HTML", reply_markup=markup)
    except Exception:
        logger.debug("ignored exception", exc_info=True)


def process_signal_expiration(sig_id):
    claimed = False
    try:
        sig = database.get_signal_by_id(sig_id)
        if not sig or sig.get("status") != "PENDING":
            return
        expiry = parse_dt(sig["expires_at"]) if sig.get("expires_at") else parse_dt(sig["timestamp_str"]) + timedelta(minutes=sig["expiration_mins"])
        late = (get_utc_now() - expiry).total_seconds()
        if late < 0:
            t = threading.Timer(-late, process_signal_expiration, args=[sig_id])
            t.daemon = True
            t.start()
            return
        if not database.claim_signal(sig_id):
            return
        claimed = True
        pair = next((name for name, ticker in PAIRS_MAP.items() if ticker == sig["ticker"]), "")
        exit_price = get_exit_price(sig["ticker"], expiry, pair)
        if not exit_price:
            if late <= 180:
                database.release_signal(sig_id)
                t = threading.Timer(30, process_signal_expiration, args=[sig_id])
                t.daemon = True
                t.start()
                return
            database.update_signal_result(sig_id, "NEUTRAL", None, 0.0, status="VOID")
            notify_settlement(sig, "VOID", None, 0.0)
            return
        entry = float(sig["entry_price"])
        move = exit_price - entry if sig["signal_type"] == "CALL" else entry - exit_price
        result = "NEUTRAL" if exit_price == entry else ("WIN" if move > 0 else "LOSS")
        pips = round(move * (1000.0 if "JPY" in normalize_pair_name(sig["ticker"]) else 100000.0), 1)
        database.update_signal_result(sig_id, result, exit_price, pips, exit_source=getattr(_EXIT_SRC, "value", None))
        notify_settlement(sig, result, exit_price, pips)
        if result in ("WIN", "LOSS"):
            _apply_live_auto_disable(sig)
            _record_pair_outcome(sig.get("ticker") or "", result, chat_id=sig.get("chat_id"))
            _record_high_streak_outcome(sig.get("ticker") or "", sig.get("strategy") or "", result, chat_id=sig.get("chat_id"))
    except Exception:
        if claimed:
            database.release_signal(sig_id)


def process_candidate(chat_id, pair_name, ticker_finnhub, cand, frames=None, auto_mode=False, status_msg_id=None, news_is_bad=False):
    if not is_known_strategy(cand):
        return False, "Невідома стратегія"
    if news_is_bad:
        return False, "Пауза через новини"
    if _get_runtime_settings().get("approved_only"):
        app_items = _approved_info()["items"]
        if not app_items:
            return False, "Список перевірених порожній — запустіть Повний бектест або вимкніть «Лише перевірені»"
        if (pair_name, cand["strategy"]) not in app_items:
            return False, "Пара+стратегія не пройшла перевірку бектестом"
    cd_on, cd_mins = _is_pair_cooled_down(pair_name)
    if cd_on:
        return False, f"Охолодження пари ({cd_mins} хв після 2 LOSS)"
    hs_on, hs_mins, hs_reason = _is_high_streak_cooled_down(pair_name, cand["strategy"])
    if hs_on:
        if hs_reason == "eod":
            return False, f"Автостоп стратегії (стрік>7): до кінця доби ({hs_mins} хв)"
        return False, f"Автопауза стратегії (стрік>7): ще {hs_mins} хв після 2 LOSS"
    try:
        mute_res = database.is_strategy_muted(cand["strategy"])
        if isinstance(mute_res, tuple) and mute_res[0]:
            return False, f"Пауза на {mute_res[1]} хв"
    except Exception:
        logger.debug("ignored exception", exc_info=True)

    tf_label, tf_minutes = cand.get("tf") or "5m", int(cand.get("tf_minutes") or 5)
    with reversion_guard.reserve(pair_name, cand["strategy"], ticker_finnhub, database.has_open_reversion_signal) as (ok, reason):
        if not ok:
            return False, reason
        if strategies_status.get("session_filter", False) and not session_allowed(cand["strategy"], cand["bar_end"]):
            return False, "Сесію відфільтровано"
        ok, reason = segment_filter.check(ticker_finnhub, tf_label, cand["strategy"], get_utc_now().hour)
        if not ok:
            return False, reason
        _app_meta = _approved_info()
        _seg_key = f"{pair_name}|{cand['strategy']}"
        _best_min = _app_meta.get("best_exp_min", {}).get(_seg_key)
        best_exp_mode = _app_meta.get("best_expiry", {}).get(_seg_key)
        if _best_min:
            cand["suggested_exp"] = max(1, min(240, int(_best_min)))
            cand["exp_mode"] = "FIX"
        elif best_exp_mode == "FIX":
            cand["suggested_exp"] = int(STRATEGIES_META.get(cand["strategy"], {}).get("exp") or get_strategy_expiration(cand))
            cand["exp_mode"] = "FIX"
        elif best_exp_mode == "DYN":
            cand["suggested_exp"] = int(calculate_dynamic_expiration([cand], "DYN"))
            cand["exp_mode"] = "DYN"
        ok, reason = signal_gate.try_reserve(cand, get_strategy_expiration(cand))
        if not ok:
            return False, reason
        committed = False
        try:
            fh_live = get_live_price(ticker_finnhub)
            bq_live = (fetch_biquote_quote(pair_name, allow_stale=False) if (not fh_live and BIQUOTE_ENABLED) else None)
            live = fh_live or bq_live
            cand["feed_tag"] = "Finnhub WS" if fh_live else ("Biquote" if bq_live else "Yahoo")
            if live:
                adverse = cand["current_price"] - live if cand["signal"] == "CALL" else live - cand["current_price"]
                if adverse > 0.5 * cand["atr"]:
                    return False, "Ціна пішла проти сигналу > 0.5 ATR"
                favorable = live - cand["current_price"] if cand["signal"] == "CALL" else cand["current_price"] - live
                if favorable > MAX_FAVORABLE_SLIP_ATR * cand["atr"]:
                    return False, f"Ціна вже відскочила в бік сигналу (>{MAX_FAVORABLE_SLIP_ATR:.2f} ATR)"
            now = get_utc_now()
            max_age = 35 if tf_minutes <= 1 else (45 if tf_minutes <= 3 else 60)
            if not 0 <= (now - cand["bar_end"]).total_seconds() <= max_age:
                return False, "Сигнал застарів"

            rt = _get_runtime_settings()
            if rt["conflict_mode"] == "CONC" and cand.get("opposing_strategies"):
                if float(cand.get("confluence_score") or 0.0) < rt["confluence_threshold"] + 0.5:
                    _log_shadow(pair_name, ticker_finnhub, cand, "conflict_conc", live)
                    return False, "Конфлікт: є зустрічні стратегії без достатнього запасу"

            if rt["sr_filter"] and frames is not None and frames.get("5m") is not None:
                try:
                    sr_plan = sr_levels.analyze_pair_sr(pair_name, frames.get("5m"), frames.get("15m"), frames.get("60m"), live_price=live)
                    sr_ok, sr_note = sr_levels.check_sr_live_filter(
                        sr_plan, cand, live_price=live, veto_atr=SR_VETO_ATR, boost_atr=SR_BOOST_ATR, require_near=rt["sr_require_near"]
                    )
                except Exception as e:
                    logger.warning(f"S/R live-фільтр пропущено: {e}")
                    sr_ok, sr_note = True, ""
                if not sr_ok:
                    _log_shadow(pair_name, ticker_finnhub, cand, "sr_veto", live)
                    return False, sr_note
                if sr_note:
                    cand["sr_note"] = sr_note

            min_conf = int(rt.get("min_confidence") or 0)
            if min_conf > 0:
                conf_pct, conf_label, _ = compute_signal_confidence(cand, payout=rt["payout"])
                if auto_mode and conf_pct < min_conf:
                    _log_shadow(pair_name, ticker_finnhub, cand, "min_confidence", live)
                    return False, f"Низька впевненість ({conf_pct}% < {min_conf}%)"

            meta_filter.enabled = rt["meta_ml"]
            if rt["meta_ml"]:
                ml_ok, ml_prob, ml_reason = meta_filter.evaluate(cand, now.hour, 1.0 / (1.0 + max(0.01, float(rt["payout"]))))
                if not ml_ok:
                    _log_shadow(pair_name, ticker_finnhub, cand, "meta_ml", live)
                    return False, ml_reason
                if ml_prob is not None:
                    cand["ml_prob"] = round(ml_prob, 3)

            entry = float(live or cand["current_price"])
            expiration = get_strategy_expiration(cand)
            _cur_preset = _detect_preset(rt) or "custom"
            cand["preset_label"] = SETTINGS_PRESETS[_cur_preset]["label"] if _cur_preset in SETTINGS_PRESETS else "🔧 Ручний"
            text = signal_card(pair_name, cand, entry, now, tz_name=rt["timezone"])
            _sig_markup = signal_action_keyboard(cand["strategy"])
            _chart_buf = None
            try:
                _tf_df = frames.get(tf_label.lower()) if isinstance(frames, dict) else None
                if _tf_df is None and isinstance(frames, dict):
                    _tf_df = frames.get("5m") or frames.get("1m")
                _sr_for_chart = sr_levels.analyze_pair_sr(pair_name, frames.get("5m"), frames.get("15m"), frames.get("60m"), live_price=entry) if isinstance(frames, dict) else None
                if _tf_df is not None and not _tf_df.empty:
                    _chart_buf = chart_generator.render_signal_chart(
                        pair_name=pair_name, df=_tf_df, direction=cand.get("signal"),
                        entry_price=entry, sr_plan=_sr_for_chart, tf_label=tf_label.upper(),
                        subtitle=f"{cand.get('strategy', '')} ({expiration}хв)",
                    )
            except Exception:
                logger.debug("chart render skipped", exc_info=True)
            if _chart_buf and len(text) <= 950:
                message = bot.send_photo(chat_id=chat_id, photo=_chart_buf, caption=text, parse_mode="HTML", reply_markup=_sig_markup)
            else:
                message = bot.send_message(chat_id=chat_id, text=text, parse_mode="HTML", reply_markup=_sig_markup)
            sig_id = database.save_signal(
                chat_id=chat_id, message_id=message.message_id, ticker=ticker_finnhub, signal_type=cand["signal"],
                entry_price=entry, primary_tf=tf_label, score=cand.get("confirmations", 0), expiration_mins=expiration,
                message_text=text, timestamp_str=now.strftime("%Y-%m-%d %H:%M:%S"), expires_at=now + timedelta(minutes=expiration),
                rsi=cand.get("rsi"), adx=cand.get("adx"), volatility_ratio=cand.get("vol_ratio"), divergence=cand.get("regime"),
                hour=now.hour, strategy=cand["strategy"],
                confidence=compute_signal_confidence(cand, payout=rt["payout"])[0],
                preset_name=_cur_preset,
                exp_mode=str(cand.get("exp_mode") or rt["expiry_mode"]),
            )
            if not sig_id:
                bot.send_message(chat_id=chat_id, text="⚠️ Сигнал не збережено в БД.")
                return False, "Помилка збереження сигналу"
            _LAST_SENT[(chat_id, pair_name)] = time.time()
            signal_gate.register(cand, expiration)
            reversion_guard.register(pair_name, cand["strategy"], expiration)
            schedule_signal_timer(sig_id, now, expiration)
            committed = True
            return True, "OK"
        finally:
            if not committed:
                signal_gate.release(cand)


def _filter_unmuted(candidates):
    out = []
    for c in candidates:
        try:
            m = database.is_strategy_muted(c["strategy"])
            if isinstance(m, tuple) and m[0]:
                continue
        except Exception:
            logger.debug("ignored exception", exc_info=True)
        out.append(c)
    return out


def _news_block(pair_name, rt):
    if not rt.get("news_filter", True):
        return False, "OK"
    return is_high_impact_news_time(pair_name, blackout_mins=rt["news_blackout_mins"])


def analyze_single_pair(chat_id, pair_name, ticker_finnhub, auto_mode=False, status_msg_id=None):
    try:
        rt = _get_runtime_settings()
        if auto_mode and v20.is_pair_ai_muted(database, pair_name):
            return False
        if _news_block(pair_name, rt)[0]:
            return False
        yahoo = normalize_yahoo_ticker(ticker_finnhub, pair_name)
        df_5m = fetch_5m(ticker_finnhub, yahoo)
        frames = build_mtf_frames(ticker_finnhub, yahoo, df_5m)
        now = get_utc_now()
        lp = get_live_price(ticker_finnhub) or (fetch_biquote_quote(pair_name, allow_stale=False) if BIQUOTE_ENABLED else None)
        sr_plan = sr_levels.analyze_pair_sr(pair_name, frames.get("5m"), frames.get("15m"), frames.get("60m"), live_price=lp) if ((rt["sr_filter"] or rt["early_sr"]) and frames.get("5m") is not None) else None
        sr_bonus = 0.5 if (rt["sr_filter"] and sr_plan and sr_plan.get("readiness") == "GO") else 0.0
        raw_cands = generate_candidates(pair_name, frames, now, dict(strategies_status), pair_enabled=database.get_pair_strategy_status)
        eligible = _filter_unmuted(raw_cands)
        cands = resolve_confluence(eligible, conflict_mode=rt["conflict_mode"], threshold=rt["confluence_threshold"], expiry_mode=rt["expiry_mode"], strategy_weights=_get_pair_confluence_weights(pair_name), sr_bonus=sr_bonus)[0] if (rt["conflict_mode"] != "IND" or rt["expiry_mode"] != "FIX") else eligible
        if not cands and sr_plan and rt["early_sr"]:
            cands = _filter_unmuted(generate_early_sr_candidates(pair_name, frames, now, dict(strategies_status), sr_plan, pair_enabled=database.get_pair_strategy_status))
        for cand in cands:
            if process_candidate(chat_id, pair_name, ticker_finnhub, cand, frames=frames, auto_mode=auto_mode)[0]:
                return True
        if auto_mode and sr_plan and sr_plan.get("ok") and sr_plan.get("readiness") in ("GO", "NEAR"):
            try:
                rec_dir = sr_plan.get("recommended_direction")
                dist_atr = sr_plan.get("best_dist_atr")
                if rec_dir in ("CALL", "PUT") and dist_atr is not None and 0.0 <= float(dist_atr) <= 0.65:
                    sp = preview_pair_signals(pair_name, frames, now, dict(strategies_status), pair_enabled=database.get_pair_strategy_status)
                    votes = len(sp.get("call_strats") or []) if rec_dir == "CALL" else len(sp.get("put_strats") or [])
                    if votes >= 2 and (time.time() - _PRE_ALERT_TS.get((chat_id, pair_name), 0.0)) > 900:
                        _PRE_ALERT_TS[(chat_id, pair_name)] = time.time()
                        bot.send_message(
                            chat_id=chat_id,
                            text=(
                                f"⚡ <b>Готується сетап: {html.escape(pair_name)} ({rec_dir})</b>\n"
                                f"Ціна біля S/R ({float(dist_atr):.2f} ATR), вже <b>{votes}</b> стратегії сходяться. "
                                f"Підготуйте пару у брокера."
                            ),
                            parse_mode="HTML",
                        )
            except Exception:
                logger.debug("ignored exception", exc_info=True)
        return False
    except Exception:
        logger.exception("Помилка аналізу пари %s", pair_name)
        return False


def analyze_single_pair_report(chat_id, pair_name, ticker_finnhub):
    try:
        rt = _get_runtime_settings()
        bad_news, reason = _news_block(pair_name, rt)
        if bad_news:
            return f"📰 <b>{html.escape(pair_name)}</b>: сканування призупинено\nПричина: {html.escape(reason)}"
        yahoo = normalize_yahoo_ticker(ticker_finnhub, pair_name)
        df_5m = fetch_5m(ticker_finnhub, yahoo)
        frames = build_mtf_frames(ticker_finnhub, yahoo, df_5m)
        if df_5m is None or df_5m.empty:
            return f"⚠️ <b>{html.escape(pair_name)}</b>: не вдалося отримати котирування."
        now = get_utc_now()
        lp = get_live_price(ticker_finnhub) or (fetch_biquote_quote(pair_name, allow_stale=False) if BIQUOTE_ENABLED else None)
        sr_plan = sr_levels.analyze_pair_sr(pair_name, frames.get("5m"), frames.get("15m"), frames.get("60m"), live_price=lp) if ((rt["sr_filter"] or rt["early_sr"]) and frames.get("5m") is not None) else None
        sr_bonus = 0.5 if (rt["sr_filter"] and sr_plan and sr_plan.get("readiness") == "GO") else 0.0
        raw_cands = generate_candidates(pair_name, frames, now, dict(strategies_status), pair_enabled=database.get_pair_strategy_status)
        eligible = _filter_unmuted(raw_cands)
        cands, conf_reason = resolve_confluence(eligible, conflict_mode=rt["conflict_mode"], threshold=rt["confluence_threshold"], expiry_mode=rt["expiry_mode"], strategy_weights=_get_pair_confluence_weights(pair_name), sr_bonus=sr_bonus)
        if not cands and sr_plan and rt["early_sr"]:
            early = _filter_unmuted(generate_early_sr_candidates(pair_name, frames, now, dict(strategies_status), sr_plan, pair_enabled=database.get_pair_strategy_status))
            if early:
                cands = early
        skipped = []
        for cand in cands:
            ok, reason = process_candidate(chat_id, pair_name, ticker_finnhub, cand, frames=frames, auto_mode=False)
            if ok:
                return f"✅ <b>{html.escape(pair_name)}</b>: сигнал сформовано!\nНапрямок: {cand['signal']} · Експірація: <b>{get_strategy_expiration(cand)} ХВ</b>"
            short = str(reason).replace(f"{cand['strategy']}/", "").replace(cand["strategy"], "").strip()
            if short not in skipped:
                skipped.append(short)
        diag = diagnose_pair_market(pair_name, frames, now, dict(strategies_status), pair_enabled=database.get_pair_strategy_status, mute_check=database.is_strategy_muted)
        chop_s = f"{diag['chop']:.1f}" if diag["chop"] is not None else "—"
        adx_s = f"{diag['adx']:.1f}" if diag["adx"] is not None else "—"
        rsi_s = f"{diag['rsi14']:.1f}" if diag["rsi14"] is not None else "—"
        msg = (
            f"📡 <b>{html.escape(pair_name)}</b>: зараз сигналів немає\n"
            f"📊 5m режим: CHOP <b>{chop_s}</b> · ADX <b>{adx_s}</b> · RSI14 <b>{rsi_s}</b> · Сесія: {localized_session_name(now)}\n"
            f"⚙️ Активних стратегій: <b>{diag['checked']}</b> (глоб.вимк: {diag['off_global']}, пара: {diag['off_pair']}, пауза: {diag.get('muted', 0)}, сесія: {diag['off_session']})"
        )
        if not raw_cands:
            msg += "\n📉 Причина: індикатори ще не сформували вхідний паттерн на закритій свічці."
        elif not cands:
            msg += f"\n⚖️ Причина: {html.escape(conf_reason)}"
        elif skipped:
            msg += "\n⏭ Відфільтровано: " + html.escape("; ".join(skipped[:3]))
        return msg
    except Exception:
        logger.exception("Помилка аналізу пари %s", pair_name)
        return f"❌ Помилка під час аналізу {html.escape(pair_name)}."


def _sent_since(chat_id, since, pair=None) -> int:
    return sum(1 for (c, p), ts in list(_LAST_SENT.items()) if c == chat_id and ts >= since and pair in (None, p))


def _scan_all_pairs(chat_id) -> int:
    _warm_scan_caches()
    with ThreadPoolExecutor(max_workers=4) as executor:
        return sum(bool(r) for r in executor.map(lambda item: analyze_single_pair(chat_id, item[0], item[1]), list(PAIRS_MAP.items())))


def _scan_done_keyboard(target):
    if target == "ALL":
        return InlineKeyboardMarkup([[InlineKeyboardButton("🔄 Повторити", callback_data="scan|all"), InlineKeyboardButton("🏠 Меню", callback_data="main_menu")]])
    return InlineKeyboardMarkup([[InlineKeyboardButton(f"🔄 Ще раз {target}", callback_data=f"scan|pair|{target}")], [InlineKeyboardButton("🔍 Радар", callback_data=f"check_go|{target}"), InlineKeyboardButton("⬅️ Пари", callback_data="scan|menu")]])


def _queue_cancel_keyboard(target):
    return InlineKeyboardMarkup([[InlineKeyboardButton("❌ Скасувати очікування", callback_data=f"qc|{target}")]])


def _run_manual_scan(chat_id, msg_id, target):
    key = (chat_id, target)
    label = "21 пара" if target == "ALL" else html.escape(target)
    pair_filter = None if target == "ALL" else target
    started = time.time()

    def edit(text, markup):
        try:
            bot.edit_message_text(chat_id=chat_id, message_id=msg_id, text=text, parse_mode="HTML", reply_markup=markup)
        except Exception as e:
            if "not modified" not in str(e).lower():
                logger.warning("Не вдалося оновити повідомлення скану: %s", e)

    def attempt():
        if _sent_since(chat_id, started, pair_filter):
            return True, f"✅ <b>{label}</b>: сигнал уже надіслано."
        if target == "ALL":
            count = _scan_all_pairs(chat_id)
            return count > 0, f"📡 Сканування 21 пари завершено · сигналів: <b>{count}</b>"
        text = analyze_single_pair_report(chat_id, target, PAIRS_MAP[target])
        return text.startswith("✅"), text

    def on_wait(close_ts):
        tz_label, tz_obj = SUPPORTED_TIMEZONES.get(_get_runtime_settings()["timezone"], SUPPORTED_TIMEZONES["Europe/Kyiv"])
        close_local = datetime.fromtimestamp(close_ts, tz_obj)
        edit(f"⏳ <b>{label}</b>: зараз умов немає.\nПеревіряю кожне закриття свічки до <b>{close_local:%H:%M} ({html.escape(tz_label)})</b> і надішлю сигнал, щойно він з'явиться.", _queue_cancel_keyboard(target))

    def on_done(found, text, waited):
        if waited and not found:
            text += "\n\n⌛ Очікування завершено, сигналу не з'явилось."
        edit(text, _scan_done_keyboard(target))

    try:
        if not signal_queue.run(key, _get_runtime_settings()["queue_wait"], attempt, on_wait, on_done):
            edit(f"⏳ <b>{label}</b>: уже чекаю на сигнал.", _queue_cancel_keyboard(target))
    except Exception:
        logger.exception("Помилка ручного скану %s", target)
        edit("❌ Помилка під час сканування.", _scan_done_keyboard(target))


def main_keyboard(chat_id):
    return ReplyKeyboardMarkup([
        [KeyboardButton("📡 Сигнал зараз"), KeyboardButton("🤖 Автоскан ON" if chat_id in AUTO_SCAN_CHATS else "🤖 Автоскан OFF")],
        [KeyboardButton("🔥 Скринер пар"), KeyboardButton("🔍 Радар пари")],
        [KeyboardButton("📒 Щоденник"), KeyboardButton("📊 Статистика")],
        [KeyboardButton("🧪 Бектест"), KeyboardButton("🎛 Налаштування"), KeyboardButton("⚙️ Стратегії")],
    ], resize_keyboard=True)


def inline_main_keyboard(chat_id):
    auto_lbl = "🤖 Автоскан: ON" if chat_id in AUTO_SCAN_CHATS else "🤖 Автоскан: OFF"
    return InlineKeyboardMarkup([
        [InlineKeyboardButton("📡 Сигнал зараз (пара / всі)", callback_data="scan|menu")],
        [InlineKeyboardButton("🔍 Радар пари (S/R)", callback_data="check_menu"), InlineKeyboardButton("🧪 Повний бектест", callback_data="fbt_menu")],
        [InlineKeyboardButton("📒 Щоденник", callback_data="jrn|menu"), InlineKeyboardButton("📊 Статистика", callback_data="stats|all")],
        [InlineKeyboardButton("⏳ Активні угоди", callback_data="active_refresh")],
        [InlineKeyboardButton("🎛 Усі налаштування", callback_data="settings|main"), InlineKeyboardButton(f"⚙️ Стратегії ({len(STRATEGIES_META)})", callback_data="cat|MAIN")],
        [InlineKeyboardButton(auto_lbl, callback_data="autoscan_tog")],
    ])


def stats_keyboard():
    return InlineKeyboardMarkup([
        [InlineKeyboardButton(title, callback_data="stats|" + period) for period, title in PERIODS.items()],
        [InlineKeyboardButton("📋 Матриця Пара×Страт", callback_data="stats_matrix"), InlineKeyboardButton("📊 Рейтинг (% WR)", callback_data="ranks|0")],
        [InlineKeyboardButton("🕒 По годинах (UTC)", callback_data="stats_hours"), InlineKeyboardButton("🎛 По режимах", callback_data="stats_presets")],
        [InlineKeyboardButton("👻 Тіньовий лог", callback_data="shadow_stats"), InlineKeyboardButton("🧹 Очистити статистику", callback_data="stats_clear_ask")],
        [InlineKeyboardButton("🏠 Меню", callback_data="main_menu")],
    ])


def clear_stats_confirm_keyboard():
    return InlineKeyboardMarkup([[InlineKeyboardButton("✅ Так, очистити все", callback_data="stats_clear_confirm"), InlineKeyboardButton("❌ Скасувати", callback_data="stats|all")]])


def db_reset_confirm_keyboard():
    return InlineKeyboardMarkup([[InlineKeyboardButton("🔥 ТАК, ОБНУЛИТИ БД + КОНФІГ", callback_data="db_reset_confirm"), InlineKeyboardButton("❌ Скасувати", callback_data="settings|main")]])


def active_keyboard():
    return InlineKeyboardMarkup([[InlineKeyboardButton("🔄 Оновити ціни (Live)", callback_data="active_refresh")], [InlineKeyboardButton("🏠 Головне меню", callback_data="main_menu")]])


def scan_keyboard():
    buttons = [[InlineKeyboardButton("🌐 Сканувати всі 21 пару", callback_data="scan|all")]]
    row = []
    for pair in PAIRS_MAP:
        row.append(InlineKeyboardButton(pair, callback_data=f"scan|pair|{pair}"))
        if len(row) == 3:
            buttons.append(row)
            row = []
    if row:
        buttons.append(row)
    buttons.append([InlineKeyboardButton("🔍 Радар пари", callback_data="check_menu"), InlineKeyboardButton("🏠 Меню", callback_data="main_menu")])
    return InlineKeyboardMarkup(buttons)


def check_pairs_keyboard():
    buttons, row = [[InlineKeyboardButton("🔥 Топ-5 пар зараз (Скринер)", callback_data="check_screener")]], []
    for pair in PAIRS_MAP:
        row.append(InlineKeyboardButton(pair, callback_data=f"check_go|{pair}"))
        if len(row) == 3:
            buttons.append(row)
            row = []
    if row:
        buttons.append(row)
    buttons.append([InlineKeyboardButton("🏠 Головне меню", callback_data="main_menu")])
    return InlineKeyboardMarkup(buttons)


def settings_menu_keyboard(rt=None):
    rt = rt or _get_runtime_settings()
    wr_pct, pr_pct = int(round(rt["wr_threshold"] * 100)), int(round(rt["prune_threshold"] * 100))
    src_lbl = "Dukascopy" if rt["bt_source"] == "dukascopy" else "Yahoo"
    cur_preset = _detect_preset(rt)
    preset_row = [
        InlineKeyboardButton((f"• {p['label']} •" if cur_preset == pk else p["label"]), callback_data=f"set_preset|{pk}")
        for pk, p in SETTINGS_PRESETS.items()
    ]
    ai_lbl = {"on": "Увімк", "antitilt": "Анти-тілт", "off": "Вимк"}.get(rt.get("ai_mode", "on"), "Увімк")
    return InlineKeyboardMarkup([
        preset_row,
        [InlineKeyboardButton(f"🎯 Відбір: ≥{rt['min_confidence']}% · Магніт {'ON' if rt['sr_require_near'] else 'OFF'}", callback_data="settings|selection")],
        [InlineKeyboardButton(f"🧩 Збіг: {rt['conflict_mode']} ≥{rt['confluence_threshold']:.1f}", callback_data="settings|confluence"), InlineKeyboardButton(f"⏱ Експ.: {rt['expiry_mode']}", callback_data="settings|expiry")],
        [InlineKeyboardButton(f"🧪 Бектест: {src_lbl} {rt['bt_days']}д", callback_data="settings|lab"), InlineKeyboardButton(f"🛡 Авто-стоп: <{wr_pct}%", callback_data="settings|thresholds")],
        [InlineKeyboardButton(f"🌐 Сесії, Графік і Пауза (±{rt['news_blackout_mins']}хв)", callback_data="settings|filters")],
        [InlineKeyboardButton(f"⚙️ Стратегії ({len(STRATEGIES_META)})", callback_data="cat|MAIN"), InlineKeyboardButton("🎯 По парах", callback_data="pairs")],
        [InlineKeyboardButton("🔀 Увімк / Вимк і черга сигналу", callback_data="settings|toggles")],
        [InlineKeyboardButton("🌍 Огляд ринку", callback_data="v20|menu"), InlineKeyboardButton(f"🧠 ШІ: {ai_lbl}", callback_data="tog_ai_mode")],
        [InlineKeyboardButton("⚙️ Система", callback_data="settings|system")],
        [InlineKeyboardButton("🏠 Головне меню", callback_data="main_menu")],
    ])


def toggles_keyboard(rt=None):
    rt = rt or _get_runtime_settings()
    approved_count = len(_approved_info()["items"])
    rows = [
        [InlineKeyboardButton(("✅ " if rt[key] else "❌ ") + title + (f" ({approved_count})" if key == "approved_only" else ""), callback_data=f"tgl|{key}")]
        for key, (title, _) in TOGGLES.items()
    ]
    wait = rt["queue_wait"]
    rows.append([InlineKeyboardButton("⏳ Черга ручного сигналу:", callback_data="noop")])
    rows.append([InlineKeyboardButton(f"• {name} •" if wait == value else name, callback_data=f"set_queue|{value}") for value, name in ((0, "Вимк"), (5, "до 5 хв"), (15, "до 15 хв"))])
    rows.append([InlineKeyboardButton("⬅️ Назад до налаштувань", callback_data="settings|main")])
    return InlineKeyboardMarkup(rows)


def full_backtest_keyboard(rt=None):
    rt = rt or _get_runtime_settings()
    cur = str(rt["bt_delay"])
    return InlineKeyboardMarkup([
        [InlineKeyboardButton("⏱ Затримка входу, секунд:", callback_data="noop")],
        [InlineKeyboardButton(f"• {d} •" if d == cur else d, callback_data=f"fbt_delay|{d}") for d in BT_DELAYS],
        [InlineKeyboardButton(f"📅 {rt['bt_days']}д · {BT_TIER_SHORT.get(rt.get('bt_tier', 'v24'), 'WR≥50%')} · WF {'ON' if rt.get('bt_wf_mode', True) else 'OFF'} (змінити)", callback_data="settings|lab")],
        [InlineKeyboardButton(f"▶️ Запустити бектест ({len(STRATEGIES_META)} стратегій · окремо)", callback_data="fbt_run")],
        [InlineKeyboardButton(("✅ " if rt["approved_only"] else "❌ ") + f"Лише перевірені ({len(_approved_info()['items'])})", callback_data="tgl|approved_only")],
        [InlineKeyboardButton(f"🎯 Застосувати ТОП-сегменти ({len(_approved_info()['items'])})", callback_data="apply_approved")],
        [InlineKeyboardButton("🏠 Меню", callback_data="main_menu")],
    ])


def _full_backtest_text(rt=None):
    rt = rt or _get_runtime_settings()
    info = _approved_info()
    saved = f"{len(info['items'])} (від {info['created']} UTC)" if info["created"] else "бектест ще не запускався"
    return (
        "🧪 <b>Повний бектест (як наживо)</b>\n"
        "21 пара, ваші увімкнені стратегії та налаштування: консенсус, S/R, паузи, ліміт на валюту.\n"
        f"Угода відкривається через <b>{rt['bt_delay']} с</b> після закриття свічки.\n"
        "Дані: Dukascopy, 1 хв. Розрахунок може тривати 30–60 хв і більше; живі сигнали в цей час працюють.\n"
        f"Список перевірених пара+стратегія: <b>{saved}</b>"
    )


def _toggles_text():
    return (
        "🔀 <b>Увімкнення та вимкнення</b>\n"
        "✅ — працює, ❌ — вимкнено. Натисніть, щоб змінити.\n"
        "<b>Черга:</b> якщо при ручному запуску сигналу немає, бот чекає найближчого закриття свічки 5 або 15 хв.\n"
        "<b>Лише перевірені:</b> сигнали тільки по парах+стратегіях зі списку повного бектесту. Якщо список порожній, сигналів не буде."
    )


def system_settings_keyboard(rt=None):
    rt = rt or _get_runtime_settings()
    tz_lbl = SUPPORTED_TIMEZONES.get(rt["timezone"], ("Київ",))[0]
    return InlineKeyboardMarkup([
        [InlineKeyboardButton("🩺 Діагностика", callback_data="sys|health"), InlineKeyboardButton("🎯 Калібрування", callback_data="sys|calib")],
        [InlineKeyboardButton("📤 Експорт CSV", callback_data="sys|export"), InlineKeyboardButton(f"🕒 Час: {tz_lbl}", callback_data="settings|tz")],
        [InlineKeyboardButton("♻️ Скидання бота", callback_data="db_reset_ask")],
        [InlineKeyboardButton("⬅️ Назад", callback_data="settings|main")],
    ])


def lab_settings_keyboard(rt=None):
    rt = rt or _get_runtime_settings()
    src, days = rt["bt_source"], rt["bt_days"]
    tier = rt.get("bt_tier", "v24")
    wf_on = bool(rt.get("bt_wf_mode", True))
    mtf_on = bool(rt.get("bt_mtf_cp", True))
    return InlineKeyboardMarkup([
        [
            InlineKeyboardButton(("• Dukascopy •" if src == "dukascopy" else "Dukascopy"), callback_data="set_bt_src|dukascopy"),
            InlineKeyboardButton(("• Yahoo •" if src == "yahoo" else "Yahoo"), callback_data="set_bt_src|yahoo"),
        ],
        [
            InlineKeyboardButton(("• 30д •" if days == 30 else "30д"), callback_data="set_bt_days|30"),
            InlineKeyboardButton(("• 90д •" if days == 90 else "90д"), callback_data="set_bt_days|90"),
            InlineKeyboardButton(("• 180д •" if days == 180 else "180д"), callback_data="set_bt_days|180"),
            InlineKeyboardButton(("• 365д •" if days == 365 else "365д"), callback_data="set_bt_days|365"),
        ],
        [
            InlineKeyboardButton((f"• {BT_TIER_SHORT[t]} •" if tier == t else BT_TIER_SHORT[t]), callback_data=f"set_bt_tier|{t}")
            for t in ("v24", "med", "lb50")
        ],
        [
            InlineKeyboardButton((f"• {BT_TIER_SHORT[t]} •" if tier == t else BT_TIER_SHORT[t]), callback_data=f"set_bt_tier|{t}")
            for t in ("oos57",)
        ],
        [
            InlineKeyboardButton(("✅ WF + Експ≤4г" if wf_on else "❌ WF + Експ≤4г"), callback_data="tgl_bt_wf"),
            InlineKeyboardButton(("✅ Мульти-ТФ CP" if mtf_on else "❌ Мульти-ТФ CP"), callback_data="tgl_bt_mtf"),
        ],
        [InlineKeyboardButton("▶️ Запустити бектест V28.3 (164 + MTF + DYN)", callback_data="fbt_run")],
        [InlineKeyboardButton("⬅️ Назад до налаштувань", callback_data="settings|main")],
    ])

def thresholds_keyboard(rt=None):
    rt = rt or _get_runtime_settings()
    cur, pcur = int(round(rt["wr_threshold"] * 100)), int(round(rt["prune_threshold"] * 100))
    auto_on = "✅ Авто-вимкнення: ON" if strategies_status.get("auto_disable_49", True) else "❌ Авто-вимкнення: OFF"
    return InlineKeyboardMarkup([
        [InlineKeyboardButton(auto_on, callback_data="ftog|auto_disable_49")],
        [InlineKeyboardButton((f"• Авто {v}% •" if cur == v else f"Авто {v}%"), callback_data=f"set_wr|{v}") for v in (45, 48, 52)],
        [InlineKeyboardButton((f"• Авто {v}% •" if cur == v else f"Авто {v}%"), callback_data=f"set_wr|{v}") for v in (54, 55)],
        [InlineKeyboardButton((f"• Відсів {v}% •" if pcur == v else f"Відсів {v}%"), callback_data=f"set_prune|{v}") for v in (40, 45, 49, 52)],
        [InlineKeyboardButton("⬅️ Назад до налаштувань", callback_data="settings|main")],
    ])


def confluence_keyboard(rt=None):
    rt = rt or _get_runtime_settings()
    c_mod, c_th = rt["conflict_mode"], rt["confluence_threshold"]
    buttons = [[InlineKeyboardButton(("✅ " if c_mod == k else "") + title, callback_data=f"set_cmod|{k}")] for k, title in CONFLUENCE_MODES.items()]
    buttons.append([InlineKeyboardButton((f"• {v} •" if abs(c_th - v) < 0.05 else str(v)), callback_data=f"set_conf|{v}") for v in (1.0, 1.5, 2.0)])
    buttons.append([InlineKeyboardButton((f"• {v} •" if abs(c_th - v) < 0.05 else str(v)), callback_data=f"set_conf|{v}") for v in (2.5, 3.0)])
    buttons.append([InlineKeyboardButton("⬅️ Назад до налаштувань", callback_data="settings|main")])
    return InlineKeyboardMarkup(buttons)


def expiry_keyboard(rt=None):
    rt = rt or _get_runtime_settings()
    buttons = [[InlineKeyboardButton(("✅ " if rt["expiry_mode"] == k else "") + title, callback_data=f"set_emod|{k}")] for k, title in EXPIRY_MODES.items()]
    buttons.append([InlineKeyboardButton("⬅️ Назад до налаштувань", callback_data="settings|main")])
    return InlineKeyboardMarkup(buttons)


def filters_keyboard(rt=None):
    rt = rt or _get_runtime_settings()
    nm = rt["news_blackout_mins"]
    sched = rt.get("autoscan_schedule", "24_5")
    cd_lim = int(rt.get("loss_cooldown_limit", 2))
    return InlineKeyboardMarkup([
        [
            InlineKeyboardButton(("✅ " if strategies_status.get("session_filter", True) else "❌ ") + "Сесії", callback_data="ftog|session_filter"),
            InlineKeyboardButton(("✅ " if strategies_status.get("regime_filter", True) else "❌ ") + "Режим", callback_data="ftog|regime_filter"),
        ],
        [InlineKeyboardButton((f"• ±{v}хв •" if nm == v else f"±{v}хв"), callback_data=f"set_news|{v}") for v in (5, 15, 30)],
        [
            InlineKeyboardButton(("• 🕗 08:00–22:30 •" if sched == "day_window" else "🕗 08:00–22:30"), callback_data="set_as_sched|day_window"),
            InlineKeyboardButton(("• ☀️ Лондон+НЙ •" if sched == "active_sessions" else "☀️ Лондон+НЙ"), callback_data="set_as_sched|active_sessions"),
            InlineKeyboardButton(("• 🌙 24/5 •" if sched == "24_5" else "🌙 24/5"), callback_data="set_as_sched|24_5"),
        ],
        [InlineKeyboardButton("⏱ Авто-скан старт після свічки:", callback_data="noop")],
        [
            InlineKeyboardButton(("• ⚡ :01с •" if int(rt.get("autoscan_offset_sec", 1)) == 1 else "⚡ :01с"), callback_data="set_as_off|1"),
            InlineKeyboardButton(("• ⚖️ :03с •" if int(rt.get("autoscan_offset_sec", 1)) == 3 else "⚖️ :03с"), callback_data="set_as_off|3"),
            InlineKeyboardButton(("• 🛡 :05с •" if int(rt.get("autoscan_offset_sec", 1)) == 5 else "🛡 :05с"), callback_data="set_as_off|5"),
        ],
        [
            InlineKeyboardButton(("• ❄️ Без паузи •" if cd_lim == 0 else "❄️ Без паузи"), callback_data="set_cd|0|30"),
            InlineKeyboardButton(("• 2 LOSS→30хв •" if cd_lim == 2 else "2 LOSS→30хв"), callback_data="set_cd|2|30"),
            InlineKeyboardButton(("• 3 LOSS→60хв •" if cd_lim == 3 else "3 LOSS→60хв"), callback_data="set_cd|3|60"),
        ],
        [InlineKeyboardButton("⬅️ Назад до налаштувань", callback_data="settings|main")],
    ])


def selection_keyboard(rt=None):
    rt = rt or _get_runtime_settings()
    return InlineKeyboardMarkup([
        [
            InlineKeyboardButton(("• Всі (0%) •" if rt["min_confidence"] == 0 else "Всі (0%)"), callback_data="set_minconf|0"),
            InlineKeyboardButton(("• ≥62% 🟢 •" if rt["min_confidence"] == 62 else "≥62% 🟢"), callback_data="set_minconf|62"),
            InlineKeyboardButton(("• ≥76% 🔥 •" if rt["min_confidence"] == 76 else "≥76% 🔥"), callback_data="set_minconf|76"),
        ],
        [InlineKeyboardButton(("✅ " if rt["sr_require_near"] else "❌ ") + "S/R Магніт (лише біля рівня)", callback_data="tog_sr_near")],
        [InlineKeyboardButton("⬅️ Назад до налаштувань", callback_data="settings|main")],
    ])


def tz_keyboard(rt=None):
    rt = rt or _get_runtime_settings()
    buttons = [[InlineKeyboardButton(("✅ " if rt["timezone"] == k else "") + f"{label} ({k})", callback_data=f"set_tz|{k}")] for k, (label, _) in SUPPORTED_TIMEZONES.items()]
    buttons.append([InlineKeyboardButton("⬅️ Назад до налаштувань", callback_data="settings|main")])
    return InlineKeyboardMarkup(buttons)


def pairs_keyboard(auto_map=None):
    auto_map = auto_map or {}
    rows, row = [], []
    for pair in PAIRS_MAP:
        has_auto = any(st == "PAIR" and p == pair for (st, p, _) in auto_map)
        row.append(InlineKeyboardButton(("⚠️ " + pair) if has_auto else pair, callback_data="pair|" + pair))
        if len(row) == 3:
            rows.append(row)
            row = []
    if row:
        rows.append(row)
    rows.append([InlineKeyboardButton("▶️ Зняти паузи з пар", callback_data="v20|mute_reset")])
    rows.append([InlineKeyboardButton("⬅️ Назад", callback_data="cat|MAIN")])
    return InlineKeyboardMarkup(rows)


def auto_disabled_keyboard(items, page: int = 0, per_page: int = 12):
    all_items = list(items) if isinstance(items, (list, tuple)) else []
    total_pages = max(1, (len(all_items) + per_page - 1) // per_page)
    page = max(0, min(page, total_pages - 1))
    buttons = []
    for it in all_items[page * per_page : (page + 1) * per_page]:
        key, wr = it["strategy_key"], float(it.get("win_rate") or 0.0) * 100.0
        if it["scope_type"] == "GLOBAL":
            buttons.append([InlineKeyboardButton(f"🔓 Глоб: {key} ({wr:.0f}%)", callback_data=f"autodis_en|G|{key}")])
        else:
            p = it["pair_name"]
            buttons.append([InlineKeyboardButton(f"🔓 {p}: {key} ({wr:.0f}%)", callback_data=f"autodis_en|P|{p}|{key}")])
    if total_pages > 1:
        nav = []
        if page > 0:
            nav.append(InlineKeyboardButton("⬅️ Попер.", callback_data=f"autodis_list|{page - 1}"))
        nav.append(InlineKeyboardButton(f"{page + 1}/{total_pages}", callback_data="noop"))
        if page < total_pages - 1:
            nav.append(InlineKeyboardButton("Наст. ➡️", callback_data=f"autodis_list|{page + 1}"))
        buttons.append(nav)
    buttons.append([InlineKeyboardButton("⬅️ Назад", callback_data="cat|MAIN")])
    return InlineKeyboardMarkup(buttons)


def _get_prunable_and_disabled(wr_summary: dict, prune_th: float, min_tr: int) -> list[tuple[str, str]]:
    out = []
    for sk, meta in STRATEGIES_META.items():
        d = wr_summary.get(sk) or {}
        tot, wr = int(d.get("total") or 0), d.get("wr")
        is_weak = (wr is not None and tot >= min_tr and (wr / 100.0) < prune_th)
        if is_weak or not strategies_status.get(sk, True):
            tag = f"{wr:.0f}%·{tot}" if wr is not None else "вимк"
            out.append((sk, f"🗑 {meta['title']} [{tag}]"))
    return out


def delete_strategies_keyboard(wr_summary: dict | None = None, page: int = 0, per_page: int = 10, rt: dict | None = None):
    rt = rt or _get_runtime_settings()
    if wr_summary is None:
        wr_summary = database.get_strategy_winrate_summary()
    pr_th, min_tr = rt["prune_threshold"], rt["prune_min_trades"]
    candidates = _get_prunable_and_disabled(wr_summary, pr_th, min_tr)
    deleted_cnt = len(load_deleted_strategies())

    total_pages = max(1, (len(candidates) + per_page - 1) // per_page)
    page = max(0, min(page, total_pages - 1))
    buttons = [[InlineKeyboardButton(f"🔥 Видалити ВСІ відсіяні (<{pr_th * 100:.0f}%)", callback_data="del_pruned_ask")]]
    for sk, lbl in candidates[page * per_page : (page + 1) * per_page]:
        buttons.append([InlineKeyboardButton(lbl, callback_data=f"del_one|{sk}")])
    if total_pages > 1:
        nav = []
        if page > 0:
            nav.append(InlineKeyboardButton("⬅️", callback_data=f"del_menu|{page - 1}"))
        nav.append(InlineKeyboardButton(f"{page + 1}/{total_pages}", callback_data="noop"))
        if page < total_pages - 1:
            nav.append(InlineKeyboardButton("➡️", callback_data=f"del_menu|{page + 1}"))
        buttons.append(nav)
    if deleted_cnt:
        buttons.append([InlineKeyboardButton(f"♻️ Відновити видалені ({deleted_cnt})", callback_data="del_restore_ask")])
    buttons.append([InlineKeyboardButton("⬅️ До стратегій", callback_data="cat|MAIN"), InlineKeyboardButton("🏠 Меню", callback_data="main_menu")])
    return InlineKeyboardMarkup(buttons)


def strategy_keyboard(category=None, pair=None, auto_map=None, page: int = 0, per_page: int = 10, wr_summary: dict | None = None):
    if auto_map is None:
        try:
            raw_map = database.get_auto_disabled_map()
            auto_map = raw_map if isinstance(raw_map, dict) else {}
        except Exception:
            auto_map = {}
    if wr_summary is None:
        try:
            wr_summary = database.get_strategy_winrate_summary(pair_filter=pair)
        except Exception:
            wr_summary = {}

    if pair and category and category in STRATEGY_CATEGORIES:
        cat_items = [(k, m) for k, m in STRATEGIES_META.items() if m["category"] == category]
        total_pages = max(1, (len(cat_items) + per_page - 1) // per_page)
        page = max(0, min(page, total_pages - 1))
        buttons = []
        for key, meta in cat_items[page * per_page : (page + 1) * per_page]:
            enabled = database.get_pair_strategy_status(pair, key)
            auto_rec = auto_map.get(("PAIR", pair, key))
            mark = "⛔ " if (auto_rec and not enabled) else ("✅ " if enabled else "❌ ")
            wr_tag = format_wr_tag(wr_summary.get(key))
            _ttl = meta["title"] if len(meta["title"]) <= 24 else meta["title"][:23] + "…"
            buttons.append([InlineKeyboardButton(f"{mark}{_ttl} {wr_tag}", callback_data=f"pair_toggle|{pair}|{key}|{page}")])
        if total_pages > 1:
            nav = []
            if page > 0:
                nav.append(InlineKeyboardButton("⬅️", callback_data=f"pcat|{pair}|{category}|{page - 1}"))
            nav.append(InlineKeyboardButton(f"Стор. {page + 1}/{total_pages}", callback_data="noop"))
            if page < total_pages - 1:
                nav.append(InlineKeyboardButton("➡️", callback_data=f"pcat|{pair}|{category}|{page + 1}"))
            buttons.append(nav)
        buttons.append([
            InlineKeyboardButton("✅ Увімкнути групу", callback_data=f"pcat_all|{pair}|{category}|1"),
            InlineKeyboardButton("❌ Вимкнути групу", callback_data=f"pcat_all|{pair}|{category}|0"),
        ])
        buttons.append([InlineKeyboardButton("⬅️ До категорій пари", callback_data=f"pair|{pair}")])
        return InlineKeyboardMarkup(buttons)

    if pair:
        buttons = []
        for cat_key, cat_title in STRATEGY_CATEGORIES.items():
            cat_keys = [k for k, m in STRATEGIES_META.items() if m["category"] == cat_key]
            if not cat_keys:
                continue
            enabled_cnt = sum(1 for k in cat_keys if database.get_pair_strategy_status(pair, k))
            has_auto = any(("PAIR", pair, k) in auto_map for k in cat_keys)
            wrs = [wr_summary[k]["wr"] for k in cat_keys if k in wr_summary and wr_summary[k].get("wr") is not None]
            avg_s = f"|{sum(wrs) / len(wrs):.0f}%" if wrs else ""
            warn = " ⛔" if has_auto else ""
            buttons.append([InlineKeyboardButton(f"{cat_title} [{enabled_cnt}/{len(cat_keys)}{avg_s}]{warn}", callback_data=f"pcat|{pair}|{cat_key}|0")])
        buttons.append([
            InlineKeyboardButton("✅ Увімкнути всі для пари", callback_data=f"pair_all|{pair}|1"),
            InlineKeyboardButton("❌ Вимкнути всі", callback_data=f"pair_all|{pair}|0"),
        ])
        buttons.append([InlineKeyboardButton("⬅️ Назад до пар", callback_data="pairs")])
        return InlineKeyboardMarkup(buttons)

    if category and category in STRATEGY_CATEGORIES:
        cat_items = [(k, m) for k, m in STRATEGIES_META.items() if m["category"] == category]
        total_pages = max(1, (len(cat_items) + per_page - 1) // per_page)
        page = max(0, min(page, total_pages - 1))
        buttons = []
        for key, meta in cat_items[page * per_page : (page + 1) * per_page]:
            enabled = strategies_status.get(key, False)
            auto_rec = auto_map.get(("GLOBAL", "*", key))
            mark = "⛔ " if (auto_rec and not enabled) else ("✅ " if enabled else "❌ ")
            wr_tag = format_wr_tag(wr_summary.get(key))
            _ttl = meta["title"] if len(meta["title"]) <= 24 else meta["title"][:23] + "…"
            buttons.append([InlineKeyboardButton(f"{mark}{_ttl} {wr_tag}", callback_data=f"toggle|{key}|{page}")])
        if total_pages > 1:
            nav = []
            if page > 0:
                nav.append(InlineKeyboardButton("⬅️", callback_data=f"cat|{category}|{page - 1}"))
            nav.append(InlineKeyboardButton(f"Стор. {page + 1}/{total_pages}", callback_data="noop"))
            if page < total_pages - 1:
                nav.append(InlineKeyboardButton("➡️", callback_data=f"cat|{category}|{page + 1}"))
            buttons.append(nav)
        buttons.append([
            InlineKeyboardButton("✅ Увімкнути групу", callback_data=f"cat_all|{category}|1"),
            InlineKeyboardButton("❌ Вимкнути групу", callback_data=f"cat_all|{category}|0"),
        ])
        buttons.append([InlineKeyboardButton("⬅️ Назад", callback_data="cat|MAIN")])
        return InlineKeyboardMarkup(buttons)

    buttons = []
    for cat_key, cat_title in STRATEGY_CATEGORIES.items():
        cat_keys = [k for k, m in STRATEGIES_META.items() if m["category"] == cat_key]
        if not cat_keys:
            continue
        enabled_cnt = sum(1 for k in cat_keys if strategies_status.get(k, False))
        has_auto = any(("GLOBAL", "*", k) in auto_map for k in cat_keys)
        wrs = [wr_summary[k]["wr"] for k in cat_keys if k in wr_summary and wr_summary[k].get("wr") is not None]
        avg_s = f"|{sum(wrs) / len(wrs):.0f}%" if wrs else ""
        warn = " ⛔" if has_auto else ""
        buttons.append([InlineKeyboardButton(f"{cat_title} [{enabled_cnt}/{len(cat_keys)}{avg_s}]{warn}", callback_data=f"cat|{cat_key}|0")])
    for f_key, f_title in GLOBAL_FILTERS.items():
        mark = "✅ " if strategies_status.get(f_key, False) else "❌ "
        buttons.append([InlineKeyboardButton(mark + f_title, callback_data=f"toggle|{f_key}|0")])
    buttons.append([
        InlineKeyboardButton("🎯 По парах", callback_data="pairs"),
        InlineKeyboardButton("📊 Рейтинг % WR", callback_data="ranks|0"),
    ])
    buttons.append([
        InlineKeyboardButton(f"🚫 Авто-вимк [{len(auto_map)}]", callback_data="autodis_list|0"),
        InlineKeyboardButton("🗑 Видалення слабких", callback_data="del_menu|0"),
    ])
    buttons.append([InlineKeyboardButton("🎛 Налаштування", callback_data="settings|main"), InlineKeyboardButton("🏠 Меню", callback_data="main_menu")])
    return InlineKeyboardMarkup(buttons)


def _settings_summary_text(rt=None):
    rt = rt or _get_runtime_settings()
    src_lbl = "Dukascopy" if rt["bt_source"] == "dukascopy" else "Yahoo"
    cur_p = _detect_preset(rt)
    p_lbl = SETTINGS_PRESETS[cur_p]["label"] if cur_p else "🔧 Ручний"
    sched_lbl = {"day_window": "08:00–22:30 (Пн–Пт)", "active_sessions": "Лондон + НЙ", "24_5": "24/5"}.get(rt.get("autoscan_schedule", "day_window"), "08:00–22:30 (Пн–Пт)")
    cd_lim = int(rt.get("loss_cooldown_limit", 2))
    cd_lbl = "вимкнено" if cd_lim == 0 else f"після {cd_lim} LOSS ({rt.get('loss_cooldown_mins', 30)} хв)"
    ai_lbl = {"on": "Увімк (чат + скріншоти)", "antitilt": "Тільки анти-тілт", "off": "Вимк"}.get(rt.get("ai_mode", "on"), "Увімк")
    return (
        "🎛 <b>Налаштування бота</b>\n"
        f"• Профіль: <b>{p_lbl}</b> · Активних стратегій: <b>{len(STRATEGIES_META)}</b> (видалено: {len(load_deleted_strategies())})\n"
        f"• Сигнали: збіг <b>{rt['conflict_mode']} ≥{rt['confluence_threshold']:.1f}</b> · впевненість <b>≥{rt['min_confidence']}%</b> · Магніт <b>{'ON' if rt['sr_require_near'] else 'OFF'}</b>\n"
        f"• Бектест: <b>{src_lbl} {rt['bt_days']}д</b> (затримка {rt['bt_delay']}с)\n"
        f"• Захист: авто-стоп <b>&lt;{rt['wr_threshold'] * 100:.0f}%</b> · пауза <b>{cd_lbl}</b> · графік <b>{sched_lbl}</b>\n"
        f"• ШІ-помічник: <b>{ai_lbl}</b> · Новини: <b>±{rt['news_blackout_mins']} хв ({'ON' if rt['news_filter'] else 'OFF'})</b>"
    )


def _build_pair_radar(pair_name):
    rt = _get_runtime_settings()
    ticker = PAIRS_MAP[pair_name]
    yahoo = normalize_yahoo_ticker(ticker, pair_name)
    df_5m = fetch_5m(ticker, yahoo)
    frames = build_mtf_frames(ticker, yahoo, df_5m, include_all_tfs=True)
    now = get_utc_now()
    diag = diagnose_pair_market(pair_name, frames, now, dict(strategies_status), pair_enabled=database.get_pair_strategy_status, mute_check=database.is_strategy_muted)
    news_st = is_high_impact_news_time(pair_name, blackout_mins=rt["news_blackout_mins"])
    upcoming = get_upcoming_news(pair_name, hours=12)
    live_rows = database.get_detailed_pair_strategy_stats(ticker_filter=ticker)
    bt_rows = database.get_backtest_results(pair_filter=pair_name)
    fh_lp = get_live_price(ticker)
    bq_lp = (fetch_biquote_quote(pair_name, allow_stale=False) if (not fh_lp and BIQUOTE_ENABLED) else None)
    lp = fh_lp or bq_lp
    feed_tag = "Finnhub WS" if fh_lp else ("Biquote" if bq_lp else "Yahoo")
    sr_plan = sr_levels.analyze_pair_sr(pair_name, frames.get("5m"), frames.get("15m"), frames.get("60m"), live_price=lp)
    sig_prev = preview_pair_signals(pair_name, frames, now, dict(strategies_status), pair_enabled=database.get_pair_strategy_status)
    app_info = _approved_info()
    app_for_pair = [k for p, k in app_info.get("items", []) if p == pair_name]
    return pair_radar_text(
        diag, news_st, upcoming, live_rows, bt_rows, live_price=lp, payout=rt["payout"],
        wr_threshold=rt["wr_threshold"], sr_plan=sr_plan, signal_preview=sig_prev, feed_tag=feed_tag,
        tz_name=rt["timezone"], approved_strats=app_for_pair, best_exp_min=app_info.get("best_exp_min", {}),
    )


def _build_radar_screener():
    _warm_scan_caches()
    rt = _get_runtime_settings()
    now = get_utc_now()
    app_info = _approved_info()
    approved_by_pair: dict[str, list[str]] = {}
    for _ap, _ak in app_info.get("items", []):
        approved_by_pair.setdefault(_ap, []).append(_ak)
    results = []
    def _eval_one(pair_name, ticker):
        try:
            if _news_block(pair_name, rt)[0]:
                return None
            yahoo = normalize_yahoo_ticker(ticker, pair_name)
            df_5m = fetch_5m(ticker, yahoo)
            if df_5m is None or df_5m.empty:
                return None
            frames = build_mtf_frames(ticker, yahoo, df_5m, include_all_tfs=False)
            diag = diagnose_pair_market(pair_name, frames, now, dict(strategies_status), pair_enabled=database.get_pair_strategy_status)
            lp = get_live_price(ticker) or (fetch_biquote_quote(pair_name, allow_stale=False) if BIQUOTE_ENABLED else None)
            sr_plan = sr_levels.analyze_pair_sr(pair_name, frames.get("5m"), frames.get("15m"), frames.get("60m"), live_price=lp)
            if not sr_plan.get("ok"):
                return None
            sig_prev = preview_pair_signals(pair_name, frames, now, dict(strategies_status), pair_enabled=database.get_pair_strategy_status)
            cs, ps = len(sig_prev.get("call_strats") or []), len(sig_prev.get("put_strats") or [])
            if cs > ps and cs > 0:
                votes = f"{cs} за CALL"
            elif ps > cs and ps > 0:
                votes = f"{ps} за PUT"
            elif cs or ps:
                votes = f"{cs} CALL / {ps} PUT"
            else:
                votes = ""
            rd = sr_plan.get("readiness", "WAIT")
            rd_rank = 2 if rd == "GO" else (1 if rd == "NEAR" else 0)
            dist_atr = sr_plan.get("best_dist_atr")
            score = rd_rank * 10.0 + (cs + ps) * 1.5 - (dist_atr if dist_atr is not None else 2.0)
            return {
                "pair": pair_name,
                "readiness": rd,
                "dir": sr_plan.get("recommended_direction"),
                "exp": sr_plan.get("recommended_exp"),
                "dist_atr": dist_atr,
                "dist_pts": sr_plan.get("best_dist_pts"),
                "chop": diag.get("chop") or 50.0,
                "adx": diag.get("adx") or 20.0,
                "votes": votes,
                "approved_cnt": len(approved_by_pair.get(pair_name, [])),
                "approved_top": approved_by_pair.get(pair_name, [])[:3],
                "approved_hits": [s for s in ((sig_prev.get("call_strats") or []) + (sig_prev.get("put_strats") or [])) if s in set(approved_by_pair.get(pair_name, []))],
                "desc": sr_plan.get("setup_desc", ""),
                "score": score,
                "df_5m": frames.get("5m"),
                "sr_plan": sr_plan,
                "lp": lp,
            }
        except Exception:
            return None
    with ThreadPoolExecutor(max_workers=4) as ex:
        for res in ex.map(lambda kv: _eval_one(kv[0], kv[1]), PAIRS_MAP.items()):
            if res is not None:
                results.append(res)
    results = [r for r in results if r.get("readiness") == "GO"]
    results.sort(key=lambda x: x["score"], reverse=True)
    return radar_screener_text(results), results


def start(update, context):
    database.register_user(update.effective_chat.id, update.effective_user.username)
    update.effective_message.reply_text(
        f"📡 <b>Racio_1bot · {len(STRATEGIES_META)} стратегій (8 груп) + S/R Радар</b>\nОберіть дію на панелі або /menu:",
        parse_mode="HTML", reply_markup=main_keyboard(update.effective_chat.id),
    )


def handle_menu_command(update, context):
    update.effective_message.reply_text("🏠 <b>Головне інлайн-меню</b>\nПовне керування через Telegram:", parse_mode="HTML", reply_markup=inline_main_keyboard(update.effective_chat.id))


def handle_check_command(update, context):
    args = [a.upper() for a in (context.args or [])]
    if not args:
        update.effective_message.reply_text("🔍 <b>Радар пари</b>\nОберіть валютну пару:", parse_mode="HTML", reply_markup=check_pairs_keyboard())
        return
    pair = normalize_pair_name(args[0])
    if pair not in PAIRS_MAP:
        update.effective_message.reply_text("Невідома пара. Приклад: /check EUR/USD")
        return
    msg = update.effective_message.reply_text(f"🔍 Аналізую <b>{html.escape(pair)}</b>…", parse_mode="HTML")
    threading.Thread(target=lambda: bot.edit_message_text(chat_id=update.effective_chat.id, message_id=msg.message_id, text=_build_pair_radar(pair), parse_mode="HTML", reply_markup=InlineKeyboardMarkup([[InlineKeyboardButton(f"📡 Сигнал ({pair})", callback_data=f"scan|pair|{pair}")], [InlineKeyboardButton("⬅️ Інша пара", callback_data="check_menu")]])), daemon=True).start()


def _health_text() -> str:
    rt = _get_runtime_settings()
    be = 1.0 / (1.0 + rt["payout"])
    tilt = anti_tilt.status()
    meta_filter.enabled = rt["meta_ml"]
    ml = meta_filter.status(be)
    try:
        active_cnt = len(database.get_pending_signals())
    except Exception:
        active_cnt = "?"
    if not rt["meta_ml"]:
        ml_line = "OFF"
    elif ml["active"]:
        ml_line = f"ACTIVE ({ml['samples']} угод, OOS {ml['oos_wr']}%)"
    else:
        ml_line = html.escape(str(ml["reason"]))
    tilt_line = f"ПАУЗА ({tilt['mins_left']} хв)" if tilt["paused"] else "OK"
    return (
        "🩺 <b>Healthcheck</b>\n"
        f"• Стратегій: <b>{len(STRATEGIES_META)}</b> | Активних угод: <b>{active_cnt}</b>\n"
        f"• Автоскан чатів: <b>{len(AUTO_SCAN_CHATS)}</b> | Режим: <b>{rt['conflict_mode']}</b> / <b>{rt['expiry_mode']}</b>\n"
        f"• S/R Live-фільтр: <b>{'ON' if rt['sr_filter'] else 'OFF'}</b>\n"
        f"• Anti-Tilt: <b>{tilt_line}</b> (поріг {tilt['max_streak']} збитків)\n"
        f"• Meta-ML: <b>{ml_line}</b>"
    )


def handle_health_command(update, context):
    update.effective_message.reply_text(_health_text(), parse_mode="HTML")


def handle_size_command(update, context):
    update.effective_message.reply_text("ℹ️ Розрахунок рекомендованої ставки вимкнено. Орієнтуйтесь на рівень впевненості сигналу.")


def show_stats(chat_id, period="all"):
    rows = database.get_chat_signals(chat_id, since=period_start(period, get_utc_now()))
    rt = _get_runtime_settings()
    try:
        raw_map = database.get_auto_disabled_map()
        auto_global = {k for (_, _, k) in raw_map} if isinstance(raw_map, dict) else set()
    except Exception:
        auto_global = set()
    try:
        _paused = set(_load_manual_paused_pairs())
    except Exception:
        _paused = set()
    try:
        for _p in PAIRS_MAP:
            if v20.is_pair_ai_muted(database, _p):
                _paused.add(_p)
    except Exception:
        pass
    return stats_text(rows, period, auto_disabled_global=auto_global, payout=rt["payout"], wr_threshold=rt["wr_threshold"], paused_pairs=_paused)


def handle_message(update, context):
    chat_id, message = update.effective_chat.id, update.effective_message
    text = message.text
    _menu_btns = {"📡 Сигнал зараз", "🤖 Автоскан ON", "🤖 Автоскан OFF", "🔥 Скринер пар", "🔍 Радар пари", "📒 Щоденник", "📊 Статистика", "🧪 Бектест", "🎛 Налаштування", "⚙️ Стратегії", "⏳ Активні угоди", "📜 Історія"}
    if chat_id in JOURNAL_INPUT_STATE and text not in _menu_btns:
        mode = JOURNAL_INPUT_STATE.pop(chat_id)
        if mode == "ramp_custom":
            nums = [x.replace(",", ".") for x in str(text or "").replace("/", " ").split() if x.strip()]
            try:
                rt = _get_runtime_settings()
                jset = database.get_journal_settings(chat_id)
                all_tr = database.get_journal_trades(chat_id)
                adjs = database.get_journal_adjustments(chat_id)
                info = journal_manager.compute_deposit_and_goal(all_tr, jset, adjs, tz_name=rt["timezone"])
                if len(nums) == 3:
                    st_b, tg_b, d_cnt = float(nums[0]), float(nums[1]), int(float(nums[2]))
                elif len(nums) == 2 and info["current_balance"] > 0:
                    st_b, tg_b, d_cnt = float(info["current_balance"]), float(nums[0]), int(float(nums[1]))
                else:
                    raise ValueError("Введіть 3 числа: старт ціль дні (наприклад: 1000 5000 14)")
                _send_ramp_plan(chat_id, st_b, tg_b, d_cnt, currency=info["currency"])
            except Exception as e:
                message.reply_text(
                    f"⚠️ {html.escape(str(e)[:160])}\nПриклад: <code>10000 160000 14</code> або <code>100 500 20</code>",
                    parse_mode="HTML",
                )
            return
        raw_num = str(text or "").strip().replace(",", ".").replace(" ", "")
        try:
            val = float(raw_num)
        except Exception:
            message.reply_text("⚠️ Введіть число (наприклад: <code>500</code> або <code>-100</code>).", parse_mode="HTML")
            return
        rt = _get_runtime_settings()
        if mode in ("set_dep", "set_dep_usd", "set_dep_uah"):
            if val <= 0:
                message.reply_text("⚠️ Депозит має бути більшим за 0.")
                return
            dep_cur = "UAH" if mode == "set_dep_uah" else "USD"
            database.save_dual_deposit(chat_id, dep_cur, val)
            if dep_cur == "USD":
                database.save_journal_settings(chat_id, deposit_start=val, cycle_started_at=get_utc_now().replace(tzinfo=None))
            sym = "₴" if dep_cur == "UAH" else "$"
            msg_ok = f"✅ Депозит <b>{dep_cur}</b> встановлено: <b>{val:.2f} {sym}</b>."
        elif mode == "adj_dep":
            database.add_journal_adjustment(chat_id, "withdraw" if val < 0 else "deposit", val, "Ручне коригування")
            msg_ok = f"✅ Коригування балансу зафіксовано: <b>{val:+.2f}</b>."
        elif mode == "set_goal_amt":
            if val <= 0:
                message.reply_text("⚠️ Ціль має бути більшою за 0.")
                return
            database.save_journal_settings(chat_id, goal_amount=val, goal_pct=0.0)
            msg_ok = f"🎯 Ціль по балансу встановлено: <b>{val:.2f}</b>."
        elif mode == "set_goal_pct":
            if val <= 0:
                message.reply_text("⚠️ Відсоток цілі має бути більшим за 0.")
                return
            database.save_journal_settings(chat_id, goal_pct=val, goal_amount=0.0)
            msg_ok = f"🎯 Ціль по прибутку встановлено: <b>+{val:.1f}%</b>."
        else:
            msg_ok = "✅ Збережено."
        s = database.get_journal_settings(chat_id)
        tr = database.get_journal_trades(chat_id)
        ad = database.get_journal_adjustments(chat_id)
        info = journal_manager.compute_deposit_and_goal(tr, s, ad, tz_name=rt["timezone"])
        message.reply_text(msg_ok + "\n\n" + _dual_deposits_text(chat_id) + "\n\n" + journal_manager.format_deposit_goal_report(info), parse_mode="HTML", reply_markup=journal_deposit_keyboard())
        return
    if text == "📒 Щоденник":
        txt, jset = _journal_overview_text(chat_id)
        message.reply_text(txt, parse_mode="HTML", reply_markup=journal_menu_keyboard(jset))
        return
    if text == "📡 Сигнал зараз":
        message.reply_text("📡 <b>Ручний аналіз сигналів</b>", parse_mode="HTML", reply_markup=scan_keyboard())
    elif text in ("🤖 Автоскан ON", "🤖 Автоскан OFF"):
        enabled = chat_id not in AUTO_SCAN_CHATS
        AUTO_SCAN_CHATS.add(chat_id) if enabled else AUTO_SCAN_CHATS.discard(chat_id)
        try:
            database.set_user_autoscan(chat_id, enabled)
        except Exception:
            logger.debug("ignored exception", exc_info=True)
        message.reply_text("🤖 Автоскан " + ("ON" if enabled else "OFF"), reply_markup=main_keyboard(chat_id))
    elif text == "🔥 Скринер пар":
        sent = message.reply_text("🔥 Сканую всі 21 пару для Скринера (S/R + режим + передсигнал)…", parse_mode="HTML")
        def _run_scr_msg():
            try:
                scr_text, scr_items = _build_radar_screener()
                rows = []
                quick = [InlineKeyboardButton(f"🔍 {it['pair']}", callback_data=f"check_go|{it['pair']}") for it in (scr_items or [])[:5]]
                for i in range(0, len(quick), 3):
                    rows.append(quick[i : i + 3])
                rows.append([InlineKeyboardButton("🔄 Оновити скринер", callback_data="check_screener")])
                rows.append([InlineKeyboardButton("⬅️ До пар", callback_data="check_menu"), InlineKeyboardButton("🏠 Меню", callback_data="main_menu")])
                bot.edit_message_text(chat_id=chat_id, message_id=sent.message_id, text=scr_text, parse_mode="HTML", reply_markup=InlineKeyboardMarkup(rows))
                if scr_items:
                    _top = scr_items[0]
                    _send_signal_chart_async(
                        chat_id, _top["pair"], _top.get("df_5m"), direction=_top.get("dir"),
                        entry_price=_top.get("lp"), sr_plan=_top.get("sr_plan"), tf_label="5M",
                        subtitle=f"Топ Скринера ({_top.get('readiness', '')})" + (f" · експ. ~{int(_top['exp'])} хв" if _top.get("exp") else ""), reply_to_message_id=sent.message_id,
                    )
            except Exception as e:
                logger.exception("Помилка Скринера")
                try:
                    bot.edit_message_text(chat_id=chat_id, message_id=sent.message_id, text=f"❌ Помилка Скринера: {html.escape(str(e)[:120])}", parse_mode="HTML")
                except Exception:
                    logger.debug("ignored exception", exc_info=True)
        threading.Thread(target=_run_scr_msg, daemon=True).start()
    elif text == "🔍 Радар пари":
        message.reply_text("🔍 <b>Радар пари (локальні та глобальні S/R)</b>\nОберіть валютну пару:", parse_mode="HTML", reply_markup=check_pairs_keyboard())
    elif text == "⏳ Активні угоди":
        message.reply_text(active_text(database.get_chat_signals(chat_id, "active"), get_utc_now()), parse_mode="HTML", reply_markup=active_keyboard())
    elif text == "📜 Історія":
        reply_report(message, history_text(database.get_chat_signals(chat_id, "history")))
    elif text == "📊 Статистика":
        message.reply_text(show_stats(chat_id), parse_mode="HTML", reply_markup=stats_keyboard())
    elif text == "🧪 Бектест":
        message.reply_text(_full_backtest_text(), parse_mode="HTML", reply_markup=full_backtest_keyboard())
    elif text == "🎛 Налаштування":
        if require_admin(update):
            rt = _get_runtime_settings()
            message.reply_text(_settings_summary_text(rt), parse_mode="HTML", reply_markup=settings_menu_keyboard(rt))
    elif text == "⚙️ Стратегії":
        if require_admin(update):
            message.reply_text(f"⚙️ <b>Групи стратегій ({len(STRATEGIES_META)}) та % вінрейту</b>", parse_mode="HTML", reply_markup=strategy_keyboard())
    else:
        rt = _get_runtime_settings()
        if rt.get("ai_mode", "on") != "on":
            message.reply_text("Оберіть дію з меню (або увімкніть ШІ-помічника в Налаштуваннях).", reply_markup=main_keyboard(chat_id))
            return
        sent = message.reply_text("🧠 Думаю…")
        def _run_ai_chat():
            try:
                cur_p = _detect_preset(rt)
                p_lbl = SETTINGS_PRESETS[cur_p]["label"] if cur_p else "Ручний"
                ctx = (
                    f"Сьогоднішня статистика: {_today_stats_line(chat_id)}\n"
                    f"Активний профіль: {p_lbl} (впевненість ≥{rt['min_confidence']}%, S/R Магніт {'ON' if rt['sr_require_near'] else 'OFF'})\n"
                    f"Автоскан: {'ON' if chat_id in AUTO_SCAN_CHATS else 'OFF'} · Сесія зараз: {session_name(get_utc_now())}"
                )
                reply = ai_advisor_instance.chat_with_context(chat_id, text, bot_context=ctx)
                bot.edit_message_text(chat_id=chat_id, message_id=sent.message_id, text=f"🧠 {html.escape(reply)}", parse_mode="HTML")
            except Exception as e:
                logger.exception("Помилка ШІ-чату")
                try:
                    bot.edit_message_text(chat_id=chat_id, message_id=sent.message_id, text=f"❌ Помилка ШІ: {html.escape(str(e)[:120])}")
                except Exception:
                    logger.debug("ignored exception", exc_info=True)
        threading.Thread(target=_run_ai_chat, daemon=True).start()


def _extract_pair_from_text(text: str | None) -> str | None:
    if not text:
        return None
    up = text.upper().replace("-", "/").replace("_", "/")
    for pair in PAIRS_MAP:
        compact = pair.replace("/", "")
        if pair in up or compact in up.replace("/", ""):
            return pair
    return None


def handle_document(update, context):
    chat_id, message = update.effective_chat.id, update.effective_message
    doc = getattr(message, "document", None)
    if not doc:
        return
    fname = str(getattr(doc, "file_name", "") or "")
    if not fname.lower().endswith(".xlsx"):
        message.reply_text("📄 Для щоденника трейдера надішліть файл виписки брокера у форматі <b>.xlsx</b>.", parse_mode="HTML")
        return
    sent = message.reply_text("📒 Читаю виписку <b>.xlsx</b>, звіряю угоди та рахую статистику…", parse_mode="HTML")
    def _process_xlsx():
        try:
            raw = bytes(doc.get_file().download_as_bytearray())
            parsed = journal_manager.parse_broker_xlsx(raw)
            if not parsed:
                bot.edit_message_text(chat_id=chat_id, message_id=sent.message_id, text="⚠️ У файлі не знайдено угод.")
                return
            session_id = f"sess_{int(time.time())}"
            new_trades, dupes = database.upsert_journal_trades(chat_id, parsed, session_id)
            rt = _get_runtime_settings()
            jset = database.get_journal_settings(chat_id)
            all_trades = database.get_journal_trades(chat_id)
            adjs = database.get_journal_adjustments(chat_id)
            info = journal_manager.compute_deposit_and_goal(all_trades, jset, adjs, session_trades=new_trades, tz_name=rt["timezone"])
            err = journal_manager.analyze_errors(new_trades if new_trades else all_trades)
            ai_note = journal_manager.build_ai_journal_commentary(ai_advisor_instance, info, err)
            summary = journal_manager.format_session_summary(info, len(new_trades), dupes, ai_note=ai_note)
            bot.edit_message_text(chat_id=chat_id, message_id=sent.message_id, text=summary, parse_mode="HTML", reply_markup=journal_menu_keyboard(jset))
            chart_trades = info["today_trades"] or info["cycle_trades"] or all_trades
            chart_title = "Сьогодні" if info["today_trades"] else "Поточний цикл"
            buf = chart_generator.render_journal_chart(chart_trades, title=f"Щоденник · {chart_title}", deposit_start=info["deposit_start"] if info["deposit_start"] > 0 else None, currency=info["currency"])
            if buf:
                bot.send_photo(chat_id=chat_id, photo=buf, caption=f"📈 Крива балансу ({chart_title})")
        except Exception as e:
            logger.exception("Помилка обробки .xlsx щоденника")
            try:
                bot.edit_message_text(chat_id=chat_id, message_id=sent.message_id, text=f"❌ Помилка обробки .xlsx: {html.escape(str(e)[:180])}", parse_mode="HTML")
            except Exception:
                logger.debug("ignored exception", exc_info=True)
    threading.Thread(target=_process_xlsx, daemon=True).start()


def handle_photo(update, context):
    chat_id, message = update.effective_chat.id, update.effective_message
    rt = _get_runtime_settings()
    if rt.get("ai_mode", "on") != "on":
        message.reply_text("🧠 ШІ-помічник зараз вимкнений. Увімкніть його в 🎛 Налаштуваннях.", reply_markup=main_keyboard(chat_id))
        return
    if not message.photo:
        return
    caption = message.caption or ""
    sent = message.reply_text("📸 Аналізую скріншот графіка…")
    def _run_photo_ai():
        try:
            photo_file = message.photo[-1].get_file()
            img_bytes = bytes(photo_file.download_as_bytearray())
            pair = _extract_pair_from_text(caption)
            radar_ctx = ""
            if pair:
                try:
                    import re as _re
                    radar_ctx = _re.sub(r"<[^>]+>", "", _build_pair_radar(pair))[:1400]
                except Exception:
                    radar_ctx = ""
            ans = ai_advisor_instance.analyze_chart_image(img_bytes, caption=caption, radar_context=radar_ctx)
            hdr = f"📸 <b>Аналіз скріншота ({html.escape(pair)})</b>\n\n" if pair else "📸 <b>Аналіз скріншота графіка</b>\n\n"
            bot.edit_message_text(chat_id=chat_id, message_id=sent.message_id, text=hdr + html.escape(ans), parse_mode="HTML")
        except Exception as e:
            logger.exception("Помилка аналізу фото")
            try:
                bot.edit_message_text(chat_id=chat_id, message_id=sent.message_id, text=f"❌ Не вдалося проаналізувати фото: {html.escape(str(e)[:120])}")
            except Exception:
                logger.debug("ignored exception", exc_info=True)
    threading.Thread(target=_run_photo_ai, daemon=True).start()


def reply_report(message, text):
    block = ""
    for line in text.splitlines():
        if len(block) + len(line) > 3500:
            message.reply_text(block, parse_mode="HTML")
            block = ""
        block += line + "\n"
    if block:
        message.reply_text(block, parse_mode="HTML")


def send_chunked_html(chat_id, text):
    block = ""
    for line in text.splitlines():
        if len(block) + len(line) > 3500:
            bot.send_message(chat_id=chat_id, text=block, parse_mode="HTML")
            time.sleep(0.35)
            block = ""
        block += line + "\n"
    if block:
        bot.send_message(chat_id=chat_id, text=block, parse_mode="HTML")


def handle_calib_command(update, context):
    """Калібрування індексу впевненості + джерела цін виходу (лише адмін)."""
    if not require_admin(update):
        return
    try:
        from calibration import build_calibration, format_calibration
        rt = _get_runtime_settings()
        cal = build_calibration(database.get_resolved_for_calibration(), payout=rt["payout"])
        text = format_calibration(cal)
        src_stats = database.get_exit_source_stats()
        if src_stats:
            text += "\n\n📡 <b>Джерело ціни виходу</b>:\n" + "\n".join(
                f"• {html.escape(str(r['src']))}: {r['n']} угод, WR {(r['wins'] / max(1, r['wins'] + r['losses'])) * 100:.1f}%" for r in src_stats
            )
            if len(src_stats) > 1:
                text += "\n⚠️ Змішані джерела можуть трохи зміщувати результат."
        update.effective_message.reply_text(text, parse_mode="HTML")
    except Exception as e:
        update.effective_message.reply_text(f"⚠️ Помилка калібрування: {html.escape(str(e)[:150])}", parse_mode="HTML")


def handle_export_command(update, context):
    if not require_admin(update):
        return
    columns, rows = database.export_resolved_signals()
    if not rows:
        update.effective_message.reply_text("Завершених угод немає.")
        return
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(columns)
    writer.writerows(rows)
    update.effective_message.reply_document(document=io.BytesIO(buffer.getvalue().encode("utf-8-sig")), filename="signals_export.csv")


def _full_backtest_job(rt: dict, include_cp: bool = False, raw_mode: bool = False) -> dict:
    status = dict(strategies_status)
    if raw_mode:
        for _k in STRATEGIES_META:
            status[_k] = True
        disabled = []
    else:
        if include_cp:
            for _k in cp.CORE_11_STRATEGIES:
                status[_k] = True
            for _k in cp.CP_META:
                status[_k] = True
        enabled = [k for k in STRATEGIES_META if status.get(k, False) or k in ("REV_RSI14", "REV_BB3", "REV_RSI7")]
        disabled = [[pair, key] for pair in PAIRS_MAP for key in enabled if not database.get_pair_strategy_status(pair, key)]
    cfg = {key: rt[key] for key in (
        "payout", "conflict_mode", "expiry_mode", "confluence_threshold", "sr_filter", "sr_require_near",
        "min_confidence", "anti_tilt", "loss_cooldown_limit", "loss_cooldown_mins", "autoscan_schedule",
    )}
    cfg.update({"status": status, "delay_sec": rt["bt_delay"], "max_ccy_exposure": MAX_ACTIVE_PER_CURRENCY})
    return {
        "cfg": cfg, "days": rt["bt_days"], "disabled": disabled, "raw_mode": raw_mode,
        "wf_mode": bool(rt.get("bt_wf_mode", True)),
        "mtf_cp": bool(rt.get("bt_mtf_cp", True)),
        "bt_tier": str(rt.get("bt_tier", "v24")),
    }


def _full_backtest_worker(chat_id, status_msg_id, rt, include_cp=False, raw_mode=False):
    global _LAB_RUNNING

    def progress(text):
        try:
            bot.edit_message_text(chat_id=chat_id, message_id=status_msg_id, text=f"🧪 Повний бектест: {text}")
        except Exception:
            logger.debug("ignored exception", exc_info=True)

    try:
        folder = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory() as tmp:
            job_path, out_path = Path(tmp) / "job.json", Path(tmp) / "result.json"
            job_path.write_text(json.dumps(_full_backtest_job(rt, include_cp=include_cp, raw_mode=raw_mode), ensure_ascii=False), encoding="utf-8")
            proc = subprocess.Popen(
                [sys.executable, str(folder / "pipeline_backtest.py"), str(job_path), str(out_path)],
                cwd=str(folder), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                env=dict(os.environ, PYTHONIOENCODING="utf-8"),
            )
            watchdog = threading.Timer(FULL_BACKTEST_TIMEOUT_SEC, proc.kill)
            watchdog.start()
            tail_lines = []
            try:
                last = 0.0
                for line in proc.stdout:
                    s_line = line.strip()
                    if s_line:
                        tail_lines.append(s_line)
                        if len(tail_lines) > 15:
                            tail_lines.pop(0)
                    if line.startswith("PROGRESS ") and time.time() - last >= 20:
                        last = time.time()
                        progress(line[9:].strip())
                proc.wait()
            finally:
                watchdog.cancel()
            if proc.returncode != 0 or not out_path.exists():
                err_tail = next((x for x in reversed(tail_lines) if not x.startswith("PROGRESS ")), "")
                err_note = f"\nДеталі: {err_tail[:300]}" if err_tail else ""
                bot.send_message(chat_id=chat_id, text=f"❌ Бектест зупинився (код {proc.returncode}). Найімовірніше забракло пам'яті або часу: зменште глибину історії.{err_note}")
                return
            result = json.loads(out_path.read_text(encoding="utf-8"))

        if not result.get("ok"):
            bot.send_message(chat_id=chat_id, text=f"❌ {result.get('error', 'Бектест не вдався')}")
            return
        approved_list = result["approved"]
        try:
            bt_db_rows = result.get("bt_db_rows") or []
            if bt_db_rows:
                database.upsert_backtest_results(bt_db_rows, replace_all=True)
        except Exception as _bt_e:
            logger.warning(f"Не вдалося зберегти bt_db_rows: {_bt_e}")
        bt_hs, bt_cw = compute_backtest_metadata(result.get("bt_db_rows") or [], approved_list)
        database.set_bot_setting("approved_segments", json.dumps({
            "items": approved_list,
            "created": result["created"],
            "best_expiry": result.get("best_expiry", {}),
            "best_exp_min": result.get("best_exp_min", {}),
            "bt_tier": rt.get("bt_tier", "v24"),
            "high_streak_combos": bt_hs,
            "confluence_weights": bt_cw,
        }, ensure_ascii=False))
        global _HS_COMBOS_CACHE, _CONF_WEIGHTS_CACHE
        with _CFG_LOCK:
            _HS_COMBOS_CACHE = set(bt_hs)
            _CONF_WEIGHTS_CACHE = dict(bt_cw)
        auto_note = ""
        approved_set = {(str(p), str(k)) for p, k in (approved_list or [])}
        on_cnt, off_cnt = 0, 0
        active_strats = set()
        status_rows = []
        for p_name in PAIRS_MAP:
            for skey in STRATEGIES_META:
                keep = (p_name, skey) in approved_set
                status_rows.append((p_name, skey, keep))
                if keep:
                    on_cnt += 1
                    active_strats.add(skey)
                else:
                    off_cnt += 1
        if not database.apply_pair_strategy_statuses(status_rows):
            bot.send_message(chat_id=chat_id, text="⚠️ Статуси пар не записались у БД. Запустіть бектест ще раз.")
        with _CFG_LOCK:
            for skey in STRATEGIES_META:
                strategies_status[skey] = skey in active_strats
            cfg_snap = dict(strategies_status)
        save_strategies_config(cfg_snap)
        database.set_bot_setting("approved_only", "1")
        _tier_lbl = BT_TIER_SHORT.get(rt.get("bt_tier", "v24"), "WR≥50%")
        auto_note = (
            f"\n🎯 <b>Застосовано по парах×стратегіях ({_tier_lbl}):</b>\n"
            f"• Увімкнено зв'язок: <b>{on_cnt}</b> (у <b>{len(active_strats)}</b> стратегіях)\n"
            f"• Вимкнено зв'язок: <b>{off_cnt}</b> (глобальні галочки синхронізовано)"
        )
        progress("готово")
        send_chunked_html(chat_id, result["report"] + auto_note)
        bot.send_document(
            chat_id=chat_id, document=io.BytesIO(result["csv"].encode("utf-8-sig")),
            filename="full_backtest_segments.csv", caption="📊 V25: Пара × стратегія (Train / OOS / Експ ≤4г / MTF)",
        )
        if result.get("mtf_csv"):
            bot.send_document(
                chat_id=chat_id, document=io.BytesIO(result["mtf_csv"].encode("utf-8-sig")),
                filename="full_backtest_mtf_cp.csv", caption="📐 V25: Мульти-ТФ графічні фігури CP_* (5m/15m/30m/60m)",
            )
        bot.send_message(chat_id=chat_id, text=_full_backtest_text(), parse_mode="HTML", reply_markup=full_backtest_keyboard())
    except Exception:
        logger.exception("Помилка повного бектесту")
        try:
            bot.send_message(chat_id=chat_id, text="❌ Не вдалося виконати повний бектест.")
        except Exception:
            logger.debug("ignored exception", exc_info=True)
    finally:
        with _LAB_LOCK:
            _LAB_RUNNING = False


def _run_full_backtest_async(chat_id, include_cp=False, raw_mode=True):
    global _LAB_RUNNING
    with _LAB_LOCK:
        if _LAB_RUNNING:
            bot.send_message(chat_id=chat_id, text="⏳ Lab або бектест уже виконується. Дочекайтесь завершення.")
            return False
        _LAB_RUNNING = True
    try:
        lbl = f"🧪 Бектест усіх {len(STRATEGIES_META)} стратегій (окремо, фікс. експ.) запущено…" if raw_mode else "🧪 Повний бектест запущено…"
        message = bot.send_message(chat_id=chat_id, text=lbl)
        threading.Thread(target=_full_backtest_worker, args=(chat_id, message.message_id, _get_runtime_settings(), include_cp, raw_mode), daemon=True).start()
    except Exception:
        with _LAB_LOCK:
            _LAB_RUNNING = False
        raise
    return True


def _build_review_context(sig: dict) -> dict:
    enriched = dict(sig)
    try:
        pair = normalize_pair_name(sig.get("ticker"))
        if sig.get("created_at"):
            enriched["session"] = localized_session_name(sig["created_at"])
        if pair in PAIRS_MAP:
            yahoo = normalize_yahoo_ticker(sig["ticker"], pair)
            df5 = fetch_yahoo_fallback(yahoo, "5m", "5d")
            df60 = fetch_yahoo_fallback(yahoo, "60m", "30d")
            if df5 is not None and not df5.empty:
                sr = sr_levels.analyze_pair_sr(pair, df5, df_60m=df60, live_price=float(sig.get("entry_price") or 0) or None)
                if sr.get("ok"):
                    ls = sr["local_support"]["price"] if sr.get("local_support") else None
                    lr = sr["local_resistance"]["price"] if sr.get("local_resistance") else None
                    gs = sr["global_support"]["price"] if sr.get("global_support") else None
                    gr = sr["global_resistance"]["price"] if sr.get("global_resistance") else None
                    enriched["sr_context"] = f"Loc S={ls} / R={lr}; Glob S={gs} / R={gr}"
                if sig.get("created_at") and sig.get("expires_at") and sig.get("entry_price"):
                    t0, t1 = parse_dt(sig["created_at"]), parse_dt(sig["expires_at"])
                    win_df = df5.loc[(df5.index >= t0 - timedelta(minutes=5)) & (df5.index <= t1 + timedelta(minutes=5))]
                    if not win_df.empty:
                        ep, mult = float(sig["entry_price"]), (1000.0 if "JPY" in pair else 100000.0)
                        hi_p, lo_p = float(win_df["high"].max()), float(win_df["low"].min())
                        mfe = (hi_p - ep) * mult if str(sig.get("signal_type", "")).upper() == "CALL" else (ep - lo_p) * mult
                        mae = (lo_p - ep) * mult if str(sig.get("signal_type", "")).upper() == "CALL" else (ep - hi_p) * mult
                        enriched["price_path_summary"] = f"MFE={mfe:+.1f} пт, MAE={mae:+.1f} пт"
    except Exception:
        logger.debug("ignored exception", exc_info=True)
    return enriched


def handle_callback(update, context):
    query = update.callback_query
    chat_id = update.effective_chat.id
    parts = query.data.split("|")
    action = parts[0]

    if action == "noop":
        query.answer()
        return

    if action == "st_stat" and len(parts) == 2 and parts[1] in STRATEGIES_META:
        s_key = parts[1]
        rt = _get_runtime_settings()
        alert_txt = strategy_stat_text(s_key, database.get_detailed_pair_strategy_stats(strategy_filter=s_key), database.get_backtest_results(strategy_filter=s_key), payout=rt["payout"])
        query.answer(alert_txt[:200], show_alert=True)
        return

    query.answer()

    if action == "jrn" and len(parts) >= 2:
        j_act = parts[1]
        rt = _get_runtime_settings()
        jset = database.get_journal_settings(chat_id)
        all_trades = database.get_journal_trades(chat_id)
        adjs = database.get_journal_adjustments(chat_id)
        info = journal_manager.compute_deposit_and_goal(all_trades, jset, adjs, tz_name=rt["timezone"])
        if j_act == "menu":
            txt, jset = _journal_overview_text(chat_id)
            _safe_edit(query, txt, parse_mode="HTML", reply_markup=journal_menu_keyboard(jset))
        elif j_act in ("day", "cycle"):
            txt = journal_manager.format_period_summary(info, mode=j_act)
            _safe_edit(query, txt, parse_mode="HTML", reply_markup=journal_menu_keyboard(jset))
            tr = info["today_trades"] if j_act == "day" else info["cycle_trades"]
            ttl = "Сьогодні" if j_act == "day" else "Весь цикл"
            buf = chart_generator.render_journal_chart(tr, title=f"Щоденник · {ttl}", deposit_start=info["deposit_start"] if info["deposit_start"] > 0 else None, currency=info["currency"])
            if buf:
                bot.send_photo(chat_id=chat_id, photo=buf, caption=f"📈 Графік: {ttl}")
        elif j_act == "errors":
            err = journal_manager.analyze_errors(info["cycle_trades"] or all_trades)
            _safe_edit(query, journal_manager.format_error_report(err, currency=info["currency"]), parse_mode="HTML", reply_markup=journal_menu_keyboard(jset))
            h_buf = chart_generator.render_journal_hourly_chart(err.get("hourly_stats") or [], title="Щоденник · Прибутковість по годинах", currency=info["currency"])
            if h_buf:
                bot.send_photo(chat_id=chat_id, photo=h_buf, caption="📊 Карта годин: PnL і WinRate%")
        elif j_act == "dep_menu":
            _safe_edit(query, _dual_deposits_text(chat_id) + "\n\n" + journal_manager.format_deposit_goal_report(info), parse_mode="HTML", reply_markup=journal_deposit_keyboard())
        elif j_act in ("set_dep", "set_dep_usd"):
            JOURNAL_INPUT_STATE[chat_id] = "set_dep_usd"
            bot.send_message(chat_id=chat_id, text="💵 Надішліть ваш депозит у <b>USD ($)</b> (наприклад: <code>500</code>):", parse_mode="HTML")
        elif j_act == "set_dep_uah":
            JOURNAL_INPUT_STATE[chat_id] = "set_dep_uah"
            bot.send_message(chat_id=chat_id, text="₴ Надішліть ваш депозит у <b>UAH (₴)</b> (наприклад: <code>10000</code>):", parse_mode="HTML")
        elif j_act == "adj_dep":
            JOURNAL_INPUT_STATE[chat_id] = "adj_dep"
            bot.send_message(chat_id=chat_id, text="➖ Надішліть суму виводу з мінусом (напр. <code>-150</code>) або поповнення з плюсом (напр. <code>+100</code>):", parse_mode="HTML")
        elif j_act == "set_goal_amt":
            JOURNAL_INPUT_STATE[chat_id] = "set_goal_amt"
            bot.send_message(chat_id=chat_id, text="🎯 Надішліть цільовий баланс у валюті (наприклад: <code>1000</code>):", parse_mode="HTML")
        elif j_act == "set_goal_pct":
            JOURNAL_INPUT_STATE[chat_id] = "set_goal_pct"
            bot.send_message(chat_id=chat_id, text="🎯 Надішліть ціль по прибутку у % (наприклад: <code>50</code> для +50%):", parse_mode="HTML")
        elif j_act == "reset_cycle":
            new_bal = max(info["current_balance"], 0.0)
            database.save_journal_settings(chat_id, deposit_start=new_bal, cycle_started_at=get_utc_now().replace(tzinfo=None))
            jset = database.get_journal_settings(chat_id)
            info = journal_manager.compute_deposit_and_goal(all_trades, jset, adjs, tz_name=rt["timezone"])
            _safe_edit(query, f"🔄 <b>Цикл обнулено!</b> Новий старт: <b>{new_bal:.2f} {html.escape(info['currency'])}</b>.\n\n" + journal_manager.format_deposit_goal_report(info), parse_mode="HTML", reply_markup=journal_deposit_keyboard())
        elif j_act == "rem_tog":
            new_rem = not bool(jset.get("reminder_enabled", True))
            database.save_journal_settings(chat_id, reminder_enabled=new_rem)
            txt, jset = _journal_overview_text(chat_id)
            _safe_edit(query, txt, parse_mode="HTML", reply_markup=journal_menu_keyboard(jset))
        elif j_act == "ramp_menu":
            plans = database.get_ramp_plans(chat_id)
            cur_pref = database.get_bot_setting(f"ramp_cur_{chat_id}") or info["currency"] or "USD"
            _safe_edit(
                query,
                f"🚀 <b>Паралельні плани розгону</b> (активних: <b>{len(plans)}</b> · валюта за замовч.: <b>{html.escape(cur_pref)}</b>)\n"
                "Можна вести 2+ розгони одночасно в USD або UAH, з окремою статистикою та видаленням кожного.",
                parse_mode="HTML",
                reply_markup=journal_ramp_keyboard(info["current_balance"], has_active=bool(plans), plans=plans, cur_pref=cur_pref),
            )
        elif j_act == "ramp_set_cur" and len(parts) >= 3:
            cur_sel = "UAH" if parts[2].upper() == "UAH" else "USD"
            database.set_bot_setting(f"ramp_cur_{chat_id}", cur_sel)
            plans = database.get_ramp_plans(chat_id)
            _safe_edit(
                query,
                f"🚀 <b>Паралельні плани розгону</b> (активних: <b>{len(plans)}</b> · валюта за замовч.: <b>{html.escape(cur_sel)}</b>)\n"
                "Можна вести 2+ розгони одночасно в USD або UAH, з окремою статистикою та видаленням кожного.",
                parse_mode="HTML",
                reply_markup=journal_ramp_keyboard(info["current_balance"], has_active=bool(plans), plans=plans, cur_pref=cur_sel),
            )
        elif j_act == "heatmap":
            _send_discipline_heatmap(chat_id)
        elif j_act == "bvm":
            _send_bvm_stats(chat_id)
        elif j_act == "ramp_cur" and len(parts) >= 3:
            cur_sel = "UAH" if parts[2].upper() == "UAH" else "USD"
            database.set_bot_setting(f"ramp_cur_{chat_id}", cur_sel)
            JOURNAL_INPUT_STATE[chat_id] = "ramp_custom"
            bot.send_message(
                chat_id=chat_id,
                text=f"✏️ Валюта нового розгону: <b>{cur_sel}</b>\nНадішліть 3 числа через пробіл: <code>старт ціль дні</code>\nНаприклад: <code>1000 5000 14</code>",
                parse_mode="HTML",
            )
        elif j_act == "ramp_del" and len(parts) >= 3:
            sid = int(parts[2])
            database.delete_ramp_plan(chat_id, sid)
            plans = database.get_ramp_plans(chat_id)
            _safe_edit(
                query,
                f"🗑 План розгону <b>#{sid}</b> видалено. Активних залишилось: <b>{len(plans)}</b>.",
                parse_mode="HTML",
                reply_markup=journal_ramp_keyboard(info["current_balance"], has_active=bool(plans), plans=plans),
            )
        elif j_act == "ramp_show":
            plans = database.get_ramp_plans(chat_id)
            sid = int(parts[2]) if len(parts) >= 3 else (int(plans[0].get("slot_id") or 1) if plans else 1)
            active_p = next((p for p in plans if int(p.get("slot_id") or 1) == sid), plans[0] if plans else None)
            if not active_p:
                bot.send_message(chat_id=chat_id, text="⚠️ Активного плану ще немає. Оберіть шаблон або створіть свій.", reply_markup=journal_ramp_keyboard(info["current_balance"], plans=[]))
            else:
                _send_ramp_plan_obj(chat_id, active_p, currency=active_p.get("currency") or info["currency"])
        elif j_act == "ramp_stats":
            sid = int(parts[2]) if len(parts) >= 3 and parts[2].isdigit() else None
            _send_ramp_cycle_stats(chat_id, slot_id=sid)
        elif j_act == "ramp_done" and len(parts) >= 3:
            plans = database.get_ramp_plans(chat_id)
            d_num = int(parts[2])
            sid = int(parts[3]) if len(parts) >= 4 else (int(plans[0].get("slot_id") or 1) if plans else 1)
            active_p = next((p for p in plans if int(p.get("slot_id") or 1) == sid), plans[0] if plans else None)
            if active_p:
                active_p["done_days"] = sorted({int(x) for x in (active_p.get("done_days") or [])} | {d_num})
                database.save_ramp_plans(chat_id, plans)
                _send_ramp_plan_obj(chat_id, active_p, currency=active_p.get("currency") or info["currency"])
            else:
                bot.send_message(chat_id=chat_id, text="⚠️ Цей план розгону вже не знайдено.", reply_markup=journal_ramp_keyboard(info["current_balance"], plans=plans))
        elif j_act == "ramp_undo" and len(parts) >= 3:
            plans = database.get_ramp_plans(chat_id)
            d_num = int(parts[2])
            sid = int(parts[3]) if len(parts) >= 4 else (int(plans[0].get("slot_id") or 1) if plans else 1)
            active_p = next((p for p in plans if int(p.get("slot_id") or 1) == sid), None)
            if active_p:
                active_p["done_days"] = sorted({int(x) for x in (active_p.get("done_days") or [])} - {d_num})
                database.save_ramp_plans(chat_id, plans)
                _send_ramp_plan_obj(chat_id, active_p, currency=active_p.get("currency") or info["currency"])
        elif j_act == "ramp_custom":
            JOURNAL_INPUT_STATE[chat_id] = "ramp_custom"
            hint = f" (або 2 числа: <code>ціль дні</code>, щоб почати з балансу {info['current_balance']:.2f})" if info["current_balance"] > 0 else ""
            bot.send_message(
                chat_id=chat_id,
                text=f"✏️ Надішліть 3 числа через пробіл: <code>старт ціль дні</code>{hint}\nНаприклад: <code>10000 160000 14</code>",
                parse_mode="HTML",
            )
        elif j_act == "ramp_p" and len(parts) >= 5:
            try:
                _send_ramp_plan(chat_id, float(parts[2]), float(parts[3]), int(float(parts[4])), currency=database.get_bot_setting(f"ramp_cur_{chat_id}") or info["currency"] or "USD")
            except Exception as e:
                bot.send_message(chat_id=chat_id, text=f"⚠️ Помилка: {html.escape(str(e)[:140])}")
        elif j_act == "export_csv":
            if not all_trades:
                bot.send_message(chat_id=chat_id, text="📒 У щоденнику поки немає угод для експорту.")
            else:
                csv_buf = journal_manager.export_journal_csv(all_trades)
                bot.send_document(chat_id=chat_id, document=csv_buf, caption=f"📥 Експорт щоденника ({len(all_trades)} угод)")
        return
    if action == "main_menu":
        _safe_edit(query, "🏠 <b>Головне інлайн-меню</b>\nПовне керування ботом через Telegram:", parse_mode="HTML", reply_markup=inline_main_keyboard(chat_id))
    elif action == "autoscan_tog":
        enabled = chat_id not in AUTO_SCAN_CHATS
        AUTO_SCAN_CHATS.add(chat_id) if enabled else AUTO_SCAN_CHATS.discard(chat_id)
        try:
            database.set_user_autoscan(chat_id, enabled)
        except Exception:
            logger.debug("ignored exception", exc_info=True)
        _safe_edit(query, f"🤖 Автоскан тепер <b>{'ON' if enabled else 'OFF'}</b>.", parse_mode="HTML", reply_markup=inline_main_keyboard(chat_id))
    elif action == "stats" and len(parts) == 2 and parts[1] in PERIODS:
        _safe_edit(query, show_stats(chat_id, parts[1]), parse_mode="HTML", reply_markup=stats_keyboard())
    elif action == "ranks":
        page = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
        rt = _get_runtime_settings()
        txt, total_p = strategy_ranks_text(database.get_strategy_winrate_summary(), page=page, payout=rt["payout"], wr_threshold=rt["wr_threshold"])
        nav = []
        if page > 0:
            nav.append(InlineKeyboardButton("⬅️", callback_data=f"ranks|{page - 1}"))
        nav.append(InlineKeyboardButton(f"{page + 1}/{total_p}", callback_data="noop"))
        if page < total_p - 1:
            nav.append(InlineKeyboardButton("➡️", callback_data=f"ranks|{page + 1}"))
        _safe_edit(query, txt, parse_mode="HTML", reply_markup=InlineKeyboardMarkup([nav, [InlineKeyboardButton("⚙️ До стратегій", callback_data="cat|MAIN"), InlineKeyboardButton("🏠 Меню", callback_data="main_menu")]]))
    elif action == "stats_hours":
        rt = _get_runtime_settings()
        _safe_edit(query, time_stats_text(database.get_strategy_time_stats(), payout=rt["payout"], wr_threshold=rt["wr_threshold"]), parse_mode="HTML", reply_markup=InlineKeyboardMarkup([[InlineKeyboardButton("⬅️ До статистики", callback_data="stats|all")]]))
    elif action == "stats_presets":
        _safe_edit(query, preset_stats_text(database.get_preset_stats(chat_id=chat_id)), parse_mode="HTML", reply_markup=InlineKeyboardMarkup([[InlineKeyboardButton("⬅️ До статистики", callback_data="stats|all")]]))
    elif action == "shadow_stats":
        rt = _get_runtime_settings()
        _safe_edit(query, shadow_stats_text(database.get_shadow_summary(days=14), days=14, payout=rt["payout"]), parse_mode="HTML", reply_markup=InlineKeyboardMarkup([[InlineKeyboardButton("🔄 Оновити", callback_data="shadow_stats"), InlineKeyboardButton("⬅️ До статистики", callback_data="stats|all")]]))
    elif action == "stats_matrix":
        rt = _get_runtime_settings()
        text = stats_matrix_text(database.get_detailed_pair_strategy_stats(), database.get_backtest_results(), payout=rt["payout"], wr_threshold=rt["wr_threshold"])
        if len(text) <= 3800:
            _safe_edit(query, text, parse_mode="HTML", reply_markup=InlineKeyboardMarkup([[InlineKeyboardButton("⬅️ До статистики", callback_data="stats|all")]]))
        else:
            _safe_edit(query, "📋 Повну матрицю надіслано частинами нижче:", reply_markup=stats_keyboard())
            send_chunked_html(chat_id, text)
    elif action == "active_refresh":
        rows = database.get_chat_signals(chat_id, "active")
        live_map = {}
        for r in (rows if isinstance(rows, (list, tuple)) else []):
            tkr = r.get("ticker")
            if tkr and tkr not in live_map:
                live_map[tkr] = get_live_price(tkr) or (fetch_biquote_quote(tkr, allow_stale=False) if BIQUOTE_ENABLED else None)
        _safe_edit(query, active_text(rows, get_utc_now(), live_prices=live_map), parse_mode="HTML", reply_markup=active_keyboard())
    elif action == "check_menu":
        _safe_edit(query, "🔍 <b>Радар пари (локальні та глобальні S/R)</b>\nОберіть валютну пару:", parse_mode="HTML", reply_markup=check_pairs_keyboard())
    elif action == "check_screener":
        msg_id = query.message.message_id
        _safe_edit(query, "🔥 Сканую всі 21 пару для Скринера (S/R + режим + передсигнал)…", parse_mode="HTML")
        def _run_scr():
            try:
                scr_text, scr_items = _build_radar_screener()
                rows = []
                quick = [InlineKeyboardButton(f"🔍 {it['pair']}", callback_data=f"check_go|{it['pair']}") for it in (scr_items or [])[:5]]
                for i in range(0, len(quick), 3):
                    rows.append(quick[i : i + 3])
                rows.append([InlineKeyboardButton("🔄 Оновити скринер", callback_data="check_screener")])
                rows.append([InlineKeyboardButton("⬅️ До пар", callback_data="check_menu"), InlineKeyboardButton("🏠 Меню", callback_data="main_menu")])
                bot.edit_message_text(chat_id=chat_id, message_id=msg_id, text=scr_text, parse_mode="HTML", reply_markup=InlineKeyboardMarkup(rows))
            except Exception as e:
                logger.exception("Помилка Скринера")
                try:
                    bot.edit_message_text(chat_id=chat_id, message_id=msg_id, text=f"❌ Помилка Скринера: {html.escape(str(e)[:120])}", parse_mode="HTML", reply_markup=InlineKeyboardMarkup([[InlineKeyboardButton("🔄 Повторити", callback_data="check_screener"), InlineKeyboardButton("🏠 Меню", callback_data="main_menu")]]))
                except Exception:
                    logger.debug("ignored exception", exc_info=True)
        threading.Thread(target=_run_scr, daemon=True).start()
    elif action == "check_go" and len(parts) == 2 and parts[1] in PAIRS_MAP:
        pair, msg_id = parts[1], query.message.message_id
        _safe_edit(query, f"🔍 Завантажую Радар та S/R для <b>{html.escape(pair)}</b>…", parse_mode="HTML")
        def _run_radar_with_chart():
            txt = _build_pair_radar(pair)
            kb = InlineKeyboardMarkup([
                [InlineKeyboardButton("🔄 Оновити", callback_data=f"check_go|{pair}"), InlineKeyboardButton(f"📡 Сигнал ({pair})", callback_data=f"scan|pair|{pair}")],
                [InlineKeyboardButton("🤖 Поясни просто", callback_data=f"radar_ai|{pair}"), InlineKeyboardButton(f"🎯 Стратегії {pair}", callback_data=f"pair|{pair}")],
                [InlineKeyboardButton("⬅️ Інша пара", callback_data="check_menu")],
            ])
            sent_photo = False
            try:
                ticker = PAIRS_MAP.get(pair)
                if ticker:
                    yahoo = normalize_yahoo_ticker(ticker, pair)
                    df_5m = fetch_5m(ticker, yahoo)
                    frames = build_mtf_frames(ticker, yahoo, df_5m, include_all_tfs=False) if (df_5m is not None and not df_5m.empty) else {}
                    lp = get_live_price(ticker)
                    sr_p = sr_levels.analyze_pair_sr(pair, frames.get("5m"), frames.get("15m"), frames.get("60m"), live_price=lp) if frames else None
                    _r_exp = (sr_p or {}).get("recommended_exp")
                    _r_sub = "Радар пари" + (f" · експ. ~{int(_r_exp)} хв" if _r_exp else "")
                    buf = chart_generator.render_signal_chart(pair, frames.get("5m"), direction=(sr_p or {}).get("recommended_direction"), entry_price=lp, sr_plan=sr_p, tf_label="5M", subtitle=_r_sub)
                    if buf:
                        bot.send_photo(chat_id=chat_id, photo=buf, caption=txt[:1024], parse_mode="HTML", reply_markup=kb)
                        sent_photo = True
                        try:
                            bot.delete_message(chat_id=chat_id, message_id=msg_id)
                        except Exception:
                            pass
            except Exception:
                logger.debug("ignored exception", exc_info=True)
            if not sent_photo:
                bot.edit_message_text(chat_id=chat_id, message_id=msg_id, text=txt, parse_mode="HTML", reply_markup=kb)
        threading.Thread(target=_run_radar_with_chart, daemon=True).start()
    elif action == "scan":
        sub = parts[1] if len(parts) > 1 else "menu"
        if sub in ("menu", "pairs_menu"):
            _safe_edit(query, "📡 <b>Ручний аналіз сигналів</b>", parse_mode="HTML", reply_markup=scan_keyboard())
        elif sub == "all" or (sub == "pair" and len(parts) == 3 and parts[2] in PAIRS_MAP):
            target, msg_id = ("ALL" if sub == "all" else parts[2]), query.message.message_id
            _safe_edit(query, "📡 Перевіряю 21 пару…" if target == "ALL" else f"📡 Аналізую <b>{html.escape(target)}</b>…", parse_mode="HTML")
            threading.Thread(target=_run_manual_scan, args=(chat_id, msg_id, target), daemon=True).start()
    elif action == "qc" and len(parts) == 2 and (parts[1] == "ALL" or parts[1] in PAIRS_MAP):
        signal_queue.cancel((chat_id, parts[1]))
        _safe_edit(query, "❌ Очікування сигналу скасовано.", reply_markup=_scan_done_keyboard(parts[1]))
    elif action == "risk":
        _safe_edit(query, "ℹ️ Калькулятор ставки вилучено.", reply_markup=InlineKeyboardMarkup([[InlineKeyboardButton("🏠 Меню", callback_data="main_menu")]]))
    elif action in (
        "toggle", "ftog", "cat", "cat_all", "pairs", "pair", "pair_all", "pcat", "pcat_all", "pair_toggle",
        "stats_clear_ask", "stats_clear_confirm", "db_reset_ask", "db_reset_confirm", "sys",
        "autodis_list", "autodis_en", "mute1h", "settings", "set_wr", "set_prune", "set_mintr",
        "set_bt_src", "set_bt_days", "set_bt_tier", "tgl_bt_wf", "tgl_bt_mtf", "set_conf", "set_cmod", "set_emod", "set_news", "set_tz", "set_minconf", "tog_sr_near",
        "tgl", "set_queue", "fbt_menu", "fbt_delay", "fbt_run", "fbt_raw", "fbt_v20", "v20", "del_menu", "del_pruned_ask", "del_pruned_confirm",
        "del_one", "del_one_ok", "del_restore_ask", "del_restore_confirm", "review",
        "set_preset", "set_as_sched", "set_as_off", "set_cd", "radar_ai", "tog_ai_mode", "pair_pause", "pair_resume",
    ):
        if not require_admin(update):
            return
        if action == "mute1h" and len(parts) == 2 and parts[1] in STRATEGIES_META:
            database.mute_strategy_until(parts[1], 3600)
            try:
                query.edit_message_reply_markup(reply_markup=InlineKeyboardMarkup([[InlineKeyboardButton("🔕 На паузі (1г)", callback_data=f"st_stat|{parts[1]}")], [InlineKeyboardButton("🏠 Меню", callback_data="main_menu")]]))
            except Exception:
                logger.debug("ignored exception", exc_info=True)
        elif action == "del_menu":
            page = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
            rt = _get_runtime_settings()
            _safe_edit(query, f"🗑 <b>Повне видалення слабких/вимкнених стратегій</b>\nПоріг відсіву: <b>&lt;{rt['prune_threshold'] * 100:.0f}%</b> (≥{rt['prune_min_trades']} угод).", parse_mode="HTML", reply_markup=delete_strategies_keyboard(page=page, rt=rt))
        elif action == "del_pruned_ask":
            rt = _get_runtime_settings()
            wr_sum = database.get_strategy_winrate_summary()
            cands = _get_prunable_and_disabled(wr_sum, rt["prune_threshold"], rt["prune_min_trades"])
            _safe_edit(query, f"🚨 <b>Видалити {len(cands)} відсіяних/вимкнених стратегій?</b>\nВони будуть повністю видалені з меню, сканера, бектесту й таблиць статистики.", parse_mode="HTML", reply_markup=InlineKeyboardMarkup([[InlineKeyboardButton(f"🔥 ТАК, ВИДАЛИТИ ({len(cands)})", callback_data="del_pruned_confirm"), InlineKeyboardButton("❌ Скасувати", callback_data="del_menu|0")]]))
        elif action == "del_pruned_confirm":
            rt = _get_runtime_settings()
            wr_sum = database.get_strategy_winrate_summary()
            keys = [k for k, _ in _get_prunable_and_disabled(wr_sum, rt["prune_threshold"], rt["prune_min_trades"])]
            removed = delete_strategies_permanently(keys, STRATEGIES_CONFIG_FILE)
            database.delete_strategies_data(removed)
            with _CFG_LOCK:
                for k in removed:
                    strategies_status.pop(k, None)
            _safe_edit(query, f"✅ <b>Повністю видалено {len(removed)} стратегій.</b>\nАктивних у реєстрі: {len(STRATEGIES_META)}", parse_mode="HTML", reply_markup=delete_strategies_keyboard(rt=rt))
        elif action == "del_one" and len(parts) == 2 and parts[1] in STRATEGIES_META:
            sk = parts[1]
            _safe_edit(query, f"🗑 <b>Видалити стратегію <code>{html.escape(sk)}</code>?</b>", parse_mode="HTML", reply_markup=InlineKeyboardMarkup([[InlineKeyboardButton("🔥 Так, видалити", callback_data=f"del_one_ok|{sk}"), InlineKeyboardButton("❌ Скасувати", callback_data="del_menu|0")]]))
        elif action == "del_one_ok" and len(parts) == 2:
            sk = parts[1]
            removed = delete_strategies_permanently([sk], STRATEGIES_CONFIG_FILE)
            database.delete_strategies_data(removed)
            with _CFG_LOCK:
                strategies_status.pop(sk, None)
            _safe_edit(query, f"✅ Стратегію <code>{html.escape(sk)}</code> повністю видалено.", parse_mode="HTML", reply_markup=delete_strategies_keyboard())
        elif action == "del_restore_ask":
            _safe_edit(query, "♻️ <b>Відновити всі видалені стратегії?</b>", parse_mode="HTML", reply_markup=InlineKeyboardMarkup([[InlineKeyboardButton("✅ Так, відновити", callback_data="del_restore_confirm"), InlineKeyboardButton("❌ Скасувати", callback_data="del_menu|0")]]))
        elif action == "del_restore_confirm":
            cnt = restore_all_deleted_strategies(STRATEGIES_CONFIG_FILE)
            with _CFG_LOCK:
                strategies_status.update(load_all_strategy_config(STRATEGIES_CONFIG_FILE))
                _persist_strategies_status(strategies_status)
            _safe_edit(query, f"♻️ Відновлено <b>{cnt}</b> стратегій. У реєстрі: {len(STRATEGIES_META)}.", parse_mode="HTML", reply_markup=strategy_keyboard())
        elif action == "stats_clear_ask":
            _safe_edit(query, "⚠️ <b>Очистити всю статистику?</b>", parse_mode="HTML", reply_markup=clear_stats_confirm_keyboard())
        elif action == "stats_clear_confirm":
            ok = database.clear_all_stats()
            _safe_edit(query, "🧹 <b>Статистику очищено.</b>" if ok else "❌ Помилка.", parse_mode="HTML", reply_markup=stats_keyboard())
        elif action == "db_reset_ask":
            _safe_edit(query, "♻️ <b>ПОВНЕ ОЧИЩЕННЯ БОТА (ВСІ СТРАТЕГІЇ АКТИВНІ)</b>\nОчистить БД, старі блокування й відновить усі видалені стратегії як активні, щоб ви могли провести чистий бектест (Lab) і відсів.", parse_mode="HTML", reply_markup=db_reset_confirm_keyboard())
        elif action == "db_reset_confirm":
            try:
                res = db_reset.reset_database_and_config(STRATEGIES_CONFIG_FILE, reset_config=True)
                with _CFG_LOCK:
                    strategies_status.clear()
                    strategies_status.update(load_all_strategy_config(STRATEGIES_CONFIG_FILE))
                    _persist_strategies_status(strategies_status)
                    _PAIR_LOSS_STREAK.clear()
                    _PAIR_COOLDOWN_UNTIL.clear()
                AUTO_SCAN_CHATS.clear()
                signal_gate.reset()
                anti_tilt.reset()
                meta_filter.reset()
                _safe_edit(query, f"✅ <b>Повне очищення виконано.</b> Усі {len(STRATEGIES_META)} стратегій активні — тепер можете налаштувати й запустити <b>🔬 Бектест (Lab)</b>.", parse_mode="HTML", reply_markup=lab_settings_keyboard())
            except Exception as e:
                _safe_edit(query, f"❌ Помилка: {html.escape(str(e)[:120])}", parse_mode="HTML", reply_markup=settings_menu_keyboard())
        elif action == "settings":
            sub, rt = (parts[1] if len(parts) > 1 else "main"), _get_runtime_settings()
            if sub == "main":
                _safe_edit(query, _settings_summary_text(rt), parse_mode="HTML", reply_markup=settings_menu_keyboard(rt))
            elif sub == "thresholds":
                _safe_edit(query, f"🎚 <b>Пороги WR%</b>\nАвто-вимкнення: <b>{rt['wr_threshold'] * 100:.0f}%</b> · Відсів: <b>{rt['prune_threshold'] * 100:.0f}%</b>", parse_mode="HTML", reply_markup=thresholds_keyboard(rt))
            elif sub == "lab":
                _safe_edit(query, f"🧪 <b>Налаштування бектесту</b>\nДжерело: <b>{rt['bt_source']}</b> · Глибина: <b>{rt['bt_days']}д</b>", parse_mode="HTML", reply_markup=lab_settings_keyboard(rt))
            elif sub == "confluence":
                _safe_edit(query, f"🧩 <b>Конфлюентність</b> ({rt['conflict_mode']} · ≥ {rt['confluence_threshold']:.1f})", parse_mode="HTML", reply_markup=confluence_keyboard(rt))
            elif sub == "expiry":
                _safe_edit(query, f"⏱ <b>Режим експірації: {rt['expiry_mode']}</b>", parse_mode="HTML", reply_markup=expiry_keyboard(rt))
            elif sub == "selection":
                _safe_edit(
                    query,
                    f"🎯 <b>Відбір сигналів</b>\n• Мін. впевненість автоскану: <b>{rt['min_confidence']}%</b>\n• S/R Магніт (вхід лише біля рівня): <b>{'ON' if rt['sr_require_near'] else 'OFF'}</b>",
                    parse_mode="HTML",
                    reply_markup=selection_keyboard(rt),
                )
            elif sub == "filters":
                _safe_edit(query, f"🌐 <b>Сесії, Режим і карантин новин (±{rt['news_blackout_mins']}хв · {'ON' if rt['news_filter'] else 'OFF'})</b>", parse_mode="HTML", reply_markup=filters_keyboard(rt))
            elif sub == "tz":
                _safe_edit(query, f"🕒 <b>Часовий пояс: {rt['timezone']}</b>", parse_mode="HTML", reply_markup=tz_keyboard(rt))
            elif sub == "toggles":
                _safe_edit(query, _toggles_text(), parse_mode="HTML", reply_markup=toggles_keyboard(rt))
            elif sub == "system":
                _safe_edit(query, "⚙️ <b>Система і скидання</b>\nТут знаходяться рідкісні та небезпечні налаштування.", parse_mode="HTML", reply_markup=system_settings_keyboard(rt))
        elif action == "radar_ai" and len(parts) == 2 and parts[1] in PAIRS_MAP:
            pair = parts[1]
            def _explain_rad():
                try:
                    import re as _re
                    plain_rad = _re.sub(r"<[^>]+>", "", _build_pair_radar(pair))[:1600]
                    ans = ai_advisor_instance.explain_radar_simple(pair, plain_rad)
                    bot.send_message(chat_id=chat_id, text=f"🤖 <b>{html.escape(pair)} простими словами:</b>\n{html.escape(ans)}", parse_mode="HTML")
                except Exception as e:
                    bot.send_message(chat_id=chat_id, text=f"❌ Помилка ШІ: {html.escape(str(e)[:120])}")
            threading.Thread(target=_explain_rad, daemon=True).start()
        elif action == "pair_pause" and len(parts) == 2 and parts[1] in PAIRS_MAP:
            _pk = parts[1]
            _set_pair_manual_pause(_pk, True)
            _pstat = _pair_stats_line(chat_id, _pk)
            _safe_edit(
                query,
                f"⏸ <b>Пару <code>{html.escape(_pk)}</code> поставлено на ручну паузу.</b>\n📊 Статистика: <b>{html.escape(_pstat)}</b>",
                parse_mode="HTML",
                reply_markup=InlineKeyboardMarkup([[InlineKeyboardButton(f"▶️ Увімкнути {_pk}", callback_data=f"pair_resume|{_pk}")]]),
            )
        elif action == "pair_resume" and len(parts) == 2 and parts[1] in PAIRS_MAP:
            _pk = parts[1]
            _set_pair_manual_pause(_pk, False)
            _pstat = _pair_stats_line(chat_id, _pk)
            _safe_edit(
                query,
                f"▶️ <b>Пара <code>{html.escape(_pk)}</code> активна.</b>\n📊 Статистика: <b>{html.escape(_pstat)}</b>",
                parse_mode="HTML",
                reply_markup=InlineKeyboardMarkup([[InlineKeyboardButton(f"⏸ Поставити паузу {_pk}", callback_data=f"pair_pause|{_pk}")]]),
            )
        elif action == "set_preset" and len(parts) == 2 and parts[1] in SETTINGS_PRESETS:
            p_cfg = SETTINGS_PRESETS[parts[1]]
            database.set_bot_setting("min_confidence", str(p_cfg["min_confidence"]))
            database.set_bot_setting("sr_require_near", "true" if p_cfg["sr_require_near"] else "false")
            database.set_bot_setting("conflict_mode", p_cfg["conflict_mode"])
            database.set_bot_setting("confluence_threshold", f"{p_cfg['confluence_threshold']:.1f}")
            for tk in ("early_sr", "meta_ml", "approved_only", "news_filter"):
                database.set_bot_setting(tk, "true" if p_cfg[tk] else "false")
                if tk == "meta_ml":
                    meta_filter.enabled = bool(p_cfg[tk])
            database.set_bot_setting("bt_tier", str(p_cfg["bt_tier"]))
            rt = _get_runtime_settings()
            _safe_edit(query, _settings_summary_text(rt), parse_mode="HTML", reply_markup=settings_menu_keyboard(rt))
        elif action == "set_as_sched" and len(parts) == 2 and parts[1] in ("day_window", "24_5", "active_sessions"):
            database.set_bot_setting("autoscan_schedule", parts[1])
            _safe_edit(query, "🌐 <b>Сесії, Графік і Пауза</b> оновлено:", parse_mode="HTML", reply_markup=filters_keyboard())
        elif action == "set_as_off" and len(parts) == 2 and parts[1] in ("1", "3", "5"):
            database.set_bot_setting("autoscan_offset_sec", parts[1])
            _safe_edit(query, f"⏱ <b>Старт авто-скану: :{int(parts[1]):02d}с</b> після закриття свічки", parse_mode="HTML", reply_markup=filters_keyboard())
        elif action == "set_cd" and len(parts) == 3:
            lim = max(0, min(5, int(parts[1])))
            mins = max(5, min(180, int(parts[2])))
            database.set_bot_setting("loss_cooldown_limit", str(lim))
            database.set_bot_setting("loss_cooldown_mins", str(mins))
            _safe_edit(query, "🌐 <b>Сесії, Графік і Пауза</b> оновлено:", parse_mode="HTML", reply_markup=filters_keyboard())
        elif action == "tgl" and len(parts) == 2 and parts[1] in TOGGLES:
            new_value = not _get_runtime_settings()[parts[1]]
            database.set_bot_setting(parts[1], "true" if new_value else "false")
            if parts[1] == "meta_ml":
                meta_filter.enabled = new_value
                meta_filter.reset()
            elif parts[1] == "anti_tilt" and not new_value:
                anti_tilt.reset()
            _safe_edit(query, _toggles_text(), parse_mode="HTML", reply_markup=toggles_keyboard())
        elif action == "fbt_menu":
            _safe_edit(query, _full_backtest_text(), parse_mode="HTML", reply_markup=full_backtest_keyboard())
        elif action == "fbt_delay" and len(parts) == 2 and parts[1] in BT_DELAYS:
            database.set_bot_setting("bt_delay", parts[1])
            _safe_edit(query, _full_backtest_text(), parse_mode="HTML", reply_markup=full_backtest_keyboard())
        elif action == "apply_approved":
            app = _approved_info()
            items = app["items"]
            if not items:
                _safe_edit(query, "⚠️ Список схвалених сегментів порожній. Спочатку запустіть <b>Повний бектест</b>.", parse_mode="HTML", reply_markup=full_backtest_keyboard())
                return
            def _apply_worker():
                try:
                    for p_name in PAIRS_MAP:
                        for skey in STRATEGIES_META:
                            database.set_pair_strategy_status(p_name, skey, (p_name, skey) in items)
                    database.set_bot_setting("approved_only", "1")
                    _safe_edit(
                        query,
                        f"🎯 <b>ТОП-сегменти застосовано!</b>\nУвімкнено рівно <b>{len(items)}</b> перевірених зв'язок пара×стратегія та активовано фільтр «Лише перевірені».",
                        parse_mode="HTML",
                        reply_markup=full_backtest_keyboard(),
                    )
                except Exception as e:
                    _safe_edit(query, f"❌ Помилка застосування: {html.escape(str(e)[:120])}", parse_mode="HTML", reply_markup=full_backtest_keyboard())
            threading.Thread(target=_apply_worker, daemon=True).start()
        elif action == "fbt_run":
            _run_full_backtest_async(query.message.chat_id, include_cp=False)
        elif action == "fbt_raw":
            _run_full_backtest_async(chat_id, raw_mode=True)
        elif action == "fbt_v20":
            _run_full_backtest_async(query.message.chat_id, include_cp=True)
        elif action == "v20":
            _handle_v20_callback(query, parts, query.message.chat_id)
        elif action == "set_queue" and len(parts) == 2 and parts[1] in ("0", "5", "15"):
            database.set_bot_setting("queue_wait", parts[1])
            if parts[1] == "0":
                signal_queue.cancel_all()
            _safe_edit(query, _toggles_text(), parse_mode="HTML", reply_markup=toggles_keyboard())
        elif action == "tog_ai_mode":
            order = ["on", "antitilt", "off"]
            cur = _get_runtime_settings().get("ai_mode", "on")
            nxt = order[(order.index(cur) + 1) % len(order)] if cur in order else "on"
            database.set_bot_setting("ai_mode", nxt)
            rt = _get_runtime_settings()
            _safe_edit(query, _settings_summary_text(rt), parse_mode="HTML", reply_markup=settings_menu_keyboard(rt))
        elif action == "set_wr" and len(parts) == 2:
            val = max(0.30, min(0.70, float(parts[1]) / 100.0))
            database.set_bot_setting("wr_threshold", f"{val:.2f}")
            _safe_edit(query, f"🎚 Поріг авто-вимкнення: <b>{val * 100:.0f}%</b>", parse_mode="HTML", reply_markup=thresholds_keyboard())
        elif action == "set_prune" and len(parts) == 2:
            val = max(0.30, min(0.70, float(parts[1]) / 100.0))
            database.set_bot_setting("prune_threshold", f"{val:.2f}")
            _safe_edit(query, f"🧹 Поріг відсіву/видалення після бектесту: <b>&lt;{val * 100:.0f}%</b>", parse_mode="HTML", reply_markup=lab_settings_keyboard())
        elif action == "set_mintr" and len(parts) == 2:
            val = max(5, min(200, int(parts[1])))
            database.set_bot_setting("prune_min_trades", str(val))
            _safe_edit(query, f"🔬 Мін. угод для відсіву: <b>{val}</b>", parse_mode="HTML", reply_markup=lab_settings_keyboard())
        elif action == "set_bt_src" and len(parts) == 2 and parts[1] in ("yahoo", "dukascopy"):
            database.set_bot_setting("bt_source", parts[1])
            _safe_edit(query, f"🔬 Джерело Lab: <b>{parts[1]}</b>", parse_mode="HTML", reply_markup=lab_settings_keyboard())
        elif action == "set_bt_days" and len(parts) == 2:
            val = max(7, min(730, int(parts[1])))
            database.set_bot_setting("bt_days", str(val))
            _safe_edit(query, f"🔬 Глибина історії: <b>{val} дн.</b>", parse_mode="HTML", reply_markup=lab_settings_keyboard())
        elif action == "set_bt_tier" and len(parts) == 2 and parts[1] in BT_TIERS:
            database.set_bot_setting("bt_tier", parts[1])
            _safe_edit(query, f"🎯 Режим відбору V25: <b>{BT_TIER_SHORT[parts[1]]}</b>", parse_mode="HTML", reply_markup=lab_settings_keyboard())
        elif action == "tgl_bt_wf":
            cur_wf = bool(_get_runtime_settings().get("bt_wf_mode", True))
            database.set_bot_setting("bt_wf_mode", "0" if cur_wf else "1")
            _safe_edit(query, f"📐 Walk-Forward + Експ≤4г: <b>{'OFF' if cur_wf else 'ON'}</b>", parse_mode="HTML", reply_markup=lab_settings_keyboard())
        elif action == "tgl_bt_mtf":
            cur_mtf = bool(_get_runtime_settings().get("bt_mtf_cp", True))
            database.set_bot_setting("bt_mtf_cp", "0" if cur_mtf else "1")
            _safe_edit(query, f"📐 Мульти-ТФ CP_* (5m/15m/30m/60m): <b>{'OFF' if cur_mtf else 'ON'}</b>", parse_mode="HTML", reply_markup=lab_settings_keyboard())
        elif action == "set_cmod" and len(parts) == 2 and parts[1] in CONFLUENCE_MODES:
            database.set_bot_setting("conflict_mode", parts[1])
            _safe_edit(query, f"🧩 Режим конфлюєнтності: <b>{parts[1]}</b>", parse_mode="HTML", reply_markup=confluence_keyboard())
        elif action == "set_conf" and len(parts) == 2:
            val = max(0.5, min(5.0, float(parts[1])))
            database.set_bot_setting("confluence_threshold", f"{val:.1f}")
            _safe_edit(query, f"🧩 Поріг конфлюєнтності: <b>{val:.1f}</b>", parse_mode="HTML", reply_markup=confluence_keyboard())
        elif action == "set_emod" and len(parts) == 2 and parts[1] in EXPIRY_MODES:
            database.set_bot_setting("expiry_mode", parts[1])
            _safe_edit(query, f"⏱ Режим експірації: <b>{parts[1]}</b>", parse_mode="HTML", reply_markup=expiry_keyboard())
        elif action == "set_news" and len(parts) == 2:
            mins = max(5, min(60, int(parts[1])))
            database.set_bot_setting("news_blackout_mins", str(mins))
            _safe_edit(query, f"📰 Новинний карантин: <b>±{mins} хв</b>", parse_mode="HTML", reply_markup=filters_keyboard())
        elif action == "set_minconf" and len(parts) == 2:
            mc = max(0, min(90, int(parts[1])))
            database.set_bot_setting("min_confidence", str(mc))
            _safe_edit(query, f"🎯 Мін. впевненість автоскану: <b>{mc}%</b>", parse_mode="HTML", reply_markup=selection_keyboard())
        elif action == "tog_sr_near":
            rt = _get_runtime_settings()
            nxt = not rt["sr_require_near"]
            database.set_bot_setting("sr_require_near", "true" if nxt else "false")
            _safe_edit(query, f"🧲 S/R Магніт (вхід лише біля рівня): <b>{'ON' if nxt else 'OFF'}</b>", parse_mode="HTML", reply_markup=selection_keyboard())
        elif action == "set_tz" and len(parts) == 2 and parts[1] in SUPPORTED_TIMEZONES:
            database.set_bot_setting("timezone", parts[1])
            _safe_edit(query, f"🕒 Часовий пояс: <b>{parts[1]}</b>", parse_mode="HTML", reply_markup=tz_keyboard())
        elif action == "ftog" and len(parts) == 2 and parts[1] in GLOBAL_FILTERS:
            with _CFG_LOCK:
                changed = dict(strategies_status)
                changed[parts[1]] = not changed.get(parts[1], False)
                save_strategies_config(changed)
                strategies_status.update(changed)
            _safe_edit(query, "⚙️ Фільтр оновлено:", reply_markup=thresholds_keyboard() if parts[1] == "auto_disable_49" else filters_keyboard())
        elif action == "sys" and len(parts) == 2:
            sub = parts[1]
            class _FakeUpdate:
                def __init__(self, msg):
                    self.message = msg
                    self.effective_message = msg
                    self.effective_chat = msg.chat
                    self.effective_user = query.from_user
                    self.callback_query = None
            _fu = _FakeUpdate(query.message)
            if sub == "health":
                handle_health_command(_fu, None)
            elif sub == "calib":
                handle_calib_command(_fu, None)
            elif sub == "export":
                handle_export_command(_fu, None)
            elif sub == "v20":
                handle_v20_command(_fu, None)
        elif action == "cat" and len(parts) >= 2:
            cat = parts[1]
            page = int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else 0
            if cat == "MAIN":
                _safe_edit(query, f"⚙️ <b>Групи стратегій ({len(STRATEGIES_META)}) та % вінрейту</b>", parse_mode="HTML", reply_markup=strategy_keyboard())
            elif cat in STRATEGY_CATEGORIES:
                _safe_edit(query, STRATEGY_CATEGORIES[cat], reply_markup=strategy_keyboard(category=cat, page=page))
        elif action == "cat_all" and len(parts) == 3 and parts[1] in STRATEGY_CATEGORIES:
            cat, on = parts[1], parts[2] == "1"
            with _CFG_LOCK:
                changed = dict(strategies_status)
                for k, m in STRATEGIES_META.items():
                    if m["category"] == cat:
                        changed[k] = on
                save_strategies_config(changed)
                strategies_status.update(changed)
            _safe_edit(query, STRATEGY_CATEGORIES[cat], reply_markup=strategy_keyboard(category=cat))
        elif action == "toggle" and len(parts) >= 2:
            key = parts[1]
            page = int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else 0
            if key in STRATEGIES_META or key in GLOBAL_FILTERS:
                with _CFG_LOCK:
                    changed = dict(strategies_status)
                    changed[key] = not changed.get(key, False)
                    save_strategies_config(changed)
                    strategies_status.update(changed)
                cat = STRATEGIES_META[key]["category"] if key in STRATEGIES_META else "MAIN"
                title = STRATEGY_CATEGORIES.get(cat, "⚙️ Групи стратегій")
                _safe_edit(query, title, reply_markup=strategy_keyboard(category=None if cat == "MAIN" else cat, page=page))
        elif action == "pairs":
            _safe_edit(query, "🎯 Оберіть пару:", reply_markup=pairs_keyboard(database.get_auto_disabled_map()))
        elif action == "pair" and len(parts) == 2 and parts[1] in PAIRS_MAP:
            _safe_edit(query, _pair_strategies_header(parts[1]), parse_mode="HTML", reply_markup=strategy_keyboard(pair=parts[1]))
        elif action == "pair_all" and len(parts) == 3 and parts[1] in PAIRS_MAP:
            database.set_pair_bulk_strategy_status(parts[1], list(ALL_STRATEGY_KEYS), parts[2] == "1")
            _safe_edit(query, _pair_strategies_header(parts[1]), parse_mode="HTML", reply_markup=strategy_keyboard(pair=parts[1]))
        elif action == "pcat" and len(parts) >= 3 and parts[1] in PAIRS_MAP and parts[2] in STRATEGY_CATEGORIES:
            page = int(parts[3]) if len(parts) > 3 and parts[3].isdigit() else 0
            _safe_edit(query, f"🎯 {html.escape(parts[1])} · {html.escape(STRATEGY_CATEGORIES[parts[2]])}", parse_mode="HTML", reply_markup=strategy_keyboard(category=parts[2], pair=parts[1], page=page))
        elif action == "pcat_all" and len(parts) == 4 and parts[1] in PAIRS_MAP and parts[2] in STRATEGY_CATEGORIES:
            database.set_pair_bulk_strategy_status(parts[1], [k for k, m in STRATEGIES_META.items() if m["category"] == parts[2]], parts[3] == "1")
            _safe_edit(query, f"🎯 {html.escape(parts[1])} · {html.escape(STRATEGY_CATEGORIES[parts[2]])}", parse_mode="HTML", reply_markup=strategy_keyboard(category=parts[2], pair=parts[1]))
        elif action == "pair_toggle" and len(parts) >= 3 and parts[1] in PAIRS_MAP and parts[2] in STRATEGIES_META:
            pair, key = parts[1], parts[2]
            page = int(parts[3]) if len(parts) > 3 and parts[3].isdigit() else 0
            database.set_pair_strategy_status(pair, key, not database.get_pair_strategy_status(pair, key))
            cat = STRATEGIES_META[key]["category"]
            _safe_edit(query, f"🎯 {html.escape(pair)} · {html.escape(STRATEGY_CATEGORIES[cat])}", parse_mode="HTML", reply_markup=strategy_keyboard(category=cat, pair=pair, page=page))
        elif action == "autodis_list":
            page = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
            items, rt = database.get_auto_disabled_items(), _get_runtime_settings()
            _safe_edit(query, auto_disabled_text(items, wr_threshold=rt["wr_threshold"]), parse_mode="HTML", reply_markup=auto_disabled_keyboard(items, page=page))
        elif action == "autodis_en" and len(parts) >= 3:
            if parts[1] == "G":
                database.mark_strategy_manual_enable("GLOBAL", "*", parts[2])
                with _CFG_LOCK:
                    changed = dict(strategies_status)
                    if parts[2] in changed:
                        changed[parts[2]] = True
                        save_strategies_config(changed)
                        strategies_status.update(changed)
            elif parts[1] == "P" and len(parts) == 4:
                database.mark_strategy_manual_enable("PAIR", parts[2], parts[3])
            items, rt = database.get_auto_disabled_items(), _get_runtime_settings()
            _safe_edit(query, auto_disabled_text(items, wr_threshold=rt["wr_threshold"]), parse_mode="HTML", reply_markup=auto_disabled_keyboard(items))
        elif action == "review" and len(parts) == 2 and parts[1].isdigit():
            sig_id = int(parts[1])
            def review():
                try:
                    sig = database.get_signal_by_id(sig_id)
                    if not sig:
                        bot.send_message(chat_id=chat_id, text="⚠️ Угоду не знайдено.")
                        return
                    text = sig.get("ai_review")
                    if not text:
                        text = ai_advisor_instance.evaluate_closed_trade(_build_review_context(sig))
                        if text and not text.startswith("⚠️"):
                            database.save_signal_ai_review(sig_id, text)
                    bot.send_message(chat_id=chat_id, text=f"🔍 <b>AI-розбір угоди #{sig_id}:</b>\n{html.escape(text)}", parse_mode="HTML")
                except Exception:
                    bot.send_message(chat_id=chat_id, text="❌ Помилка під час AI-розбору.")
            threading.Thread(target=review, daemon=True).start()


def handle_backtest_command(update, context):
    update.effective_message.reply_text(_full_backtest_text(), parse_mode="HTML", reply_markup=full_backtest_keyboard())


def send_daily_report(now=None):
    now, rt = now or get_utc_now(), _get_runtime_settings()
    for chat_id in list(AUTO_SCAN_CHATS):
        try:
            rows = database.get_chat_signals(chat_id, since=period_start("today", now), until=utc_datetime(now).replace(tzinfo=None))
            lines = ["🌙 <b>Денний звіт · сьогодні (Київ)</b>", wr_line("Усього", rows, payout=rt["payout"], wr_threshold=rt["wr_threshold"])]
            for st in sorted({r.get("strategy") for r in rows if r.get("strategy")})[:15]:
                lines.append(wr_line(st, [row for row in rows if row.get("strategy") == st], payout=rt["payout"], wr_threshold=rt["wr_threshold"]))
            bot.send_message(chat_id=chat_id, text="\n".join(lines), parse_mode="HTML")
        except Exception:
            logger.debug("ignored exception", exc_info=True)


def start_daily_report_loop():
    def loop():
        while True:
            now = utc_datetime(get_utc_now())
            time.sleep(max(1, (next_daily_report(now) - now).total_seconds()))
            send_daily_report()
    threading.Thread(target=loop, daemon=True).start()


def start_journal_reminder_loop():
    def _loop():
        while True:
            try:
                rt = _get_runtime_settings()
                tz = ZoneInfo(rt.get("timezone") or "Europe/Kyiv")
                now_loc = datetime.now(tz)
                today_s = now_loc.strftime("%Y-%m-%d")
                for row in database.get_journal_reminder_users():
                    uid = row.get("user_id")
                    rh = int(row.get("reminder_hour") or 21)
                    rm = int(row.get("reminder_minute") or 0)
                    if (now_loc.hour, now_loc.minute) >= (rh, rm) and row.get("last_reminder_date") != today_s:
                        try:
                            bot.send_message(
                                chat_id=uid,
                                text="📒 <b>Вечірнє нагадування щоденника</b>\nЗавантажте сьогоднішній файл <b>.xlsx</b> від брокера, щоб зафіксувати сесію та оновити графік.",
                                parse_mode="HTML",
                            )
                            database.save_journal_settings(uid, last_reminder_date=today_s)
                        except Exception:
                            logger.debug("ignored exception", exc_info=True)
                # Sunday 20:00 weekly strategy ranking
                if now_loc.weekday() == 6 and now_loc.hour >= 20:
                    last_wk = database.get_all_bot_settings().get("last_weekly_report_date")
                    if last_wk != today_s:
                        since_7d = (utc_datetime(get_utc_now()) - timedelta(days=7)).replace(tzinfo=None)
                        for cid in list(AUTO_SCAN_CHATS):
                            try:
                                rows_7d = database.get_chat_signals(cid, since=since_7d)
                                by_st = {}
                                for r in rows_7d:
                                    res = str(r.get("result") or "").upper()
                                    st = r.get("strategy")
                                    if st and res in ("WIN", "LOSS"):
                                        by_st.setdefault(st, [0, 0])
                                        by_st[st][1] += 1
                                        if res == "WIN":
                                            by_st[st][0] += 1
                                ranked = [(st, w, n, w / n * 100.0) for st, (w, n) in by_st.items() if n >= 3]
                                if ranked:
                                    ranked.sort(key=lambda x: (x[3], x[2]), reverse=True)
                                    top5 = ranked[:5]
                                    bot3 = [x for x in reversed(ranked[-3:]) if x[3] < 55.0]
                                    w_lines = ["🏆 <b>Тижневий рейтинг стратегій (живі сигнали)</b>", ""]
                                    w_lines.append("<b>ТОП-5 тижня:</b>")
                                    for st, w, n, wr in top5:
                                        w_lines.append(f"• {html.escape(st)}: <b>{wr:.1f}%</b> ({w}/{n})")
                                    if bot3:
                                        w_lines.append("")
                                        w_lines.append("<b>Аутсайдери (&lt;55%):</b>")
                                        for st, w, n, wr in bot3:
                                            w_lines.append(f"• {html.escape(st)}: <b>{wr:.1f}%</b> ({w}/{n})")
                                    bot.send_message(chat_id=cid, text="\n".join(w_lines), parse_mode="HTML")
                            except Exception:
                                logger.debug("ignored exception", exc_info=True)
                        database.set_bot_setting("last_weekly_report_date", today_s)
            except Exception:
                logger.debug("ignored exception", exc_info=True)
            time.sleep(300)
    threading.Thread(target=_loop, daemon=True).start()


def _apply_v26_live_whitelist():
    """Одноразово застосовує готовий список V26 (89 схвалених + граничні кандидати),
    вимикає й приховує решту стратегій та вмикає approved_only=1."""
    try:
        if database.get_bot_setting("live_v28_7_applied") == "1":
            return
        wl_path = Path(__file__).resolve().parent / "live_v26_whitelist.json"
        if not wl_path.exists():
            return
        wl = json.loads(wl_path.read_text(encoding="utf-8"))
        wl_items = wl.get("items") or []
        wl_set = {(str(p), str(s)) for p, s in wl_items}
        active_set = {str(s) for s in (wl.get("active_strategies") or [])}
        deleted_list = [str(s) for s in (wl.get("deleted_strategies") or [])]

        if not database.apply_pair_strategy_statuses([(p, k, (p, k) in wl_set) for p in PAIRS_MAP for k in STRATEGIES_META]):
            return  # без прапорця: повторимо при наступному запуску
        with _CFG_LOCK:
            for skey in list(STRATEGIES_META.keys()):
                strategies_status[skey] = skey in active_set
            wl_cfg_snap = dict(strategies_status)
        if "save_deleted_strategies" in globals() and callable(globals()["save_deleted_strategies"]):
            globals()["save_deleted_strategies"](deleted_list)
        else:
            database.set_bot_setting("deleted_strategies", json.dumps(deleted_list, ensure_ascii=False))
        database.set_bot_setting("approved_segments", json.dumps({
            "items": wl_items,
            "created": wl.get("created", ""),
            "best_expiry": {},
            "best_exp_min": wl.get("best_exp_min", {}),
            "bt_tier": "v26_4_live",
            "high_streak_combos": wl.get("high_streak_combos", []),
            "confluence_weights": wl.get("confluence_weights", {}),
        }, ensure_ascii=False))
        database.set_bot_setting("approved_only", "1")
        save_strategies_config(wl_cfg_snap)
        database.set_bot_setting("live_v28_7_applied", "1")
        global _HS_COMBOS_CACHE
        with _CFG_LOCK:
            _HS_COMBOS_CACHE = {str(x) for x in (wl.get("high_streak_combos") or [])}
        global _CONF_WEIGHTS_CACHE
        with _CFG_LOCK:
            _CONF_WEIGHTS_CACHE = {str(k): float(v) for k, v in (wl.get("confluence_weights") or {}).items()}
        logger.info("V28.7 live whitelist applied: %d combos, %d active, %d hidden, %d high-streak cooldown", len(wl_set), len(active_set), len(deleted_list), len(wl.get("high_streak_combos") or []))
    except Exception as e:
        logger.warning("Не вдалося застосувати live_v26_whitelist.json: %s", e)


def main():
    global bot
    token = os.environ.get("TELEGRAM_TOKEN")
    if not token:
        raise ValueError("TELEGRAM_TOKEN не задано")
    if not ADMIN_IDS and not ALLOW_OPEN_ADMIN:
        logger.warning("ADMIN_IDS не задано: адмін-команди заблоковано.")
    bot = Bot(token=token)
    database.init_db()
    _restore_strategies_status()
    _apply_v26_live_whitelist()
    _migrate_auto_disable_48()
    AUTO_SCAN_CHATS.update(c for c in database.get_autoscan_chats() if is_allowed(c, c))
    if not ADMIN_IDS and not ALLOWED_CHAT_IDS:
        logger.warning("ADMIN_IDS і ALLOWED_CHAT_IDS порожні: бот відкритий для всіх.")
    _recover_pending_timers()
    start_finnhub_ws()
    start_background_checker()
    start_auto_scanner_loop()
    start_daily_report_loop()
    start_journal_reminder_loop()
    start_v20_alerts_loop()
    bot.delete_webhook(drop_pending_updates=True)
    updater = Updater(token=token, use_context=True)
    updater.dispatcher.add_handler(TypeHandler(Update, access_gate), group=-1)
    updater.dispatcher.add_handler(CommandHandler("start", start))
    updater.dispatcher.add_handler(CommandHandler("menu", handle_menu_command))
    updater.dispatcher.add_handler(CommandHandler("check", handle_check_command))
    updater.dispatcher.add_handler(CommandHandler("size", handle_size_command))
    updater.dispatcher.add_handler(CommandHandler("health", handle_health_command))
    updater.dispatcher.add_handler(CommandHandler("diag", handle_health_command))
    updater.dispatcher.add_handler(CommandHandler("backtest", handle_backtest_command))
    updater.dispatcher.add_handler(CommandHandler("export", handle_export_command))
    updater.dispatcher.add_handler(CommandHandler("calib", handle_calib_command))
    updater.dispatcher.add_handler(CommandHandler("v20", handle_v20_command))
    updater.dispatcher.add_handler(MessageHandler(Filters.text & ~Filters.command, handle_message))
    updater.dispatcher.add_handler(MessageHandler(Filters.photo, handle_photo))
    updater.dispatcher.add_handler(MessageHandler(Filters.document, handle_document))
    updater.dispatcher.add_handler(CallbackQueryHandler(handle_callback))
    try:
        updater.start_polling()
        updater.idle()
    finally:
        stop_finnhub_ws()




# ===========================================================================
# V20 FEATURES: Passport, Currency Strength, Channels/Patterns, News Alerts
# ===========================================================================
def _v20_menu_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([
        [
            InlineKeyboardButton("🗺 Паспорт дня", callback_data="v20|passport"),
            InlineKeyboardButton("💪 Сила валют", callback_data="v20|strength"),
        ],
        [
            InlineKeyboardButton("📐 Канали / Фігури", callback_data="v20|patterns"),
        ],
        [
            InlineKeyboardButton("⬅️ Назад", callback_data="settings|main"),
        ],
    ])


def _fetch_frames_for_pair(pair_name: str):
    ticker = PAIRS_MAP[pair_name]
    yahoo = normalize_yahoo_ticker(ticker, pair_name)
    df_5m = fetch_5m(ticker, yahoo)
    return build_mtf_frames(ticker, yahoo, df_5m, include_all_tfs=True)


def _send_day_passport(chat_id):
    def _w():
        try:
            bot.send_message(chat_id=chat_id, text="🗺 Збираю Паспорт дня та стан 21 пари...")
            pair_states = {}
            for p in PAIRS_MAP:
                try:
                    fr = _fetch_frames_for_pair(p)
                    pair_states[p] = v20.classify_pair_regime(fr.get("5m"), fr.get("15m"))
                except Exception:
                    pair_states[p] = "FLAT"
            news_txt = []
            try:
                ev_list = get_upcoming_news(None, hours=12) or []
                for ev in ev_list[:5]:
                    if isinstance(ev, dict):
                        news_txt.append(f"{ev.get('currency', '')} {ev.get('title', '')}".strip())
            except Exception:
                logger.debug("ignored exception", exc_info=True)
            macro = cp.get_macro_barometer()
            ai_res = ai_advisor_instance.build_morning_day_map(pair_states, news_txt, macro.get("label", ""))
            today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            muted = sorted(set(ai_res.get("mute_pairs") or []))
            state_obj = {
                "date": today,
                "summary": ai_res.get("summary", ""),
                "muted_pairs": muted,
                "pair_states": pair_states,
                "macro_label": macro.get("label", ""),
            }
            v20.save_ai_day_map(database, state_obj)
            # Ramp progress
            ramp_prog = (0, 0, 0.0)
            try:
                ap = database.get_ramp_plan(chat_id)
                if isinstance(ap, dict) and ap.get("days"):
                    d_done = len(ap.get("done_days") or [])
                    d_tot = int(ap["days"])
                    ramp_prog = (d_done, d_tot, d_done / max(1, d_tot) * 100.0)
            except Exception:
                logger.debug("ignored exception", exc_info=True)
            active_cnt = sum(1 for k in STRATEGIES_META if strategies_status.get(k, False))
            buf = chart_generator.render_day_passport_png(
                date_label=today, pair_states=pair_states, muted_pairs=set(muted),
                macro_label=macro.get("label", "Нейтральний фон"), ramp_progress=ramp_prog,
                news_items=news_txt, active_strats_count=active_cnt,
            )
            kb_rows = []
            for p in muted[:8]:
                kb_rows.append([InlineKeyboardButton(f"▶️ Увімкнути {p} вручну", callback_data=f"v20|mute|{p}")])
            kb_rows.append([InlineKeyboardButton("♻️ Увімкнути всі", callback_data="v20|mute_reset")])
            kb = InlineKeyboardMarkup(kb_rows)
            cap = f"🗺 <b>ПАСПОРТ ДНЯ ({today})</b>\n{html.escape(ai_res.get('summary', ''))}"
            if buf:
                bot.send_photo(chat_id=chat_id, photo=buf, caption=cap[:1000], parse_mode="HTML", reply_markup=kb)
            else:
                bot.send_message(chat_id=chat_id, text=cap, parse_mode="HTML", reply_markup=kb)
        except Exception as e:
            bot.send_message(chat_id=chat_id, text=f"❌ Помилка Паспорта дня: {html.escape(str(e)[:150])}", parse_mode="HTML")
    threading.Thread(target=_w, daemon=True).start()


def _send_currency_strength(chat_id):
    def _w():
        try:
            bot.send_message(chat_id=chat_id, text="💪 Рахую силу 7 валют (5m / 15m / 1h)...")
            frames_map = {}
            for p in PAIRS_MAP:
                try:
                    frames_map[p] = _fetch_frames_for_pair(p)
                except Exception:
                    continue
            mat = cp.compute_currency_strength(frames_map)
            buf = chart_generator.render_currency_strength_png(mat)
            if buf:
                bot.send_photo(chat_id=chat_id, photo=buf, caption="💪 <b>Карта сили валют (5M / 15M / 1H)</b>", parse_mode="HTML")
            else:
                bot.send_message(chat_id=chat_id, text="⚠️ Не вдалося побудувати карту сили валют.")
        except Exception as e:
            bot.send_message(chat_id=chat_id, text=f"❌ Помилка: {html.escape(str(e)[:150])}", parse_mode="HTML")
    threading.Thread(target=_w, daemon=True).start()


def _send_patterns_scan(chat_id):
    def _w():
        try:
            bot.send_message(chat_id=chat_id, text="📐 Сканую 21 пару на канали, фігури та розтягнення...")
            hits_ch, hits_pat, hits_str = [], [], []
            for p in PAIRS_MAP:
                try:
                    fr = _fetch_frames_for_pair(p)
                    df15 = fr.get("15m")
                    df5 = fr.get("5m")
                    ch = cp.analyze_channel(df15)
                    if ch and ch.get("confirmed"):
                        _ch_ua = {"FLAT": "боковий коридор", "UP": "висхідний коридор", "DOWN": "низхідний коридор"}.get(ch.get("type", ""), "коридор")
                        tag = "⚠️ не дійшла до краю (можливий пробій)" if ch.get("undershoot") else ("🔥 біля краю — можливий відбій" if ch.get("signal") else "чекаємо краю")
                        hits_ch.append(f"• <b>{p}</b>: {_ch_ua} · {tag}")
                    pat = cp.detect_latest_pattern(df15)
                    if pat:
                        _dir_ua = "ВГОРУ" if pat.get("direction") == "CALL" else "ВНИЗ"
                        hits_pat.append(f"• <b>{p}</b>: <b>{html.escape(pat['name'])}</b> ({_dir_ua})")
                    st = cp.detect_stretch_anomaly(p, df5)
                    if st:
                        _move_ua = "сильно впала" if float(st.get("move5_atr", 0)) < 0 else "сильно виросла"
                        _hint_ua = "ВГОРУ" if "CALL" in str(st.get("hint", "")) else "ВНИЗ"
                        hits_str.append(f"• <b>{p}</b>: {_move_ua} за {st['streak']} свічок → можливий відкат <b>{_hint_ua}</b>")
                except Exception:
                    continue
            lines = ["📐 <b>ОГЛЯД КОРИДОРІВ ТА РІЗКИХ РУХІВ</b>"]
            lines.append("\n<b>Коридори:</b>")
            lines.extend(hits_ch[:10] if hits_ch else ["• Чітких коридорів зараз немає."])
            lines.append("\n<b>Пробої фігур:</b>")
            lines.extend(hits_pat[:8] if hits_pat else ["• Активних пробоїв зараз немає."])
            lines.append("\n<b>Різкі рухи (можливий відкат):</b>")
            lines.extend(hits_str[:8] if hits_str else ["• Різких рухів зараз немає."])
            bot.send_message(chat_id=chat_id, text="\n".join(lines), parse_mode="HTML")
        except Exception as e:
            bot.send_message(chat_id=chat_id, text=f"❌ Помилка скану: {html.escape(str(e)[:150])}", parse_mode="HTML")
    threading.Thread(target=_w, daemon=True).start()


def _send_ramp_cycle_stats(chat_id, slot_id=None):
    try:
        plans = database.get_ramp_plans(chat_id)
        if slot_id is not None and plans:
            plan = next((p for p in plans if int(p.get("slot_id") or 1) == int(slot_id)), plans[0])
        else:
            plan = plans[0] if plans else database.get_ramp_plan(chat_id)
        if not isinstance(plan, dict) or not plan.get("rows"):
            bot.send_message(chat_id=chat_id, text="⚠️ Активного плану розгону ще немає. Створіть його в меню «🚀 План розгону».")
            return
        trades = database.get_journal_trades(chat_id)
        stats = journal_manager.compute_ramp_cycle_stats(trades, plan)
        cur = str(plan.get("currency") or (database.get_journal_settings(chat_id)).get("currency") or "")
        bot.send_message(chat_id=chat_id, text=journal_manager.format_ramp_cycle_report(stats, plan, currency=cur), parse_mode="HTML")
    except Exception as e:
        bot.send_message(chat_id=chat_id, text=f"⚠️ Помилка статистики розгону: {html.escape(str(e)[:140])}", parse_mode="HTML")


def _send_bvm_stats(chat_id):
    try:
        trades = database.get_journal_trades(chat_id)
        sigs = database.get_recent_closed_signals(limit=500)
        bvm = journal_manager.compare_bot_vs_manual(trades, sigs)
        cur = str((database.get_journal_settings(chat_id)).get("currency") or "")
        bot.send_message(chat_id=chat_id, text=v20.format_bvm_report(bvm, currency=cur), parse_mode="HTML")
    except Exception as e:
        bot.send_message(chat_id=chat_id, text=f"⚠️ Помилка звіту Бот vs Я: {html.escape(str(e)[:140])}", parse_mode="HTML")


def _send_discipline_heatmap(chat_id):
    try:
        trades = database.get_journal_trades(chat_id)
        dmap = journal_manager.get_daily_pnl_map(trades)
        plan = database.get_ramp_plan(chat_id)
        tgt = float(plan["rows"][0]["profit"]) if (isinstance(plan, dict) and plan.get("rows")) else 0.0
        buf = chart_generator.render_discipline_heatmap_png(dmap, daily_target=tgt)
        if buf:
            bot.send_photo(chat_id=chat_id, photo=buf, caption="🟩 <b>Календар дисципліни (35 днів)</b>", parse_mode="HTML")
        else:
            bot.send_message(chat_id=chat_id, text="⚠️ Немає угод у Щоденнику для побудови календаря.")
    except Exception as e:
        bot.send_message(chat_id=chat_id, text=f"⚠️ Помилка календаря: {html.escape(str(e)[:140])}", parse_mode="HTML")


def _handle_v20_callback(query, parts, chat_id):
    sub = parts[1] if len(parts) > 1 else "menu"
    if sub == "menu":
        bot.send_message(chat_id=chat_id, text="🚀 <b>Меню V20</b> — Паспорт дня, Сила валют, Канали/Фігури та аналітика:", parse_mode="HTML", reply_markup=_v20_menu_keyboard())
    elif sub == "passport":
        _send_day_passport(chat_id)
    elif sub == "strength":
        _send_currency_strength(chat_id)
    elif sub == "patterns":
        _send_patterns_scan(chat_id)
    elif sub == "mute_reset":
        v20.reset_ai_mutes(database)
        bot.send_message(chat_id=chat_id, text="♻️ Усі авто-вимкнені пари знову активні.")
    elif sub == "mute" and len(parts) > 2:
        p = parts[2]
        now_muted, _ = v20.toggle_pair_ai_mute(database, p)
        txt = f"⛔ {p} поставлено на паузу (день)." if now_muted else f"▶️ {p} увімкнено вручну!"
        bot.send_message(chat_id=chat_id, text=txt)
    elif sub == "why" and len(parts) > 2:
        p = parts[2]
        def _ww():
            try:
                fr = _fetch_frames_for_pair(p)
                rt = _get_runtime_settings()
                reg = v20.classify_pair_regime(fr.get("5m"), fr.get("15m"))
                muted = v20.is_pair_ai_muted(database, p)
                nb, nr = _news_block(p, rt)
                ch = cp.analyze_channel(fr.get("15m"))
                pat = cp.detect_latest_pattern(fr.get("15m"))
                px = float(fr["5m"]["close"].iloc[-1]) if fr.get("5m") is not None and not fr["5m"].empty else None
                rl = cp.analyze_round_level_confluence(p, px, None, ch["adx"] if ch else None, ch)
                raw_c = generate_candidates(p, fr, datetime.now(timezone.utc), dict(strategies_status), pair_enabled=database.get_pair_strategy_status)
                votes = [f"{c['strategy']} ({c['signal']})" for c in (raw_c or [])]
                txt = v20.format_why_no_signal(p, reg, muted, (nr if nb else None), ch, pat, rl, votes, rt["min_confidence"], rt["conflict_mode"])
                bot.send_message(chat_id=chat_id, text=txt, parse_mode="HTML")
            except Exception as e:
                bot.send_message(chat_id=chat_id, text=f"❌ Помилка діагностики: {html.escape(str(e)[:120])}", parse_mode="HTML")
        threading.Thread(target=_ww, daemon=True).start()
    elif sub == "bt30" and len(parts) > 3:
        p, sk = parts[2], parts[3]
        def _wb():
            try:
                from market_data import download_dukascopy_chunked
                df1m = download_dukascopy_chunked(p, days=30)
                res = v20.run_pair_quick_bt(p, df1m, sk)
                bot.send_message(chat_id=chat_id, text=v20.format_quick_bt(res), parse_mode="HTML")
            except Exception as e:
                bot.send_message(chat_id=chat_id, text=f"❌ Помилка 30д зрізу: {html.escape(str(e)[:120])}", parse_mode="HTML")
        threading.Thread(target=_wb, daemon=True).start()
    elif sub == "ai_audit":
        def _wa():
            try:
                plan = database.get_ramp_plan(chat_id) or {}
                trades = database.get_journal_trades(chat_id)
                sigs = database.get_recent_closed_signals(limit=500)
                st = journal_manager.compute_ramp_cycle_stats(trades, plan or {})
                bvm = journal_manager.compare_bot_vs_manual(trades, sigs)
                txt = ai_advisor_instance.audit_journal_cycle(st, bvm)
                bot.send_message(chat_id=chat_id, text=f"🧠 <b>ШІ-АУДИТ РОЗГОНУ</b>\n{html.escape(txt)}", parse_mode="HTML")
            except Exception as e:
                bot.send_message(chat_id=chat_id, text=f"⚠️ {html.escape(str(e)[:140])}", parse_mode="HTML")
        threading.Thread(target=_wa, daemon=True).start()


def handle_v20_command(update, context):
    if not is_allowed(update.effective_chat.id, update.effective_user.id):
        return
    update.effective_message.reply_text(
        "🌍 <b>Огляд ринку</b> — настрій дня, сила валют і коридори:",
        parse_mode="HTML", reply_markup=_v20_menu_keyboard(),
    )


def start_v20_alerts_loop():
    """Proactive high-impact news deep-dive alerts (~10 min ahead) with RSS + macro + AI forecast."""
    def _pair_ctx(p_name: str) -> str:
        try:
            frames = _fetch_frames_for_pair(p_name)
            df5 = frames.get("5m")
            if df5 is None or df5.empty:
                return ""
            regime = v20.classify_pair_regime(df5)
            last_c = float(df5["close"].iloc[-1])
            return f"{p_name}: {last_c:.5f}, режим={regime}"
        except Exception:
            return ""
    def _loop():
        while True:
            try:
                chats = list(AUTO_SCAN_CHATS) or list(ALLOWED_CHAT_IDS) or list(ADMIN_IDS)
                if chats:
                    macro_lbl = ""
                    try:
                        mb = cp.get_macro_barometer()
                        macro_lbl = str((mb or {}).get("summary") or (mb or {}).get("label") or "")
                    except Exception:
                        macro_lbl = ""
                    alerts = v20.check_upcoming_news_alerts(
                        get_upcoming_news,
                        list(PAIRS_MAP.keys()),
                        min_ahead_min=7,
                        max_ahead_min=14,
                        database_mod=database,
                        ai_analyzer_fn=ai_advisor_instance.analyze_upcoming_news,
                        macro_label=macro_lbl,
                        pair_context_fn=_pair_ctx,
                    )
                    for msg in alerts:
                        for cid in chats:
                            try:
                                bot.send_message(chat_id=cid, text=msg, parse_mode="HTML")
                            except Exception:
                                logger.debug("ignored exception", exc_info=True)
            except Exception as e:
                logger.debug(f"V20 alerts loop error: {e}")
            time.sleep(120)
    threading.Thread(target=_loop, daemon=True).start()


if __name__ == "__main__":
    main()
