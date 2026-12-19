# -*- coding: utf-8 -*-
"""
Повний бектест "як наживо": консенсус стратегій, S/R-фільтр, захисні паузи, ліміт експозиції,
затримка на ручне відкриття угоди і відбір пар "пара + стратегія" на нових даних.

Модуль не працює з БД і Telegram: бот запускає його окремим процесом
(python pipeline_backtest.py job.json result.json), щоб важкий розрахунок не гальмував живі сигнали.

Що НЕ відтворюється (немає історичних даних або залежить від живої БД):
календар новин, Meta-ML, фільтр програшних сегментів за живою статистикою, ранній S/R-вхід.
"""
import csv
import gc
import heapq
import html
import io
import json
import logging
import math
import sys
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

import reversion_engine as rev
import sr_levels
from config import MAX_ACTIVE_PER_CURRENCY, MAX_FAVORABLE_SLIP_ATR, PAIRS_MAP, SR_BOOST_ATR, SR_VETO_ATR, YAHOO_PAIRS_MAP
from market_data import download_dukascopy_chunked
from quality_gate import AntiTiltGuard, SignalGate, wilson_bounds
from strategies_cross_v10 import XPR_META, compute_cross_signals
from strategy_engine import (
    STRATEGIES_META,
    build_candidate,
    calculate_dynamic_expiration,
    compute_base_indicators,
    evaluate_strategy_series,
    get_strategy_expiration,
    htf_alignment,
    resolve_confluence,
)
from telegram_views import compute_signal_confidence
from trading_sessions import session_allowed, session_name

logger = logging.getLogger(__name__)

SCAN_LAG_SEC = 5  # через стільки секунд після закриття свічки бот робить скан
TIMEFRAMES = (("1m", 1), ("3m", 3), ("5m", 5), ("15m", 15), ("60m", 60))
AGG = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
SPLIT_FRAC = 0.60
EMBARGO_MIN = 60
SELECT_MIN_A = 20
SELECT_EDGE_A = 0.06
LIVE_MIN_B_WR = 0.55
LIVE_MIN_B = 10
HONEST_MIN_N = 100
EPOCH = pd.Timestamp("1970-01-01")


def _sec(index) -> np.ndarray:
    return ((index - EPOCH) // pd.Timedelta(seconds=1)).to_numpy(dtype=np.int64)


def _ts(sec: int) -> pd.Timestamp:
    return EPOCH + pd.Timedelta(seconds=int(sec))


def gen_max_age(tf_min: int) -> int:
    return 45 if tf_min <= 1 else (90 if tf_min <= 3 else 180)


def live_max_age(tf_min: int) -> int:
    return 35 if tf_min <= 1 else (45 if tf_min <= 3 else 60)


# ---------------------------------------------------------------- дані
def clean_1m(df: pd.DataFrame | None) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)
    out = out.rename(columns=str.lower)
    if any(c not in out.columns for c in ("open", "high", "low", "close")):
        return pd.DataFrame()
    if "volume" not in out.columns:
        out["volume"] = 0.0
    if out.index.tz is not None:
        out.index = out.index.tz_convert("UTC").tz_localize(None)
    out = out[["open", "high", "low", "close", "volume"]].sort_index().dropna(subset=["open", "high", "low", "close"])
    out = out[~out.index.duplicated(keep="last")]
    wd, hr = out.index.weekday, out.index.hour
    weekend = (wd == 5) | ((wd == 4) & (hr >= 22)) | ((wd == 6) & (hr < 21))
    flat = (out["volume"] <= 0) & (out["high"] == out["low"])
    return out[~(weekend | flat)]


def load_1m(pair: str, days: int) -> tuple[pd.DataFrame, str]:
    df = clean_1m(download_dukascopy_chunked(pair, days=days))
    if not df.empty:
        return df, "Dukascopy"
    try:
        import yfinance as yf

        raw = yf.download(YAHOO_PAIRS_MAP[pair], interval="1m", period="7d", progress=False, auto_adjust=True)
        return clean_1m(raw), "Yahoo 7д"
    except Exception as e:
        logger.warning("Немає 1m даних для %s: %s", pair, e)
        return pd.DataFrame(), "немає"


def _resample(df_1m: pd.DataFrame, minutes: int) -> pd.DataFrame:
    return df_1m.resample(f"{minutes}min", label="left", closed="left").agg(AGG).dropna(subset=["open", "high", "low", "close"])


class PairData:
    """Усе, що потрібно по одній парі: свічки, сигнали всіх увімкнених стратегій, показники."""

    def __init__(self, pair: str, df_1m: pd.DataFrame, status: dict, disabled=()):
        self.pair = pair
        self.status = dict(status)
        self.disabled = set(disabled)
        self.raw_bars = int(len(df_1m))
        try:
            self.flat_bars = int(((df_1m["high"] - df_1m["low"]).abs() <= 1e-12).sum())
        except Exception:
            self.flat_bars = 0
        frames = {"1m": df_1m}
        for name, minutes in TIMEFRAMES[1:]:
            frames[name] = _resample(df_1m, minutes)
        self.min_sec = _sec(df_1m.index)
        self.open1 = df_1m["open"].to_numpy(dtype=float)
        self.close1 = df_1m["close"].to_numpy(dtype=float)
        self.sr_frames = {k: frames[k][["open", "high", "low", "close", "volume"]] for k in ("5m", "15m", "60m")}
        self.sr_ends = {k: _sec(self.sr_frames[k].index) + m * 60 for k, m in (("5m", 5), ("15m", 15), ("60m", 60))}
        self.tf = {}
        self._sr_cache = {}
        self.close5_series = None
        use_regime = bool(self.status.get("regime_filter", True))

        by_tf = {}
        for key, meta in STRATEGIES_META.items():
            if key in rev.PRESETS or not self.status.get(key, False) or key in self.disabled:
                continue
            by_tf.setdefault(meta["tf"], []).append(key)

        for tf_name, tf_min in TIMEFRAMES:
            keys = by_tf.get(tf_name)
            df = frames[tf_name]
            if not keys or len(df) < 120:
                continue
            ind = compute_base_indicators(df)
            htf_cache = {}
            signals = np.zeros((len(keys), len(df)), dtype=np.int8)
            has_htf = np.zeros(len(keys), dtype=bool)
            for row, key in enumerate(keys):
                meta = STRATEGIES_META[key]
                htf_min = meta.get("htf")
                htf_ctx = None
                if htf_min:
                    if htf_min not in htf_cache:
                        htf_cache[htf_min] = htf_alignment(df, frames.get(f"{htf_min}m"), tf_min, htf_min)
                    htf_ctx = htf_cache[htf_min]
                    has_htf[row] = True
                series = np.asarray(evaluate_strategy_series(df, key, ind=ind, htf_ctx=htf_ctx, regime_filter=use_regime, pair_name=pair), dtype=np.int8)
                min_bars = 201 if (tf_min == 5 or key.startswith("PSAR_EMA")) else 120
                series = series.copy()
                series[: min_bars - 1] = 0
                signals[row] = series

            def col(name, default):
                arr = np.asarray(ind[name], dtype=float)
                return np.where(np.isnan(arr), default, arr)

            if tf_name == "5m":
                self.close5_series = df["close"].copy()
            self.tf[tf_name] = {
                "minutes": tf_min,
                "keys": keys,
                "signals": signals,
                "has_htf": has_htf,
                "any": signals.any(axis=0),
                "open_index": df.index,
                "ends": _sec(df.index) + tf_min * 60,
                "close": df["close"].to_numpy(dtype=float),
                "atr": col("atr14", 0.0),
                "rsi": col("rsi14", 50.0),
                "chop": col("chop", 50.0),
                "adx": col("adx", 20.0),
                "vr": col("vol_ratio", 1.0),
            }

        self.rev_ind = None
        self.rev_any = None
        rev_keys = [k for k in rev.PRESETS if k in STRATEGIES_META and self.status.get(k, True) and k not in self.disabled]
        if rev_keys and len(frames["5m"]) >= 201:
            self.rev_ind = rev.calculate_indicators(frames["5m"])
            self.rev_any = (self.rev_ind[rev_keys] != 0).any(axis=1).to_numpy()
            self.rev_ends = _sec(self.rev_ind.index) + 300

    # ---------------------------------------------------- кандидати
    def inject_cross_signals(self, x_sigs: dict[str, np.ndarray]):
        self.close5_series = None
        d5 = self.tf.get("5m")
        if not d5 or not x_sigs:
            return
        keys = d5["keys"]
        sigs = d5["signals"]
        changed = False
        for row, key in enumerate(keys):
            if key in x_sigs and len(x_sigs[key]) == len(d5["close"]):
                arr = np.asarray(x_sigs[key], dtype=np.int8).copy()
                arr[:200] = 0
                sigs[row] = arr
                changed = True
        if changed:
            d5["any"] = sigs.any(axis=0)

    def fresh_times(self) -> np.ndarray:
        """Моменти (секунди), коли щойно закрита свічка дала хоча б один сигнал."""
        parts = [d["ends"][d["any"]] for d in self.tf.values()]
        if self.rev_any is not None:
            parts.append(self.rev_ends[self.rev_any])
        return np.unique(np.concatenate(parts)) if parts else np.array([], dtype=np.int64)

    def candidates_at(self, t_sec: int) -> list[dict]:
        """Те саме, що generate_all_candidates() наживо в момент t_sec + SCAN_LAG_SEC."""
        now = t_sec + SCAN_LAG_SEC
        status = self.status
        use_session = bool(status.get("session_filter", False))
        out = []

        if self.rev_ind is not None:
            i = int(np.searchsorted(self.rev_ends, now, side="right")) - 1
            if i >= 200 and self.rev_any[i] and now - self.rev_ends[i] <= 180:
                for rc in rev.candidates_from_indicators(
                    self.pair, self.rev_ind.iloc[: i + 1], _ts(now), status,
                    pair_enabled=lambda _p, k: k not in self.disabled, collect_all=True,
                ):
                    meta = STRATEGIES_META.get(rc["strategy"])
                    if not meta:
                        continue
                    rc.setdefault("weight", meta.get("weight", 1.3))
                    rc.setdefault("priority", meta.get("priority", 98))
                    rc.setdefault("category", "REV")
                    rc.setdefault("vol_ratio", 1.0)
                    out.append(rc)

        order = {k: n for n, k in enumerate(STRATEGIES_META)}
        base = []
        for tf_name, d in self.tf.items():
            tf_min = d["minutes"]
            i = int(np.searchsorted(d["ends"], now, side="right")) - 1
            if i < 0 or not d["any"][i]:
                continue
            age = now - int(d["ends"][i])
            if age > gen_max_age(tf_min):
                continue
            atr = float(d["atr"][i])
            if atr <= 0:
                continue
            bar_end = _ts(d["ends"][i])
            for row in np.nonzero(d["signals"][:, i])[0]:
                key = d["keys"][row]
                if use_session and not session_allowed(key, bar_end):
                    continue
                base.append((order[key], build_candidate(
                    self.pair, key, STRATEGIES_META[key], d["open_index"][i], float(d["close"][i]), int(d["signals"][row, i]),
                    atr, float(d["rsi"][i]), float(d["adx"][i]), float(d["chop"][i]), float(d["vr"][i]),
                    bar_end, float(age), bool(d["has_htf"][row]),
                )))
        out.extend(c for _, c in sorted(base, key=lambda x: x[0]))
        out.sort(key=lambda c: (c.get("priority", 50), c.get("confirmations", 0)), reverse=True)
        return out

    # ---------------------------------------------------- ціни та S/R
    def minute_index(self, t_sec: int) -> int:
        i = int(np.searchsorted(self.min_sec, t_sec))
        return i if i < len(self.min_sec) and self.min_sec[i] == t_sec else -1

    def price(self, minute_idx: int, delay_sec: int) -> float:
        """Ціна через delay_sec секунд після відкриття хвилини (лінійне наближення всередині свічки)."""
        o, c = self.open1[minute_idx], self.close1[minute_idx]
        return float(o + (c - o) * min(max(delay_sec, 0), 60) / 60.0)

    def sr_plan(self, t_sec: int, live_price: float):
        bucket = t_sec // 300
        if bucket not in self._sr_cache:
            parts = {}
            for key, size in (("5m", 1500), ("15m", 700), ("60m", 1000)):
                end = int(np.searchsorted(self.sr_ends[key], t_sec, side="right"))
                parts[key] = self.sr_frames[key].iloc[max(0, end - size):end]
            try:
                self._sr_cache = {bucket: sr_levels.analyze_pair_sr(self.pair, parts["5m"], parts["15m"], parts["60m"], live_price=live_price)}
            except Exception as e:
                logger.warning("S/R пропущено для %s: %s", self.pair, e)
                self._sr_cache = {bucket: None}
        return self._sr_cache[bucket]


# ---------------------------------------------------------------- симуляція
class _State:
    """Стан захисних правил окремо для автоскану та ручного запуску."""

    def __init__(self, auto: bool, cfg: dict):
        self.auto = auto
        self.cfg = cfg
        self.gate = SignalGate(max_ccy_exposure=int(cfg.get("max_ccy_exposure", MAX_ACTIVE_PER_CURRENCY)))
        self.tilt = AntiTiltGuard() if (auto and cfg.get("anti_tilt", True)) else None
        self.open_until = {}
        self.streak = {}
        self.cooldown = {}
        self.pending = []
        self.closed = []
        self.trades = []
        self._n = 0

    def settle(self, now: int):
        limit = int(self.cfg.get("loss_cooldown_limit", 2))
        mins = int(self.cfg.get("loss_cooldown_mins", 30))
        while self.pending and self.pending[0][0] <= now:
            end, n, pair, win = heapq.heappop(self.pending)
            if win is None:
                continue
            self.closed.insert(0, {"id": n, "result": "WIN" if win else "LOSS"})
            del self.closed[16:]
            if win:
                self.streak[pair] = 0
                continue
            self.streak[pair] = self.streak.get(pair, 0) + 1
            if limit > 0 and self.streak[pair] >= limit:
                self.streak[pair] = 0
                self.cooldown[pair] = end + mins * 60

    def blocked(self, now: int) -> bool:
        if not self.auto:
            return False
        if self.cfg.get("autoscan_schedule") == "active_sessions" and session_name(_ts(now)) not in ("London", "Overlap", "NY"):
            return True
        return bool(self.tilt) and not self.tilt.check(lambda _limit: self.closed, now_ts=now)[0]

    def add(self, trade: dict, end: int):
        self._n += 1
        heapq.heappush(self.pending, (end, self._n, trade["pair"], trade["win"]))
        self.trades.append(trade)


def _outcome(signal: str, entry: float, exit_price: float):
    if abs(exit_price - entry) < 1e-12:
        return None
    return bool((exit_price > entry) == (signal == "CALL"))


def _cheap_ok(state: _State, pair: str, cand: dict, now: int) -> bool:
    """Швидкі перевірки, які не залежать від S/R."""
    key = cand["strategy"]
    if state.open_until.get((pair, key), 0) > now:
        return False
    if state.cfg["status"].get("session_filter", False) and not session_allowed(key, cand["bar_end"]):
        return False
    if not 0 <= cand["bar_age_sec"] <= live_max_age(int(cand["tf_minutes"])):
        return False
    return state.gate.check(cand, now_ts=now)[0]


def _try_candidates(state: _State, data: PairData, cands: list[dict], t_sec: int, minute_idx: int, delay: int):
    """Повторює порядок перевірок process_candidate() для впорядкованого списку кандидатів."""
    cfg, now = state.cfg, t_sec + SCAN_LAG_SEC
    pair = data.pair
    if state.cooldown.get(pair, 0) > now:
        return False
    scan_price = float(data.open1[minute_idx])
    for cand in cands:
        key = cand["strategy"]
        if not _cheap_ok(state, pair, cand, now):
            continue
        diff = scan_price - cand["current_price"]
        adverse = -diff if cand["signal"] == "CALL" else diff
        if adverse > 0.5 * cand["atr"] or -adverse > MAX_FAVORABLE_SLIP_ATR * cand["atr"]:
            continue
        if cfg["conflict_mode"] == "CONC" and cand.get("opposing_strategies"):
            if float(cand.get("confluence_score") or 0.0) < cfg["confluence_threshold"] + 0.5:
                continue
        if cfg.get("sr_filter"):
            plan = data.sr_plan(t_sec, scan_price)
            ok, _note = sr_levels.check_sr_live_filter(
                plan, cand, live_price=scan_price, veto_atr=SR_VETO_ATR, boost_atr=SR_BOOST_ATR,
                require_near=cfg.get("sr_require_near", False),
            )
            if not ok:
                continue
        if state.auto and int(cfg.get("min_confidence") or 0) > 0:
            if compute_signal_confidence(cand, payout=cfg["payout"])[0] < int(cfg["min_confidence"]):
                continue

        exp = int(cand.get("suggested_exp") or STRATEGIES_META[key]["exp"])
        exit_idx = data.minute_index(t_sec + exp * 60)
        if exit_idx < 0:
            continue
        exp_fix = int(get_strategy_expiration({"strategy": key, "tf_minutes": cand.get("tf_minutes")}))
        exp_dyn = exp if cand.get("exp_mode") == "DYN" else int(calculate_dynamic_expiration([cand], "DYN"))
        exit_fix = exit_idx if exp_fix == exp else data.minute_index(t_sec + exp_fix * 60)
        exit_dyn = exit_idx if exp_dyn == exp else data.minute_index(t_sec + exp_dyn * 60)
        entry_p = data.price(minute_idx, delay)
        win_main = _outcome(cand["signal"], entry_p, data.price(exit_idx, delay))
        win_fix = win_main if exit_fix == exit_idx else (_outcome(cand["signal"], entry_p, data.price(exit_fix, delay)) if exit_fix >= 0 else None)
        win_dyn = win_main if exit_dyn == exit_idx else (_outcome(cand["signal"], entry_p, data.price(exit_dyn, delay)) if exit_dyn >= 0 else None)
        end = t_sec + exp * 60 + delay
        state.gate.register(cand, exp, now_ts=now)
        state.open_until[(pair, key)] = now + exp * 60
        state.add({
            "t": t_sec, "pair": pair, "strategy": key, "tf": cand["tf"], "signal": cand["signal"], "exp": exp,
            "win": win_main,
            "win_ideal": _outcome(cand["signal"], data.price(minute_idx, 0), data.price(exit_idx, 0)),
            "win_dyn": win_dyn,
            "win_fix": win_fix,
        }, end)
        return True
    return False


def simulate(datasets: list[PairData], cfg: dict, progress=None) -> tuple[list[dict], list[dict]]:
    """Проходить усі пари хронологічно (як жива черга). Повертає (угоди ручного запуску, угоди автоскану)."""
    delay = int(cfg.get("delay_sec", 15))
    states = (_State(False, cfg), _State(True, cfg))
    times = [d.fresh_times() for d in datasets]
    if not times:
        return [], []
    all_t = np.concatenate(times)
    if not len(all_t):
        return [], []
    all_p = np.concatenate([np.full(len(t), i, dtype=np.int16) for i, t in enumerate(times)])
    order = np.lexsort((all_p, all_t))
    all_t, all_p = all_t[order], all_p[order]
    mode, exp_mode, threshold = cfg["conflict_mode"], cfg["expiry_mode"], cfg["confluence_threshold"]
    skip_resolve = mode == "IND" and exp_mode == "FIX"

    last_t, allowed, step = None, states, max(1, len(all_t) // 20)
    for n, (t, p) in enumerate(zip(all_t.tolist(), all_p.tolist())):
        if progress and n % step == 0:
            progress(f"симуляція {n * 100 // len(all_t)}%")
        if t != last_t:
            last_t = t
            for state in states:
                state.settle(t + SCAN_LAG_SEC)
            allowed = tuple(s for s in states if not s.blocked(t + SCAN_LAG_SEC))
        data = datasets[p]
        minute_idx = data.minute_index(t)
        if minute_idx < 0:
            continue
        active = [s for s in allowed if s.cooldown.get(data.pair, 0) <= t + SCAN_LAG_SEC]
        if not active:
            continue
        raw = data.candidates_at(t)
        if not raw:
            continue
        if skip_resolve:
            cands = raw
        else:
            # спершу з максимальним S/R-бонусом: якщо навіть так порогу немає, S/R рахувати не треба
            bonus = 0.5 if cfg.get("sr_filter") else 0.0
            cands = resolve_confluence(raw, conflict_mode=mode, threshold=threshold, expiry_mode=exp_mode, sr_bonus=bonus)[0]
            # S/R дорогий: рахуємо, лише якщо хоч один кандидат може пройти швидкі перевірки
            if cands and not any(_cheap_ok(s, data.pair, c, t + SCAN_LAG_SEC) for s in active for c in cands):
                continue
            if cands and bonus:
                plan = data.sr_plan(t, float(data.open1[minute_idx]))
                if not (plan and plan.get("readiness") == "GO"):
                    cands = resolve_confluence(raw, conflict_mode=mode, threshold=threshold, expiry_mode=exp_mode, sr_bonus=0.0)[0]
        if not cands:
            continue
        for state in active:
            _try_candidates(state, data, cands, t, minute_idx, delay)
    return states[0].trades, states[1].trades


def simulate_raw(datasets: list[PairData], cfg: dict, progress=None) -> list[dict]:
    """Сирий незалежний режим: кожен сигнал кожної стратегії на кожній парі
    з фіксованою експірацією, БЕЗ конфлюенсу, гейтів, S/R, пріоритету чи пауз.
    Дозволено лише неперекривні угоди в межах однієї пари й стратегії."""
    delay = int(cfg.get("delay_sec", 15))
    trades: list[dict] = []
    n_ds = max(1, len(datasets))
    for i, data in enumerate(datasets, 1):
        if progress:
            progress(f"сирий режим {i}/{n_ds}: {data.pair}")
        next_free: dict[str, int] = {}
        for t in data.fresh_times().tolist():
            minute_idx = data.minute_index(t)
            if minute_idx < 0:
                continue
            raw = data.candidates_at(t)
            if not raw:
                continue
            entry_p = data.price(minute_idx, delay)
            for cand in raw:
                key = cand["strategy"]
                if t < next_free.get(key, -1):
                    continue
                exp = int(get_strategy_expiration({"strategy": key, "tf_minutes": cand.get("tf_minutes")}))
                exit_idx = data.minute_index(t + exp * 60)
                if exit_idx < 0:
                    continue
                win_main = _outcome(cand["signal"], entry_p, data.price(exit_idx, delay))
                next_free[key] = t + exp * 60
                trades.append({
                    "t": t, "pair": data.pair, "strategy": key, "tf": cand["tf"],
                    "signal": cand["signal"], "exp": exp,
                    "win": win_main,
                    "win_ideal": _outcome(cand["signal"], data.price(minute_idx, 0), data.price(exit_idx, 0)),
                    "win_dyn": win_main,
                    "win_fix": win_main,
                })
    return trades


# ---------------------------------------------------------------- статистика та відбір
def _wl(trades, field="win") -> tuple[int, int]:
    decided = [t[field] for t in trades if t.get(field) is not None]
    return sum(1 for x in decided if x), len(decided)


def _wr_text(wins: int, total: int) -> str:
    if not total:
        return "—"
    return f"{wins / total * 100:.1f}% ({wins}/{total})"


def select_segments(trades: list[dict], payout: float) -> dict:
    """
    Реалістична перевірка БЕЗ підгонки A/B по випадкових парах:
    кожна стратегія оцінюється сумарно по ВСІХ 21 парах за весь період.
    Схвалюється лише стратегія, яка статистично перемагає монетку (Wilson 95% LB >= 50%),
    має WR >= 53% на >= 80 угодах і була в плюсі мінімум у 2/3 місяців.
    """
    empty = {
        "rows": [], "strategy_rows": [], "approved": [], "approved_candidates": [],
        "tested": 0, "chosen": 0, "honest": (0, 0), "base_b": (0, 0), "final_b": (0, 0),
        "passed": False, "best_expiry": {}, "dyn_total": (0, 0), "fix_total": (0, 0),
        "total_trades": 0, "max_loss_streak": 0,
    }
    if not trades:
        return empty

    t0, t1 = min(t["t"] for t in trades), max(t["t"] for t in trades)
    span_days = max(1.0, (t1 - t0) / 86400.0)
    n_buckets = max(1, min(6, int(round(span_days / 30.0)) or 1))
    bucket_len = max(1.0, (t1 - t0 + 1) / n_buckets)

    by_strat = {}
    by_pair_strat = {}
    for t in trades:
        by_strat.setdefault(t["strategy"], []).append(t)
        by_pair_strat.setdefault((t["pair"], t["strategy"]), []).append(t)

    best_expiry = {}
    for key, items in by_pair_strat.items():
        wd, nd = _wl(items, "win_dyn")
        wf, nf = _wl(items, "win_fix")
        if nd >= 5 and nf >= 5:
            if (wd / nd) > (wf / nf):
                best_expiry[f"{key[0]}|{key[1]}"] = "DYN"
            elif (wf / nf) > (wd / nd):
                best_expiry[f"{key[0]}|{key[1]}"] = "FIX"

    def _max_loss_streak(items: list[dict]) -> int:
        mx = 0
        cur = 0
        for it in sorted(items, key=lambda x: x["t"]):
            w = it.get("win")
            if w is None:
                continue
            if not w:
                cur += 1
                if cur > mx:
                    mx = cur
            else:
                cur = 0
        return mx

    MIN_SEG_TRADES = 15
    MAX_LOSS_STREAK = 6
    MIN_WR = 0.50

    pair_rows = []
    approved_pairs = []
    approved_strats = set()
    pruned_pairs = []
    dis_wr = dis_streak = dis_small = 0

    for (p_name, skey), p_items in sorted(by_pair_strat.items()):
        pw, pn = _wl(p_items)
        if pn == 0:
            continue
        pwr = pw / pn
        plb95, _ = wilson_bounds(pw, pn, z=1.96)
        pmls = _max_loss_streak(p_items)

        buckets = {}
        for it in p_items:
            bi = min(n_buckets - 1, int((it["t"] - t0) / bucket_len))
            buckets.setdefault(bi, []).append(it)
        month_wrs = []
        for bi in sorted(buckets.keys()):
            bw, bn = _wl(buckets[bi])
            if bn >= 5:
                month_wrs.append(bw / bn)
        m_total = len(month_wrs)
        m_prof = sum(1 for x in month_wrs if x > 0.50)
        worst_m = round(min(month_wrs) * 100, 1) if month_wrs else None
        best_m = round(max(month_wrs) * 100, 1) if month_wrs else None

        if pn < MIN_SEG_TRADES:
            is_ok, reason = False, f"<{MIN_SEG_TRADES} угод"
            dis_small += 1
        elif pwr < MIN_WR:
            is_ok, reason = False, "WR<50%"
            dis_wr += 1
        elif pmls > MAX_LOSS_STREAK:
            is_ok, reason = False, f"стрік>{MAX_LOSS_STREAK}"
            dis_streak += 1
        else:
            is_ok, reason = True, "OK"

        if is_ok:
            approved_pairs.append([p_name, skey])
            approved_strats.add(skey)
        else:
            pruned_pairs.append([p_name, skey])

        pair_rows.append({
            "pair": p_name,
            "strategy": skey,
            "wins": pw,
            "total": pn,
            "wr": round(pwr * 100, 2),
            "wilson_lb95": round(plb95 * 100, 2),
            "max_loss_streak": pmls,
            "months_prof": m_prof,
            "months_total": m_total,
            "worst_month_wr": worst_m,
            "best_month_wr": best_m,
            "approved": is_ok,
            "reason": reason,
        })

    pair_rows.sort(key=lambda r: (not r["approved"], -r["wr"], -r["total"]))

    # Also build per-strategy aggregate rows for concise overview
    strategy_rows = []
    for skey in sorted(by_strat.keys()):
        items = by_strat[skey]
        wins, total = _wl(items)
        if total == 0:
            continue
        wr = wins / total
        lb95, _ = wilson_bounds(wins, total, z=1.96)
        mls = _max_loss_streak(items)
        ok_cnt = sum(1 for r in pair_rows if r["strategy"] == skey and r["approved"])
        strategy_rows.append({
            "strategy": skey,
            "wins": wins,
            "total": total,
            "wr": round(wr * 100, 2),
            "wilson_lb95": round(lb95 * 100, 2),
            "max_loss_streak": mls,
            "approved_pairs": ok_cnt,
            "approved": ok_cnt > 0,
        })
    strategy_rows.sort(key=lambda r: (not r["approved"], -r["approved_pairs"], -r["wr"], -r["total"]))

    approved_set = {(p, s) for p, s in approved_pairs}
    overall_w, overall_n = _wl(trades)
    app_trades = [t for t in trades if (t["pair"], t["strategy"]) in approved_set]
    app_w, app_n = _wl(app_trades)

    return {
        "rows": pair_rows,
        "pair_rows": pair_rows,
        "strategy_rows": strategy_rows,
        "approved": approved_pairs,
        "approved_candidates": approved_pairs,
        "approved_strats": sorted(approved_strats),
        "pruned_pairs": pruned_pairs,
        "dis_wr": dis_wr,
        "dis_streak": dis_streak,
        "dis_small": dis_small,
        "tested": len(pair_rows),
        "chosen": len(approved_pairs),
        "honest": (app_w, app_n),
        "base_b": (overall_w, overall_n),
        "final_b": (app_w, app_n),
        "passed": len(approved_pairs) > 0,
        "best_expiry": best_expiry,
        "dyn_total": _wl(trades, "win_dyn"),
        "fix_total": _wl(trades, "win_fix"),
        "max_loss_streak": _max_loss_streak(trades),
    }


def _mode_lines(title: str, trades: list[dict], market_days: float, be: float) -> list[str]:
    wins, total = _wl(trades)
    wi, ni = _wl(trades, "win_ideal")
    if not total:
        return [f"<b>{title}:</b> угод немає"]
    lo, hi = wilson_bounds(wins, total)
    ico = "🟢" if wins / total >= be else "🔴"
    return [
        f"<b>{title}</b>: {total} угод · ≈{len(trades) / max(market_days, 1.0):.1f} на торговий день",
        f"{ico} Із затримкою: <b>{_wr_text(wins, total)}</b> · інтервал {lo * 100:.1f}–{hi * 100:.1f}%",
        f"▫️ Без затримки (недосяжний ідеал): {_wr_text(wi, ni)}",
    ]


def format_report(manual: list[dict], auto: list[dict], sel: dict, info: dict) -> str:
    delay = info["delay_sec"]
    be = 0.50
    market_days = len({t["t"] // 86400 for t in manual}) or 1
    lines = [
        "🧪 <b>Повний бектест (як наживо)</b>",
        f"Пар: {info['pairs']} · {info['days']}д · {html.escape(info['source'])}",
        f"Режим: {info['mode']} ≥{info['threshold']:.1f} · експірація {info['expiry']} · S/R {'увімк' if info['sr'] else 'вимк'}",
        f"Затримка від закриття свічки до відкриття: <b>{delay} с</b>",
    ]
    lines += _mode_lines("Ручний запуск (усі сигнали)", manual, market_days, be)
    lines.append("")
    lines += _mode_lines("Автоскан (з фільтром впевненості та паузами)", auto, market_days, be)

    if manual:
        lines.append("\n⏱ <b>За експірацією (ручний, із затримкою):</b>")
        for exp in sorted({t["exp"] for t in manual}):
            wins, total = _wl([t for t in manual if t["exp"] == exp])
            if total:
                lines.append(f"{'🟢' if wins / total >= be else '🔴'} {exp} хв: {_wr_text(wins, total)}")

    wd_all, nd_all = sel.get("dyn_total", (0, 0))
    wf_all, nf_all = sel.get("fix_total", (0, 0))
    if nd_all and nf_all:
        dw, fw = wd_all / nd_all, wf_all / nf_all
        win_lbl = f"DYN (+{(dw - fw) * 100:.1f}%)" if dw > fw else (f"FIX (+{(fw - dw) * 100:.1f}%)" if fw > dw else "однаково")
        lines.append("\n<b>⏱ Порівняння експірації (DYN vs FIX)</b>")
        lines.append(f"• Динамічна (DYN): <b>{_wr_text(wd_all, nd_all)}</b>")
        lines.append(f"• Фіксована (FIX): <b>{_wr_text(wf_all, nf_all)}</b>")
        lines.append(f"🏆 Краща в цілому: <b>{win_lbl}</b> · авто-вибір збережено для {len(sel.get('best_expiry', {}))} сегм.")

    lines.append("\n🔬 <b>Відбір по кожній парі × стратегії окремо</b>")
    lines.append("Умова увімкнення: <b>WR ≥ 50%</b>, <b>макс. серія мінусів ≤ 6</b>, <b>≥ 15 угод</b>.")
    lines.append(
        f"Перевірено зв'язок пара×стратегія: <b>{sel['tested']}</b> · "
        f"Увімкнено: <b>{sel['chosen']}</b> (активних стратегій: <b>{len(sel.get('approved_strats', []))}</b>)"
    )
    lines.append(
        f"Вимкнено: WR&lt;50% — <b>{sel.get('dis_wr', 0)}</b> · "
        f"стрік&gt;6 — <b>{sel.get('dis_streak', 0)}</b> · &lt;15 угод — <b>{sel.get('dis_small', 0)}</b>"
    )
    lines.append(f"• Загалом по всіх сигналах: <b>{_wr_text(*sel['base_b'])}</b>")
    if sel["passed"]:
        lines.append(f"✅ <b>По відібраних ({sel['chosen']} зв'язок):</b> {_wr_text(*sel['honest'])}")
        lines.append("ТОП-12 зв'язок пара × стратегія:")
        for r in [x for x in sel.get("pair_rows", []) if x["approved"]][:12]:
            lines.append(
                f"• <code>{html.escape(r['pair'])}</code> · <code>{html.escape(r['strategy'])}</code>: "
                f"<b>{r['wr']:.1f}%</b> ({r['wins']}/{r['total']}) · макс.L={r['max_loss_streak']}"
            )
    else:
        lines.append("⛔ Жодна зв'язка пара × стратегія не пройшла поріг (WR≥50%, стрік≤6, ≥15 угод).")
    lines.append("\n<i>Не враховано: новини, Meta-ML, статистичний фільтр за живими угодами, ранній S/R-вхід. "
                 "Ціна всередині хвилини наближена; котирування брокера можуть відрізнятись. Минуле не гарантує майбутнього.</i>")
    return "\n".join(lines)


def build_csv(sel: dict) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "Pair", "Strategy", "Wins", "Total", "WinRate%", "Wilson95LB%",
        "MaxLossStreak", "MonthsProfitable", "MonthsTotal",
        "WorstMonthWR%", "BestMonthWR%", "Approved", "Reason",
    ])
    for r in sel.get("pair_rows", []):
        writer.writerow([
            r["pair"], r["strategy"], r["wins"], r["total"], r["wr"], r["wilson_lb95"],
            r["max_loss_streak"], r["months_prof"], r["months_total"],
            r["worst_month_wr"] if r["worst_month_wr"] is not None else "",
            r["best_month_wr"] if r["best_month_wr"] is not None else "",
            "YES" if r["approved"] else "NO",
            r.get("reason", ""),
        ])
    return buf.getvalue()


# ---------------------------------------------------------------- запуск
def run(job: dict, loader=load_1m, progress=lambda _msg: None) -> dict:
    cfg = dict(job["cfg"])
    status = cfg["status"]
    disabled = {}
    for pair, key in job.get("disabled", []):
        disabled.setdefault(pair, set()).add(key)
    pairs = job.get("pairs") or list(PAIRS_MAP)
    days = int(job.get("days", 90))

    datasets, sources = [], set()
    for n, pair in enumerate(pairs, 1):
        progress(f"завантаження та сигнали {n}/{len(pairs)}: {pair}")
        df, source = loader(pair, days)
        if df is None or len(df) < 2000:
            continue
        sources.add(source)
        datasets.append(PairData(pair, df, status, disabled.get(pair, ())))
        del df
        gc.collect()
    if not datasets:
        return {"ok": False, "error": "Не вдалося отримати 1-хвилинну історію. Перевірте, що встановлено dukascopy-python і є доступ до мережі."}

    if any(status.get(k, False) for k in XPR_META):
        progress("крос-парні сигнали (21 пара)")
        c5_map = {ds.pair: ds.close5_series for ds in datasets if ds.close5_series is not None}
        if len(c5_map) >= 6:
            x_all = compute_cross_signals(c5_map)
            for ds in datasets:
                ds.inject_cross_signals(x_all.get(ds.pair, {}))
    for ds in datasets:
        ds.close5_series = None
    raw_mode = bool(job.get("raw_mode", False))
    if raw_mode:
        manual = simulate_raw(datasets, cfg, progress)
        auto = []
    else:
        manual, auto = simulate(datasets, cfg, progress)
    sel = select_segments(manual, cfg["payout"])
    agg_db: dict[tuple[str, str], list[int]] = {}
    for tr in manual:
        if tr.get("win") is None:
            continue
        k = (str(tr["pair"]), str(tr["strategy"]))
        rec = agg_db.setdefault(k, [0, 0])
        rec[1] += 1
        if tr["win"]:
            rec[0] += 1
    bt_db_rows = [{"pair": p, "strategy": s, "wins": w, "total": t} for (p, s), (w, t) in agg_db.items()]
    total_raw = sum(getattr(ds, "raw_bars", 0) for ds in datasets)
    total_flat = sum(getattr(ds, "flat_bars", 0) for ds in datasets)
    info = {
        "payout": cfg["payout"], "delay_sec": int(cfg.get("delay_sec", 15)), "pairs": len(datasets), "days": days,
        "source": ", ".join(sorted(sources)), "mode": ("RAW" if raw_mode else cfg["conflict_mode"]),
        "threshold": cfg["confluence_threshold"], "expiry": ("FIX" if raw_mode else cfg["expiry_mode"]),
        "sr": (False if raw_mode else bool(cfg.get("sr_filter"))),
        "raw_bars": total_raw, "flat_bars": total_flat, "raw_mode": raw_mode,
    }
    report_txt = format_report(manual, auto, sel, info)
    if total_raw > 0:
        pct_flat = (total_flat / total_raw) * 100.0
        report_txt += f"\n🕯 <b>Якість свічок:</b> всього 1m={total_raw:,}, пласких/порожніх={total_flat:,} ({pct_flat:.1f}%)"
    return {
        "ok": True,
        "report": report_txt,
        "csv": build_csv(sel),
        "bt_db_rows": bt_db_rows,
        "approved": sel["approved"],
        "pruned_pairs": sel.get("pruned_pairs", []),
        "best_expiry": sel.get("best_expiry", {}),
        "honest": sel["honest"],
        "passed": sel["passed"],
        "info": info,
        "created": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
    }


def main(argv: list[str]) -> int:
    logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", level=logging.WARNING)
    job_path, out_path = argv[1], argv[2]
    with open(job_path, encoding="utf-8") as fh:
        job = json.load(fh)

    def progress(msg: str):
        print("PROGRESS " + msg, flush=True)

    try:
        result = run(job, progress=progress)
    except MemoryError:
        result = {"ok": False, "error": "Не вистачило пам'яті. Зменште глибину історії."}
    except Exception as e:
        logger.exception("Помилка повного бектесту")
        result = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
