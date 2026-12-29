# -*- coding: utf-8 -*-
"""
Повний бектест "як наживо" (V25):
- глибина до 365д (послідовне завантаження з очисткою пам'яті);
- Walk-Forward (8 міс train → 4 міс сліпий OOS) з ембарго 240 хв;
- сітка фіксованих експірацій по ТФ, обмежена зверху MAX_EXP_MIN = 240 хв (4 год);
- мульти-ТФ тест графічних фігур CP_* (5m / 15m / 30m / 60m);
- MTF-контекст (тренд vs флет на 60m за ADX>=22, строго каузально);
- 5 режимів відбору (v24 / med / lb50 / oos57).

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

import channels_patterns as cp
import reversion_engine as rev
import sr_levels
from config import BT_SPREAD_PIPS, MAX_ACTIVE_PER_CURRENCY, MAX_FAVORABLE_SLIP_ATR, PAIRS_MAP, SR_BOOST_ATR, SR_VETO_ATR, YAHOO_PAIRS_MAP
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
TIMEFRAMES = (("1m", 1), ("3m", 3), ("5m", 5), ("15m", 15), ("30m", 30), ("60m", 60))
AGG = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
SPLIT_FRAC = 8.0 / 12.0  # 8 міс train -> 4 міс сліпий OOS для 365д (4м->2м для 180д)
MAX_EXP_MIN = 240  # верхня межа експірації: 4 години
EMBARGO_MIN = 240  # ембарго >= макс. експірації, щоб угоди train не перекривали OOS
EXP_GRID_BY_TF = {
    1: (3, 5, 10, 15),
    3: (3, 6, 9, 12, 15, 20),
    5: (5, 10, 15, 20, 25, 30),
    15: (15, 30, 45, 60),
    30: (30, 60, 120),
    60: (60, 120, 240),
}
MTF_CP_TIMEFRAMES = (("1m", 1), ("3m", 3), ("5m", 5), ("15m", 15), ("30m", 30), ("60m", 60))
MTF_CP_FAST_TFS = {"1m", "3m"}
MTF_CP_FAST_BASES = {"CP_CH_FLAT", "CP_CH_TREND", "CP_RECT_BRK"}
HTF_TREND_ADX = 22.0
BT_TIERS = ("v24", "med", "lb50", "oos57")
BT_TIER_LABELS = {
    "v24": "WR≥50% (V24)",
    "med": "WR≥55% + стаб.",
    "lb50": "WilsonLB≥50%",
    "oos57": "OOS WR≥57%",
}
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


def _exp_grid_for_tf(tf_min: int, base_exp: int) -> list[int]:
    """Повертає відсортований список фіксованих експірацій (<= MAX_EXP_MIN = 240 хв)."""
    grid = set(EXP_GRID_BY_TF.get(int(tf_min), (min(int(base_exp), MAX_EXP_MIN),)))
    if 1 <= int(base_exp) <= MAX_EXP_MIN:
        grid.add(int(base_exp))
    return sorted(e for e in grid if 1 <= e <= MAX_EXP_MIN)


def _unique_cp_base_keys() -> list[tuple[str, str]]:
    """Дедупліковані базові CP_* стратегії для мульти-ТФ тесту (без дублювання *_5M та *_15M)."""
    seen_base = set()
    out = []
    for key in sorted(cp.CP_META.keys()):
        base = key
        for suf in ("_15M", "_5M", "_30M", "_60M"):
            if base.endswith(suf):
                base = base[: -len(suf)]
                break
        if base in seen_base:
            continue
        seen_base.add(base)
        out.append((base, key))
    return out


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

    def __init__(self, pair: str, df_1m: pd.DataFrame, status: dict, disabled=(), raw_mode: bool = False, mtf_cp: bool = False):
        self.pair = pair
        self.cost = float(BT_SPREAD_PIPS) * pip_size(pair)
        self.status = dict(status)
        self.disabled = set(disabled)
        self.raw_mode = bool(raw_mode)
        self.mtf_cp = bool(mtf_cp)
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
        if not self.raw_mode:
            self.sr_frames = {k: frames[k][["open", "high", "low", "close", "volume"]] for k in ("5m", "15m", "60m")}
            self.sr_ends = {k: _sec(self.sr_frames[k].index) + m * 60 for k, m in (("5m", 5), ("15m", 15), ("60m", 60))}
        else:
            self.sr_frames = {}
            self.sr_ends = {}
        self.tf = {}
        self.mtf_cp_tf = {}
        self._sr_cache = {}
        self.close5_series = None
        use_regime = bool(self.status.get("regime_filter", True))

        # 60m ADX для каузального MTF-контексту (TREND vs FLAT)
        self.htf60_ends = np.array([], dtype=np.int64)
        self.htf60_adx = np.array([], dtype=float)
        df60 = frames.get("60m")
        if df60 is not None and len(df60) >= 60:
            ind60 = compute_base_indicators(df60)
            adx60 = np.asarray(ind60["adx"], dtype=float)
            self.htf60_ends = _sec(df60.index) + 3600
            self.htf60_adx = np.where(np.isnan(adx60), 20.0, adx60)

        by_tf = {}
        for key, meta in STRATEGIES_META.items():
            if key in rev.PRESETS or not self.status.get(key, False) or key in self.disabled:
                continue
            by_tf.setdefault(meta["tf"], []).append(key)

        ind_cache = {}
        for tf_name, tf_min in TIMEFRAMES:
            keys = by_tf.get(tf_name)
            df = frames[tf_name]
            need_mtf_here = self.mtf_cp and any(t == tf_name for t, _ in MTF_CP_TIMEFRAMES) and len(df) >= 120
            if (not keys or len(df) < 120) and not need_mtf_here:
                continue
            ind = compute_base_indicators(df)
            ind_cache[tf_name] = ind

            if keys and len(df) >= 120:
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

        # Мульти-ТФ тест графічних фігур CP_* (5m / 15m / 30m / 60m)
        if self.mtf_cp:
            cp_bases = _unique_cp_base_keys()
            for tf_name, tf_min in MTF_CP_TIMEFRAMES:
                df = frames.get(tf_name)
                if df is None or len(df) < 120:
                    continue
                ind = ind_cache.get(tf_name) or compute_base_indicators(df)
                ends = _sec(df.index) + tf_min * 60
                mtf_sigs = {}
                for base, src_key in cp_bases:
                    if tf_name in MTF_CP_FAST_TFS and base not in MTF_CP_FAST_BASES:
                        continue
                    try:
                        s = np.asarray(cp.evaluate_cp_series(df, src_key, ind=ind), dtype=np.int8).copy()
                    except Exception as e:
                        logger.warning("MTF CP %s@%s пропущено для %s: %s", base, tf_name, pair, e)
                        continue
                    s[:120] = 0
                    if s.any():
                        mtf_sigs[f"{base}@{tf_name}"] = s
                if mtf_sigs:
                    self.mtf_cp_tf[tf_name] = {
                        "minutes": tf_min,
                        "ends": ends,
                        "signals": mtf_sigs,
                    }

        self.rev_ind = None
        self.rev_any = None
        rev_keys = [k for k in rev.PRESETS if k in STRATEGIES_META and self.status.get(k, True) and k not in self.disabled]
        if rev_keys and len(frames["5m"]) >= 201:
            self.rev_ind = rev.calculate_indicators(frames["5m"])
            self.rev_any = (self.rev_ind[rev_keys] != 0).any(axis=1).to_numpy()
            self.rev_ends = _sec(self.rev_ind.index) + 300

    def htf60_regime_at(self, t_sec: int) -> str:
        """Строго каузальний режим 60m (TREND/FLAT) за останньою закритою годинною свічкою."""
        if not len(self.htf60_ends):
            return "FLAT"
        i = int(np.searchsorted(self.htf60_ends, t_sec, side="right")) - 1
        if i < 0:
            return "FLAT"
        return "TREND" if float(self.htf60_adx[i]) >= HTF_TREND_ADX else "FLAT"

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
    def outcome(self, signal: str, entry: float, exit_price: float):
        """Результат з урахуванням спреду/штрафу входу (BT_SPREAD_PIPS)."""
        return _outcome(signal, entry, exit_price, self.cost)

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


def pip_size(pair: str) -> float:
    return 0.01 if "JPY" in str(pair).upper() else 0.0001


def _outcome(signal: str, entry: float, exit_price: float, cost: float = 0.0):
    """WIN/LOSS/None(повернення). cost — штраф входу в одиницях ціни (спред/різниця котирувань брокера):
    CALL виграє лише якщо exit > entry + cost, PUT — якщо exit < entry - cost."""
    if abs(exit_price - entry) < 1e-12:
        return None
    move = (exit_price - entry) if signal == "CALL" else (entry - exit_price)
    return bool(move - max(0.0, cost) > 0)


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

        exp = min(int(cand.get("suggested_exp") or STRATEGIES_META[key]["exp"]), MAX_EXP_MIN)
        exit_idx = data.minute_index(t_sec + exp * 60)
        if exit_idx < 0:
            continue
        exp_fix = min(int(get_strategy_expiration({"strategy": key, "tf_minutes": cand.get("tf_minutes")})), MAX_EXP_MIN)
        exp_dyn = exp if cand.get("exp_mode") == "DYN" else min(int(calculate_dynamic_expiration([cand], "DYN")), MAX_EXP_MIN)
        exit_fix = exit_idx if exp_fix == exp else data.minute_index(t_sec + exp_fix * 60)
        exit_dyn = exit_idx if exp_dyn == exp else data.minute_index(t_sec + exp_dyn * 60)
        entry_p = data.price(minute_idx, delay)
        win_main = data.outcome(cand["signal"], entry_p, data.price(exit_idx, delay))
        win_fix = win_main if exit_fix == exit_idx else (data.outcome(cand["signal"], entry_p, data.price(exit_fix, delay)) if exit_fix >= 0 else None)
        win_dyn = win_main if exit_dyn == exit_idx else (data.outcome(cand["signal"], entry_p, data.price(exit_dyn, delay)) if exit_dyn >= 0 else None)
        end = t_sec + exp * 60 + delay
        state.gate.register(cand, exp, now_ts=now)
        state.open_until[(pair, key)] = now + exp * 60
        state.add({
            "t": t_sec, "pair": pair, "strategy": key, "tf": cand["tf"], "signal": cand["signal"], "exp": exp,
            "htf_regime": data.htf60_regime_at(t_sec),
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
            bonus = 0.5 if cfg.get("sr_filter") else 0.0
            cands = resolve_confluence(raw, conflict_mode=mode, threshold=threshold, expiry_mode=exp_mode, sr_bonus=bonus)[0]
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


def simulate_raw(datasets: list[PairData], cfg: dict, progress=None, wf_exp_grid: bool = True) -> tuple[list[dict], list[dict]]:
    """
    Сирий незалежний режим (V25):
    - кожна стратегія × пара окремо, без конфлюенсу/гейтів/S/R/пауз;
    - для кожної угоди додатково рахується сітка фіксованих експірацій (<= 240 хв) для Walk-Forward;
    - окремо проганяються мульти-ТФ графічні фігури CP_* на 5m / 15m / 30m / 60m.
    Повертає (trades, mtf_cp_trades).
    """
    delay = int(cfg.get("delay_sec", 15))
    trades: list[dict] = []
    mtf_trades: list[dict] = []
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
            htf_reg = data.htf60_regime_at(t)
            for cand in raw:
                key = cand["strategy"]
                if t < next_free.get(key, -1):
                    continue
                tf_min = int(cand.get("tf_minutes") or 5)
                base_exp = min(int(get_strategy_expiration({"strategy": key, "tf_minutes": tf_min})), MAX_EXP_MIN)
                exit_idx = data.minute_index(t + base_exp * 60)
                if exit_idx < 0:
                    continue
                win_main = data.outcome(cand["signal"], entry_p, data.price(exit_idx, delay))
                exp_map = {base_exp: win_main}
                if wf_exp_grid:
                    for e in _exp_grid_for_tf(tf_min, base_exp):
                        if e == base_exp:
                            continue
                        ex_i = data.minute_index(t + e * 60)
                        if ex_i >= 0:
                            exp_map[e] = data.outcome(cand["signal"], entry_p, data.price(ex_i, delay))
                dyn_exp = min(int(calculate_dynamic_expiration([cand], "DYN")), MAX_EXP_MIN)
                if dyn_exp == base_exp:
                    win_dyn = win_main
                elif dyn_exp in exp_map:
                    win_dyn = exp_map[dyn_exp]
                else:
                    dyn_idx = data.minute_index(t + dyn_exp * 60)
                    win_dyn = data.outcome(cand["signal"], entry_p, data.price(dyn_idx, delay)) if dyn_idx >= 0 else win_main
                next_free[key] = t + base_exp * 60
                trades.append({
                    "t": t, "pair": data.pair, "strategy": key, "tf": cand["tf"],
                    "signal": cand["signal"], "exp": base_exp, "dyn_exp": dyn_exp,
                    "htf_regime": htf_reg,
                    "exp_map": exp_map,
                    "win": win_main,
                    "win_ideal": _outcome(cand["signal"], data.price(minute_idx, 0), data.price(exit_idx, 0)),
                    "win_dyn": win_dyn,
                    "win_fix": win_main,
                })

        # Мульти-ТФ CP_* фігури (5m / 15m / 30m / 60m)
        for tf_name, d_mtf in data.mtf_cp_tf.items():
            tf_min = int(d_mtf["minutes"])
            ends = d_mtf["ends"]
            base_exp = min(EXP_GRID_BY_TF.get(tf_min, (tf_min * 3,))[min(1, len(EXP_GRID_BY_TF.get(tf_min, (tf_min * 3,))) - 1)], MAX_EXP_MIN)
            grid = _exp_grid_for_tf(tf_min, base_exp) if wf_exp_grid else [base_exp]
            for label, sig_arr in d_mtf["signals"].items():
                idxs = np.nonzero(sig_arr)[0]
                nf = -1
                for idx in idxs.tolist():
                    t = int(ends[idx])
                    if t < nf:
                        continue
                    mi = data.minute_index(t)
                    if mi < 0:
                        continue
                    ex_base = data.minute_index(t + base_exp * 60)
                    if ex_base < 0:
                        continue
                    direction = "CALL" if int(sig_arr[idx]) > 0 else "PUT"
                    ep = data.price(mi, delay)
                    wm = data.outcome(direction, ep, data.price(ex_base, delay))
                    emap = {base_exp: wm}
                    if wf_exp_grid:
                        for e in grid:
                            if e == base_exp:
                                continue
                            ex_e = data.minute_index(t + e * 60)
                            if ex_e >= 0:
                                emap[e] = data.outcome(direction, ep, data.price(ex_e, delay))
                    nf = t + base_exp * 60
                    mtf_trades.append({
                        "t": t, "pair": data.pair, "strategy": label, "tf": tf_name,
                        "signal": direction, "exp": base_exp,
                        "htf_regime": data.htf60_regime_at(t),
                        "exp_map": emap,
                        "win": wm,
                    })
    return trades, mtf_trades


# ---------------------------------------------------------------- статистика та відбір
def _wl(trades, field="win") -> tuple[int, int]:
    decided = [t[field] for t in trades if t.get(field) is not None]
    return sum(1 for x in decided if x), len(decided)


def _wr_text(wins: int, total: int) -> str:
    if not total:
        return "—"
    return f"{wins / total * 100:.1f}% ({wins}/{total})"


def _max_loss_streak_vals(items: list[tuple[int, bool | None]]) -> int:
    mx = 0
    cur = 0
    for _t, w in sorted(items, key=lambda x: x[0]):
        if w is None:
            continue
        if not w:
            cur += 1
            if cur > mx:
                mx = cur
        else:
            cur = 0
    return mx


def _pick_best_exp_on_train(train_items: list[dict], default_exp: int) -> int:
    """Обирає найкращу експірацію (<= MAX_EXP_MIN) строго на TRAIN вибірці."""
    stats: dict[int, list[int]] = {}
    for it in train_items:
        emap = it.get("exp_map") or {int(it.get("exp", default_exp)): it.get("win")}
        for e, w in emap.items():
            if w is None or e > MAX_EXP_MIN:
                continue
            rec = stats.setdefault(int(e), [0, 0])
            rec[1] += 1
            if w:
                rec[0] += 1
    best_e = default_exp
    best_score = -1.0
    for e, (w, n) in stats.items():
        if n < 10:
            continue
        lb, _ = wilson_bounds(w, n, z=1.96)
        wr = w / n
        # Спершу за нижньою межею Вільсона, потім за WR
        score = lb * 100.0 + wr * 0.5
        if score > best_score:
            best_score = score
            best_e = e
    return min(int(best_e), MAX_EXP_MIN)


def _eval_with_exp(items: list[dict], chosen_exp: int) -> tuple[int, int, list[tuple[int, bool | None]]]:
    wins = 0
    total = 0
    seq = []
    for it in items:
        emap = it.get("exp_map")
        w = emap.get(chosen_exp, it.get("win")) if emap is not None else it.get("win")
        seq.append((it["t"], w))
        if w is None:
            continue
        total += 1
        if w:
            wins += 1
    return wins, total, seq


def select_segments(trades: list[dict], payout: float, wf_mode: bool = True, bt_tier: str = "v24") -> dict:
    """
    Walk-Forward (8m train → 4m blind OOS для 365д, ембарго 240 хв) +
    підбір кращої експірації (<=240 хв) на TRAIN + чесна перевірка на сліпому OOS +
    контекст старшого ТФ (TREND vs FLAT) + гнучкий режим відбору (bt_tier).
    """
    tier = "lb50" if bt_tier == "top5" else (bt_tier if bt_tier in BT_TIERS else "v24")
    empty = {
        "rows": [], "pair_rows": [], "strategy_rows": [], "approved": [], "approved_candidates": [],
        "approved_strats": [], "pruned_pairs": [], "dis_wr": 0, "dis_streak": 0, "dis_small": 0,
        "tested": 0, "chosen": 0, "honest": (0, 0), "base_b": (0, 0), "final_b": (0, 0),
        "oos_base": (0, 0), "oos_approved": (0, 0),
        "passed": False, "best_expiry": {}, "best_exp_min": {}, "dyn_total": (0, 0), "fix_total": (0, 0),
        "total_trades": 0, "max_loss_streak": 0, "bt_tier": tier, "wf_mode": bool(wf_mode),
        "split_info": "",
    }
    if not trades:
        return empty

    t0, t1 = min(t["t"] for t in trades), max(t["t"] for t in trades)
    span_days = max(1.0, (t1 - t0) / 86400.0)
    n_buckets = max(1, min(12, int(round(span_days / 30.0)) or 1))
    bucket_len = max(1.0, (t1 - t0 + 1) / n_buckets)

    use_wf = bool(wf_mode and span_days >= 20.0)
    split_t = int(t0 + (t1 - t0) * SPLIT_FRAC) if use_wf else t1 + 1
    embargo_sec = EMBARGO_MIN * 60 if use_wf else 0
    oos_start = split_t + embargo_sec
    split_info = (
        f"train={round((split_t - t0) / 86400.0)}д → OOS={round(max(0.0, t1 - oos_start) / 86400.0)}д (ембарго {EMBARGO_MIN}хв)"
        if use_wf else f"без спліту ({round(span_days)}д)"
    )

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

    MIN_SEG_TRADES = 15
    MAX_LOSS_STREAK = 6
    MIN_WR = 0.50

    pair_rows = []
    best_exp_min = {}
    for (p_name, skey), p_items in sorted(by_pair_strat.items()):
        default_exp = min(int(p_items[0].get("exp", 5)), MAX_EXP_MIN)
        if use_wf:
            tr_items = [x for x in p_items if x["t"] < split_t]
            oo_items = [x for x in p_items if x["t"] >= oos_start]
            chosen_exp = _pick_best_exp_on_train(tr_items, default_exp) if tr_items else default_exp
            tr_w, tr_n, tr_seq = _eval_with_exp(tr_items, chosen_exp)
            oo_w, oo_n, _ = _eval_with_exp(oo_items, chosen_exp)
        else:
            chosen_exp = default_exp
            tr_w, tr_n, tr_seq = _eval_with_exp(p_items, chosen_exp)
            oo_w, oo_n = 0, 0

        pw, pn, all_seq = _eval_with_exp(p_items, chosen_exp)
        if pn == 0:
            continue
        pwr = pw / pn
        plb95, _ = wilson_bounds(pw, pn, z=1.96)
        pmls = _max_loss_streak_vals(all_seq)
        # СЛІПИЙ ВІДБІР: критерії схвалення рахуються лише на TRAIN (у режимі WF), OOS — тільки для перевірки.
        sel_w, sel_n = (tr_w, tr_n) if use_wf else (pw, pn)
        sel_wr = (sel_w / sel_n) if sel_n else 0.0
        sel_lb, _ = wilson_bounds(sel_w, sel_n, z=1.96)
        sel_mls = _max_loss_streak_vals(tr_seq) if use_wf else pmls
        tr_wr = round((tr_w / tr_n) * 100, 2) if tr_n else None
        oo_wr = round((oo_w / oo_n) * 100, 2) if oo_n else None
        oo_lb = round(wilson_bounds(oo_w, oo_n, z=1.96)[0] * 100, 2) if oo_n else None

        # Місячні кошики
        buckets: dict[int, list[tuple[int, bool | None]]] = {}
        for it, (_ts_v, wv) in zip(p_items, all_seq):
            if use_wf and it["t"] >= split_t:
                continue  # місячна стабільність — лише по train (без витоку OOS у відбір)
            bi = min(n_buckets - 1, int((it["t"] - t0) / bucket_len))
            buckets.setdefault(bi, []).append((it["t"], wv))
        month_wrs = []
        for bi in sorted(buckets.keys()):
            dec = [wv for _tv, wv in buckets[bi] if wv is not None]
            if len(dec) >= 5:
                month_wrs.append(sum(1 for x in dec if x) / len(dec))
        m_total = len(month_wrs)
        m_prof = sum(1 for x in month_wrs if x > 0.50)
        worst_m = round(min(month_wrs) * 100, 1) if month_wrs else None
        best_m = round(max(month_wrs) * 100, 1) if month_wrs else None

        # MTF-контекст (60m TREND vs FLAT)
        t_dec = [wv for it, (_tv, wv) in zip(p_items, all_seq) if wv is not None and it.get("htf_regime") == "TREND"]
        f_dec = [wv for it, (_tv, wv) in zip(p_items, all_seq) if wv is not None and it.get("htf_regime") == "FLAT"]
        t_wr = round(sum(1 for x in t_dec if x) / len(t_dec) * 100, 1) if len(t_dec) >= 5 else None
        f_wr = round(sum(1 for x in f_dec if x) / len(f_dec) * 100, 1) if len(f_dec) >= 5 else None
        if t_wr is not None and f_wr is not None:
            htf_hint = "TREND" if t_wr >= f_wr + 2.0 else ("FLAT" if f_wr >= t_wr + 2.0 else "BOTH")
        elif t_wr is not None:
            htf_hint = "TREND"
        elif f_wr is not None:
            htf_hint = "FLAT"
        else:
            htf_hint = "BOTH"

        best_exp_min[f"{p_name}|{skey}"] = int(chosen_exp)

        # Попередній базовий статус (перевіряється далі під tier)
        pair_rows.append({
            "pair": p_name,
            "strategy": skey,
            "best_exp_min": int(chosen_exp),
            "wins": pw,
            "total": pn,
            "wr": round(pwr * 100, 2),
            "wilson_lb95": round(plb95 * 100, 2),
            "train_wins": tr_w,
            "train_total": tr_n,
            "train_wr": tr_wr,
            "oos_wins": oo_w,
            "oos_total": oo_n,
            "oos_wr": oo_wr,
            "oos_lb95": oo_lb,
            "max_loss_streak": pmls,
            "sel_wins": sel_w,
            "sel_total": sel_n,
            "sel_wr": round(sel_wr * 100, 2),
            "sel_lb95": round(sel_lb * 100, 2),
            "sel_max_loss_streak": sel_mls,
            "months_prof": m_prof,
            "months_total": m_total,
            "worst_month_wr": worst_m,
            "best_month_wr": best_m,
            "trend_wr": t_wr,
            "flat_wr": f_wr,
            "htf_hint": htf_hint,
            "approved": False,
            "reason": "",
        })

    # Застосування вибраного режиму відбору (bt_tier). Усі критерії — на sel_* (train у WF-режимі) → відбір сліпий до OOS.
    dis_wr = dis_streak = dis_small = 0
    if True:
        for r in pair_rows:
            if r["sel_total"] < MIN_SEG_TRADES:
                r["reason"] = f"<{MIN_SEG_TRADES} угод"
                dis_small += 1
            elif r["sel_max_loss_streak"] > MAX_LOSS_STREAK:
                r["reason"] = f"стрік>{MAX_LOSS_STREAK}"
                dis_streak += 1
            elif tier == "v24":
                if r["sel_wr"] < 50.0:
                    r["reason"] = "WR<50%"
                    dis_wr += 1
                else:
                    r["approved"] = True
                    r["reason"] = "OK"
            elif tier == "med":
                req_m = max(1, int(math.ceil(r["months_total"] * 2 / 3))) if r["months_total"] else 0
                if r["sel_wr"] < 55.0:
                    r["reason"] = "WR<55%"
                    dis_wr += 1
                elif r["months_total"] >= 3 and r["months_prof"] < req_m:
                    r["reason"] = "нестаб. місяці"
                    dis_wr += 1
                else:
                    r["approved"] = True
                    r["reason"] = "OK"
            elif tier == "lb50":
                if r["sel_lb95"] < 50.0:
                    r["reason"] = "LB<50%"
                    dis_wr += 1
                else:
                    r["approved"] = True
                    r["reason"] = "OK"
            elif tier == "oos57":
                if use_wf and r["oos_total"] < 10:
                    r["reason"] = "OOS<10 угод"
                    dis_small += 1
                elif use_wf and (r["oos_wr"] or 0.0) < 57.0:
                    r["reason"] = "OOS WR<57%"
                    dis_wr += 1
                elif not use_wf and r["sel_wr"] < 57.0:
                    r["reason"] = "WR<57%"
                    dis_wr += 1
                else:
                    r["approved"] = True
                    r["reason"] = "OK"

    pair_rows.sort(key=lambda r: (not r["approved"], -(r["oos_wr"] if r["oos_wr"] is not None else -1), -r["wilson_lb95"], -r["wr"], -r["total"]))

    approved_pairs = [[r["pair"], r["strategy"]] for r in pair_rows if r["approved"]]
    pruned_pairs = [[r["pair"], r["strategy"]] for r in pair_rows if not r["approved"]]
    approved_strats = sorted({s for _p, s in approved_pairs})

    strategy_rows = []
    for skey in sorted(by_strat.keys()):
        items = by_strat[skey]
        wins, total = _wl(items)
        if total == 0:
            continue
        wr = wins / total
        lb95, _ = wilson_bounds(wins, total, z=1.96)
        mls = _max_loss_streak_vals([(x["t"], x.get("win")) for x in items])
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

    overall_w = sum(r["wins"] for r in pair_rows)
    overall_n = sum(r["total"] for r in pair_rows)
    app_w = sum(r["wins"] for r in pair_rows if r["approved"])
    app_n = sum(r["total"] for r in pair_rows if r["approved"])
    oos_all_w = sum(r["oos_wins"] for r in pair_rows)
    oos_all_n = sum(r["oos_total"] for r in pair_rows)
    oos_app_w = sum(r["oos_wins"] for r in pair_rows if r["approved"])
    oos_app_n = sum(r["oos_total"] for r in pair_rows if r["approved"])

    return {
        "rows": pair_rows,
        "pair_rows": pair_rows,
        "strategy_rows": strategy_rows,
        "approved": approved_pairs,
        "approved_candidates": approved_pairs,
        "approved_strats": approved_strats,
        "pruned_pairs": pruned_pairs,
        "dis_wr": dis_wr,
        "dis_streak": dis_streak,
        "dis_small": dis_small,
        "tested": len(pair_rows),
        "chosen": len(approved_pairs),
        "honest": (oos_app_w, oos_app_n) if (use_wf and oos_app_n > 0) else (app_w, app_n),
        "base_b": (overall_w, overall_n),
        "final_b": (app_w, app_n),
        "oos_base": (oos_all_w, oos_all_n),
        "oos_approved": (oos_app_w, oos_app_n),
        "blind_oos": bool(use_wf and tier != "oos57"),
        "passed": len(approved_pairs) > 0,
        "best_expiry": best_expiry,
        "best_exp_min": best_exp_min,
        "dyn_total": _wl(trades, "win_dyn"),
        "fix_total": _wl(trades, "win_fix"),
        "max_loss_streak": _max_loss_streak_vals([(x["t"], x.get("win")) for x in trades]),
        "bt_tier": tier,
        "wf_mode": use_wf,
        "split_info": split_info,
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


def format_report(manual: list[dict], auto: list[dict], sel: dict, info: dict, mtf_sel: dict | None = None, manual_stats: dict | None = None) -> str:
    delay = info["delay_sec"]
    be = 0.50
    market_days = (manual_stats["market_days"] if manual_stats else len({t["t"] // 86400 for t in manual})) or 1
    tier_lbl = BT_TIER_LABELS.get(sel.get("bt_tier", "v24"), sel.get("bt_tier", "v24"))
    lines = [
        "🧪 <b>Повний бектест V25 (Walk-Forward + Експ ≤4 год + MTF)</b>",
        f"Пар: {info['pairs']} · {info['days']}д · {html.escape(info['source'])}",
        f"Режим: {info['mode']} ≥{info['threshold']:.1f} · експірація {info['expiry']} (макс. {MAX_EXP_MIN} хв) · S/R {'увімк' if info['sr'] else 'вимк'}",
        f"Затримка від закриття свічки до відкриття: <b>{delay} с</b>",
        f"Штраф входу (спред/котирування брокера): <b>{info.get('spread_pips', 0):g} пп</b>",
    ]
    if sel.get("split_info"):
        lines.append(f"📐 Walk-Forward: <b>{html.escape(sel['split_info'])}</b>")
    if manual_stats is not None:
        mw, mn = manual_stats["wins"], manual_stats["total"]
        miw, min_ = manual_stats["ideal_wins"], manual_stats["ideal_total"]
        if mn:
            lo, hi = wilson_bounds(mw, mn)
            ico = "🟢" if mw / mn >= be else "🔴"
            lines += [
                f"<b>Ручний запуск (усі сигнали)</b>: {mn} угод · ≈{mn / max(market_days, 1.0):.1f} на торговий день",
                f"{ico} Із затримкою: <b>{_wr_text(mw, mn)}</b> · інтервал {lo * 100:.1f}–{hi * 100:.1f}%",
                f"▫️ Без затримки (недосяжний ідеал): {_wr_text(miw, min_)}",
            ]
        else:
            lines.append("<b>Ручний запуск (усі сигнали):</b> угод немає")
        lines.append("")
        lines += _mode_lines("Автоскан (з фільтром впевненості та паузами)", auto, market_days, be)
        by_exp = manual_stats.get("by_exp") or {}
        if by_exp:
            lines.append("\n⏱ <b>За експірацією (ручний, із затримкою):</b>")
            for exp in sorted(by_exp.keys()):
                wins, total = by_exp[exp]
                if total:
                    lines.append(f"{'🟢' if wins / total >= be else '🔴'} {exp} хв: {_wr_text(wins, total)}")
    else:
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

    lines.append(f"\n🔬 <b>Відбір пара × стратегія · Режим: {html.escape(tier_lbl)}</b>")
    lines.append(
        f"Перевірено: <b>{sel['tested']}</b> · Увімкнено: <b>{sel['chosen']}</b> "
        f"(стратегій: <b>{len(sel.get('approved_strats', []))}</b>)"
    )
    lines.append(
        f"Вимкнено: WR/стаб. — <b>{sel.get('dis_wr', 0)}</b> · "
        f"стрік&gt;6 — <b>{sel.get('dis_streak', 0)}</b> · мала вибірка — <b>{sel.get('dis_small', 0)}</b>"
    )
    lines.append(f"• Усі сигнали (весь період): <b>{_wr_text(*sel['base_b'])}</b>")
    if sel.get("wf_mode") and sel.get("oos_base", (0, 0))[1] > 0:
        lines.append(f"• Усі сигнали (сліпий OOS): <b>{_wr_text(*sel['oos_base'])}</b>")
    if sel["passed"]:
        lines.append(f"✅ <b>Відібрані (весь період):</b> {_wr_text(*sel['final_b'])}")
        if sel.get("wf_mode") and sel.get("oos_approved", (0, 0))[1] > 0:
            _lbl = "сліпий OOS" if sel.get("blind_oos", True) else "OOS, але відбір робився по ньому — оптимістично"
            lines.append(f"🛡 <b>Відібрані ({_lbl}):</b> {_wr_text(*sel['oos_approved'])}")
        lines.append("ТОП-12 зв'язок пара × стратегія:")
        for r in [x for x in sel.get("pair_rows", []) if x["approved"]][:12]:
            oos_s = f" · OOS {r['oos_wr']:.1f}% ({r['oos_wins']}/{r['oos_total']})" if r.get("oos_total") else ""
            lines.append(
                f"• <code>{html.escape(r['pair'])}</code> · <code>{html.escape(r['strategy'])}</code> ({r['best_exp_min']}хв): "
                f"<b>{r['wr']:.1f}%</b> ({r['wins']}/{r['total']}){oos_s} · {r['htf_hint']}"
            )
    else:
        lines.append(f"⛔ Жодна зв'язка не пройшла обраний режим ({html.escape(tier_lbl)}).")

    if mtf_sel and mtf_sel.get("pair_rows"):
        top_mtf = [x for x in mtf_sel["pair_rows"] if x["total"] >= 15 and x["wr"] >= 53.0 and x["max_loss_streak"] <= 6][:10]
        lines.append("\n📐 <b>Мульти-ТФ CP_* (1m/3m канали+прямокутник + 5m/15m/30m/60m усі, експ ≤4г):</b>")
        lines.append(f"Перевірено: <b>{mtf_sel['tested']}</b> зв'язок (детальний звіт — у другому CSV).")
        for r in top_mtf:
            oos_s = f" · OOS {r['oos_wr']:.1f}%" if r.get("oos_total") else ""
            lines.append(
                f"• <code>{html.escape(r['pair'])}</code> · <code>{html.escape(r['strategy'])}</code> ({r['best_exp_min']}хв): "
                f"<b>{r['wr']:.1f}%</b> ({r['wins']}/{r['total']}){oos_s}"
            )

    lines.append("\n<i>Не враховано: новини, Meta-ML, статистичний фільтр за живими угодами, ранній S/R-вхід. "
                 "Ціна всередині хвилини наближена; котирування брокера можуть відрізнятись. Минуле не гарантує майбутнього.</i>")
    return "\n".join(lines)


def build_csv(sel: dict) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "Pair", "Strategy", "BestExpMin", "Wins", "Total", "WinRate%", "Wilson95LB%",
        "TrainWins", "TrainTotal", "TrainWR%",
        "OOS_Wins", "OOS_Total", "OOS_WR%", "OOS_LB95%",
        "MaxLossStreak", "MonthsProfitable", "MonthsTotal",
        "WorstMonthWR%", "BestMonthWR%", "Trend60mWR%", "Flat60mWR%", "HTFHint",
        "Approved", "Reason",
    ])
    for r in sel.get("pair_rows", []):
        writer.writerow([
            r["pair"], r["strategy"], r.get("best_exp_min", ""),
            r["wins"], r["total"], r["wr"], r["wilson_lb95"],
            r.get("train_wins", 0), r.get("train_total", 0),
            r["train_wr"] if r.get("train_wr") is not None else "",
            r.get("oos_wins", 0), r.get("oos_total", 0),
            r["oos_wr"] if r.get("oos_wr") is not None else "",
            r["oos_lb95"] if r.get("oos_lb95") is not None else "",
            r["max_loss_streak"], r["months_prof"], r["months_total"],
            r["worst_month_wr"] if r["worst_month_wr"] is not None else "",
            r["best_month_wr"] if r["best_month_wr"] is not None else "",
            r["trend_wr"] if r.get("trend_wr") is not None else "",
            r["flat_wr"] if r.get("flat_wr") is not None else "",
            r.get("htf_hint", ""),
            "YES" if r["approved"] else "NO",
            r.get("reason", ""),
        ])
    return buf.getvalue()



def _merge_pair_sels(sels: list[dict], bt_tier: str, wf_mode: bool) -> dict:
    """Зливає результати select_segments() по окремих парах у єдину зведену структуру (мінімум RAM)."""
    if not sels:
        return select_segments([], 0.85, wf_mode=wf_mode, bt_tier=bt_tier)
    pair_rows: list[dict] = []
    best_expiry: dict = {}
    best_exp_min: dict = {}
    strat_agg: dict[str, list] = {}
    dis_wr = dis_streak = dis_small = 0
    dyn_w = dyn_n = fix_w = fix_n = 0
    max_ls = 0
    split_info = ""
    for s in sels:
        if not split_info and s.get("split_info"):
            split_info = s["split_info"]
        pair_rows.extend(s.get("pair_rows", []))
        best_expiry.update(s.get("best_expiry", {}))
        best_exp_min.update(s.get("best_exp_min", {}))
        dis_wr += int(s.get("dis_wr", 0))
        dis_streak += int(s.get("dis_streak", 0))
        dis_small += int(s.get("dis_small", 0))
        dw, dn = s.get("dyn_total", (0, 0))
        fw, fn = s.get("fix_total", (0, 0))
        dyn_w += dw; dyn_n += dn
        fix_w += fw; fix_n += fn
        max_ls = max(max_ls, int(s.get("max_loss_streak", 0)))
        for sr in s.get("strategy_rows", []):
            rec = strat_agg.setdefault(sr["strategy"], [0, 0, 0, 0])
            rec[0] += int(sr["wins"])
            rec[1] += int(sr["total"])
            rec[2] = max(rec[2], int(sr["max_loss_streak"]))
            rec[3] += int(sr["approved_pairs"])

    pair_rows.sort(key=lambda r: (not r["approved"], -(r["oos_wr"] if r["oos_wr"] is not None else -1), -r["wilson_lb95"], -r["wr"], -r["total"]))
    approved_pairs = [[r["pair"], r["strategy"]] for r in pair_rows if r["approved"]]
    pruned_pairs = [[r["pair"], r["strategy"]] for r in pair_rows if not r["approved"]]
    approved_strats = sorted({st for _p, st in approved_pairs})

    strategy_rows = []
    for skey, (sw, sn, smls, ok_cnt) in sorted(strat_agg.items()):
        if sn == 0:
            continue
        lb95, _ = wilson_bounds(sw, sn, z=1.96)
        strategy_rows.append({
            "strategy": skey,
            "wins": sw,
            "total": sn,
            "wr": round(sw / sn * 100, 2),
            "wilson_lb95": round(lb95 * 100, 2),
            "max_loss_streak": smls,
            "approved_pairs": ok_cnt,
            "approved": ok_cnt > 0,
        })
    strategy_rows.sort(key=lambda r: (not r["approved"], -r["approved_pairs"], -r["wr"], -r["total"]))

    overall_w = sum(r["wins"] for r in pair_rows)
    overall_n = sum(r["total"] for r in pair_rows)
    app_w = sum(r["wins"] for r in pair_rows if r["approved"])
    app_n = sum(r["total"] for r in pair_rows if r["approved"])
    oos_all_w = sum(r["oos_wins"] for r in pair_rows)
    oos_all_n = sum(r["oos_total"] for r in pair_rows)
    oos_app_w = sum(r["oos_wins"] for r in pair_rows if r["approved"])
    oos_app_n = sum(r["oos_total"] for r in pair_rows if r["approved"])
    use_wf = bool(wf_mode and any(s.get("wf_mode") for s in sels))
    return {
        "rows": pair_rows,
        "pair_rows": pair_rows,
        "strategy_rows": strategy_rows,
        "approved": approved_pairs,
        "approved_candidates": approved_pairs,
        "approved_strats": approved_strats,
        "pruned_pairs": pruned_pairs,
        "dis_wr": dis_wr,
        "dis_streak": dis_streak,
        "dis_small": dis_small,
        "tested": len(pair_rows),
        "chosen": len(approved_pairs),
        "honest": (oos_app_w, oos_app_n) if (use_wf and oos_app_n > 0) else (app_w, app_n),
        "base_b": (overall_w, overall_n),
        "final_b": (app_w, app_n),
        "oos_base": (oos_all_w, oos_all_n),
        "oos_approved": (oos_app_w, oos_app_n),
        "blind_oos": bool(use_wf and bt_tier != "oos57"),
        "passed": len(approved_pairs) > 0,
        "best_expiry": best_expiry,
        "best_exp_min": best_exp_min,
        "dyn_total": (dyn_w, dyn_n),
        "fix_total": (fix_w, fix_n),
        "max_loss_streak": max_ls,
        "bt_tier": bt_tier,
        "wf_mode": use_wf,
        "split_info": split_info,
    }



def _simulate_xpr_from_c5(
    c5_map: dict[str, pd.Series],
    status: dict,
    disabled: dict[str, set[str]],
    cfg: dict,
    wf_exp_grid: bool = True,
) -> list[dict]:
    """Легкий крос-парний прогін XPR_* для потокового режиму (лише close 5m, ~6 МБ RAM)."""
    active_xpr = [k for k in XPR_META if status.get(k, False)]
    if not active_xpr or len(c5_map) < 6:
        return []
    x_all = compute_cross_signals(c5_map)
    trades: list[dict] = []
    for pair, x_sigs in x_all.items():
        s = c5_map.get(pair)
        if s is None or len(s) < 250 or not x_sigs:
            continue
        p_dis = disabled.get(pair, set())
        closes = s.to_numpy(dtype=float)
        ends = _sec(s.index) + 300
        idx_map = {int(ts): i for i, ts in enumerate(ends)}
        for key in active_xpr:
            if key in p_dis:
                continue
            arr = x_sigs.get(key)
            if arr is None or len(arr) != len(closes):
                continue
            sig_arr = np.asarray(arr, dtype=np.int8)
            next_free = -1
            tf_min = 5
            base_exp = min(int(get_strategy_expiration({"strategy": key, "tf_minutes": tf_min})), MAX_EXP_MIN)
            grid = _exp_grid_for_tf(tf_min, base_exp) if wf_exp_grid else (base_exp,)
            nz = np.flatnonzero(sig_arr[200:]) + 200
            for i in nz.tolist():
                t = int(ends[i])
                if t < next_free:
                    continue
                sig_val = int(sig_arr[i])
                if sig_val == 0:
                    continue
                sig_str = "CALL" if sig_val > 0 else "PUT"
                entry_p = float(closes[i])
                ex_main = idx_map.get(t + base_exp * 60)
                if ex_main is None:
                    continue
                win_main = _outcome(sig_str, entry_p, float(closes[ex_main]))
                exp_map = {base_exp: win_main}
                for e in grid:
                    if e == base_exp:
                        continue
                    ex_i = idx_map.get(t + e * 60)
                    if ex_i is not None:
                        exp_map[e] = _outcome(sig_str, entry_p, float(closes[ex_i]))
                next_free = t + base_exp * 60
                trades.append({
                    "t": t, "pair": pair, "strategy": key, "tf": "5m",
                    "signal": sig_str, "exp": base_exp, "dyn_exp": base_exp,
                    "htf_regime": "UNKNOWN",
                    "exp_map": exp_map,
                    "win": win_main,
                    "win_ideal": win_main,
                    "win_dyn": win_main,
                    "win_fix": win_main,
                })
    return trades


def _accum_manual_stats(stats: dict, trades: list[dict], agg_db: dict[tuple[str, str], list[int]]):
    days_set = stats["days_set"]
    by_exp = stats["by_exp"]
    for tr in trades:
        days_set.add(tr["t"] // 86400)
        wi = tr.get("win_ideal")
        if wi is not None:
            stats["ideal_total"] += 1
            if wi:
                stats["ideal_wins"] += 1
        w = tr.get("win")
        if w is None:
            continue
        stats["total"] += 1
        if w:
            stats["wins"] += 1
        exp = int(tr.get("exp", 0))
        er = by_exp.setdefault(exp, [0, 0])
        er[1] += 1
        if w:
            er[0] += 1
        k = (str(tr["pair"]), str(tr["strategy"]))
        rec = agg_db.setdefault(k, [0, 0])
        rec[1] += 1
        if w:
            rec[0] += 1


# ---------------------------------------------------------------- запуск
def run(job: dict, loader=load_1m, progress=lambda _msg: None) -> dict:
    cfg = dict(job["cfg"])
    status = cfg["status"]
    disabled = {}
    for pair, key in job.get("disabled", []):
        disabled.setdefault(pair, set()).add(key)
    pairs = job.get("pairs") or list(PAIRS_MAP)
    days = int(job.get("days", 90))
    raw_mode = bool(job.get("raw_mode", False))
    wf_mode = bool(job.get("wf_mode", True))
    mtf_cp = bool(job.get("mtf_cp", raw_mode))
    bt_tier = str(job.get("bt_tier", "v24"))
    if bt_tier not in BT_TIERS:
        bt_tier = "v24"

    sources = set()
    agg_db: dict[tuple[str, str], list[int]] = {}
    total_raw = 0
    total_flat = 0
    manual_stats = None
    manual: list[dict] = []
    auto: list[dict] = []

    if raw_mode:
        # Потокова обробка по 1 парі: пікова пам'ять ~250–350 МБ замість ~6 ГБ (під 1 ГБ VPS).
        pair_sels: list[dict] = []
        mtf_sels: list[dict] = []
        manual_stats = {
            "wins": 0, "total": 0, "ideal_wins": 0, "ideal_total": 0,
            "by_exp": {}, "days_set": set(),
        }
        c5_map: dict[str, pd.Series] = {}
        want_xpr = any(status.get(k, False) for k in XPR_META)
        n_loaded = 0
        for n, pair in enumerate(pairs, 1):
            progress(f"потоково {n}/{len(pairs)}: {pair}")
            df, source = loader(pair, days)
            if df is None or len(df) < 2000:
                continue
            sources.add(source)
            n_loaded += 1
            ds = PairData(pair, df, status, disabled.get(pair, ()), raw_mode=True, mtf_cp=mtf_cp)
            if want_xpr and ds.close5_series is not None:
                c5_map[pair] = ds.close5_series.astype("float32").copy()
            del df
            total_raw += int(getattr(ds, "raw_bars", 0))
            total_flat += int(getattr(ds, "flat_bars", 0))
            p_trades, p_mtf = simulate_raw([ds], cfg, progress=None, wf_exp_grid=wf_mode)
            _accum_manual_stats(manual_stats, p_trades, agg_db)
            if p_trades:
                pair_sels.append(select_segments(p_trades, cfg["payout"], wf_mode=wf_mode, bt_tier=bt_tier))
            if p_mtf:
                mtf_sels.append(select_segments(p_mtf, cfg["payout"], wf_mode=wf_mode, bt_tier="lb50"))
            del p_trades, p_mtf, ds
            gc.collect()
        if n_loaded == 0:
            return {"ok": False, "error": "Не вдалося отримати 1-хвилинну історію. Перевірте, що встановлено dukascopy-python і є доступ до мережі."}
        if want_xpr and len(c5_map) >= 6:
            progress("крос-парний бектест XPR_* (5m close, ~6 МБ RAM)...")
            x_trades = _simulate_xpr_from_c5(c5_map, status, disabled, cfg, wf_exp_grid=wf_mode)
            c5_map.clear()
            if x_trades:
                _accum_manual_stats(manual_stats, x_trades, agg_db)
                pair_sels.append(select_segments(x_trades, cfg["payout"], wf_mode=wf_mode, bt_tier=bt_tier))
            del x_trades
            gc.collect()
        else:
            c5_map.clear()
        progress("згортання статистики та формування звіту...")
        manual_stats["market_days"] = len(manual_stats.pop("days_set")) or 1
        manual_stats["by_exp"] = {k: tuple(v) for k, v in manual_stats["by_exp"].items()}
        sel = _merge_pair_sels(pair_sels, bt_tier=bt_tier, wf_mode=wf_mode)
        mtf_sel = _merge_pair_sels(mtf_sels, bt_tier="lb50", wf_mode=wf_mode) if mtf_sels else None
        n_pairs_ok = n_loaded
    else:
        datasets = []
        for n, pair in enumerate(pairs, 1):
            progress(f"завантаження та сигнали {n}/{len(pairs)}: {pair}")
            df, source = loader(pair, days)
            if df is None or len(df) < 2000:
                continue
            sources.add(source)
            datasets.append(PairData(pair, df, status, disabled.get(pair, ()), raw_mode=False, mtf_cp=mtf_cp))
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
        manual, auto = simulate(datasets, cfg, progress)
        progress("згортання статистики та формування звіту...")
        sel = select_segments(manual, cfg["payout"], wf_mode=wf_mode, bt_tier=bt_tier)
        mtf_sel = None
        for tr in manual:
            if tr.get("win") is None:
                continue
            k = (str(tr["pair"]), str(tr["strategy"]))
            rec = agg_db.setdefault(k, [0, 0])
            rec[1] += 1
            if tr["win"]:
                rec[0] += 1
        total_raw = sum(getattr(ds, "raw_bars", 0) for ds in datasets)
        total_flat = sum(getattr(ds, "flat_bars", 0) for ds in datasets)
        n_pairs_ok = len(datasets)

    _pair_meta = {
        (str(r.get("pair") or ""), str(r.get("strategy") or "")): r
        for r in (sel.get("pair_rows") or [])
    }
    bt_db_rows = [
        {
            "pair": p,
            "strategy": s,
            "wins": w,
            "total": t,
            "max_loss_streak": int((_pair_meta.get((p, s)) or {}).get("max_loss_streak") or 0),
            "oos_wins": int((_pair_meta.get((p, s)) or {}).get("oos_wins") or 0),
            "oos_total": int((_pair_meta.get((p, s)) or {}).get("oos_total") or 0),
        }
        for (p, s), (w, t) in agg_db.items()
    ]
    info = {
        "payout": cfg["payout"], "delay_sec": int(cfg.get("delay_sec", 15)), "spread_pips": float(BT_SPREAD_PIPS), "pairs": n_pairs_ok, "days": days,
        "source": ", ".join(sorted(sources)), "mode": ("RAW" if raw_mode else cfg["conflict_mode"]),
        "threshold": cfg["confluence_threshold"], "expiry": ("FIX≤4г" if raw_mode else cfg["expiry_mode"]),
        "sr": (False if raw_mode else bool(cfg.get("sr_filter"))),
        "raw_bars": total_raw, "flat_bars": total_flat, "raw_mode": raw_mode,
        "wf_mode": wf_mode, "mtf_cp": mtf_cp, "bt_tier": bt_tier, "max_exp_min": MAX_EXP_MIN,
    }
    report_txt = format_report(manual, auto, sel, info, mtf_sel=mtf_sel, manual_stats=manual_stats)
    if total_raw > 0:
        pct_flat = (total_flat / total_raw) * 100.0
        report_txt += f"\n🕯 <b>Якість свічок:</b> всього 1m={total_raw:,}, пласких/порожніх={total_flat:,} ({pct_flat:.1f}%)"
    return {
        "ok": True,
        "report": report_txt,
        "csv": build_csv(sel),
        "mtf_csv": build_csv(mtf_sel) if mtf_sel and mtf_sel.get("pair_rows") else "",
        "bt_db_rows": bt_db_rows,
        "approved": sel["approved"],
        "pruned_pairs": sel.get("pruned_pairs", []),
        "best_expiry": sel.get("best_expiry", {}),
        "best_exp_min": sel.get("best_exp_min", {}),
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
