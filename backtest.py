# -*- coding: utf-8 -*-
"""Бектест усіх активних стратегій із єдиного реєстру STRATEGIES_META + авто-відсів за порогом."""
import csv
import html
import io
import json
import logging
import os
from datetime import timedelta
from pathlib import Path

import pandas as pd
import yfinance as yf

import database
from config import AUTO_DISABLE_WR_THRESHOLD, BIQUOTE_ENABLED, PAIRS_MAP, PAYOUT, PRUNE_MIN_TRADES, PRUNE_WR_THRESHOLD, WF_EMBARGO_MIN, YAHOO_PAIRS_MAP
from market_data import download_dukascopy_chunked, fetch_biquote_ohlc
from quality_gate import SignalGate, wilson_bounds
from reversion_engine import PRESETS, calculate_indicators as reversion_indicators, candidates_from_indicators, load_strategy_config
from strategy_engine import (
    STRATEGIES_META,
    calculate_dynamic_expiration,
    compute_base_indicators,
    evaluate_strategy_series,
    htf_alignment,
    load_all_strategy_config,
)
from trading_sessions import session_allowed

logger = logging.getLogger(__name__)
BREAK_EVEN = 1.0 / (1.0 + PAYOUT)
CONFIG_META_FLAGS = {"session_filter", "regime_filter", "news_filter", "auto_disable_49"}


def load_strategy_settings():
    return load_strategy_config(Path(__file__).with_name("strategies_config.json"))


def load_full_strategy_settings():
    return load_all_strategy_config(Path(__file__).with_name("strategies_config.json"))


def _record_trade(pair_name, cand, now, prices, trades, gate, open_reversions):
    strategy = cand.get("strategy", "?")
    if open_reversions.get(strategy, now) > now:
        return
    exp = cand["suggested_exp"]
    exit_time = now + timedelta(minutes=exp)
    if now not in prices.index or exit_time not in prices.index:
        return
    if not gate.check(cand, now_ts=now.timestamp())[0]:
        return
    gate.register(cand, exp, now_ts=now.timestamp())
    open_reversions[strategy] = exit_time
    entry, exit_p = float(prices.loc[now, "open"]), float(prices.loc[exit_time, "open"])
    if exit_p == entry:
        return
    win = (exit_p > entry) if cand["signal"] == "CALL" else (exit_p < entry)
    trades.append({
        "pair": pair_name, "tf": cand["tf"], "strategy": strategy,
        "signal": cand["signal"], "exp": exp, "win": bool(win),
        "confirmations": cand["confirmations"], "regime": cand.get("regime", ""),
        "entry_time": now, "exit_time": exit_time,
    })


def simulate_reversion_pair(pair_name, df_5m, strategies_status=None, start=None, end=None, pair_enabled=None):
    settings = load_strategy_settings() if strategies_status is None else strategies_status
    indicators = reversion_indicators(df_5m)
    trades, open_reversions = [], {}
    gate = SignalGate()
    for i in range(200, len(indicators)):
        now = indicators.index[i] + timedelta(minutes=5)
        if start is not None and now < start:
            continue
        if end is not None and now >= end:
            break
        candidates = candidates_from_indicators(pair_name, indicators.iloc[:i + 1], now, settings, pair_enabled)
        for cand in candidates:
            if end is not None and now + timedelta(minutes=cand["suggested_exp"]) >= end:
                continue
            _record_trade(pair_name, cand, now, df_5m, trades, gate, open_reversions)
    return trades


def compute_walk_forward_summary(trades: list[dict], payout: float = PAYOUT, embargo_min: int = WF_EMBARGO_MIN, fracs=(0.6, 0.75)) -> list[dict]:
    """
    Purged walk-forward: угоди сортуються за часом входу; OOS-частина починається
    через embargo_min хвилин ПІСЛЯ точки розрізу (щоб угоди, що перетинаються з точкою розрізу
    за часом експірації, не «підглядали»). Повертає OOS@frac для кожного розрізу.
    """
    if len(trades) < 30:
        return []
    ordered = sorted(trades, key=lambda t: pd.Timestamp(t["entry_time"]))
    be = 1.0 / (1.0 + float(payout))
    embargo = pd.Timedelta(minutes=max(0, int(embargo_min)))
    out = []
    for frac in fracs:
        q_idx = min(len(ordered) - 1, max(0, int((len(ordered) - 1) * frac)))
        cut_ts = pd.Timestamp(ordered[q_idx]["entry_time"]) + embargo
        oos = [t for t in ordered if pd.Timestamp(t["entry_time"]) >= cut_ts]
        if len(oos) < 12:
            continue
        wins = sum(1 for t in oos if t["win"])
        total = len(oos)
        wr = wins / total
        ev = wr * float(payout) - (1.0 - wr)
        out.append({"frac_pct": int(round(frac * 100)), "wins": wins, "total": total, "win_rate": round(wr * 100, 1), "ev_pct": round(ev * 100, 1), "beats_be": wr >= be})
    return out


def summarize(trades, title, payout: float = PAYOUT, wr_threshold: float = AUTO_DISABLE_WR_THRESHOLD):
    if not trades:
        return f"{title}\nСигналів не знайдено."
    be = 1.0 / (1.0 + float(payout))
    df = pd.DataFrame(trades)
    n, w = len(df), int(df["win"].sum())
    lo, hi = wilson_bounds(w, n)
    ev = (w / n) * float(payout) - (1.0 - w / n)
    lines = [
        title,
        f"🎯 Угод: <b>{n}</b> | ✅ {w} | 🏆 Вінрейт: <b>{w / n * 100:.1f}%</b>",
        f"📐 95% інтервал: {lo * 100:.1f}–{hi * 100:.1f}% | Беззбиток ({int(float(payout) * 100)}% випл.): {be * 100:.1f}%",
        f"📈 Очікування на угоду: <b>{ev * 100:+.1f}%</b>\n",
        "📋 <b>По таймфреймах:</b>",
    ]
    for tf, g in df.groupby("tf"):
        gw, gn = int(g["win"].sum()), len(g)
        ico = "🟢" if gw / gn >= be else ("🟡" if gw / gn >= float(wr_threshold) else "🔴")
        lines.append(f"{ico} {tf}: {gw}/{gn} ({gw / gn * 100:.1f}%)")
    wf_rows = compute_walk_forward_summary(trades, payout)
    if wf_rows:
        lines.append(f"\n🔬 <b>Purged Walk-Forward</b> (ембарго {WF_EMBARGO_MIN} хв):")
        for r in wf_rows:
            ico = "🟢" if r["beats_be"] else "🔴"
            lines.append(f"{ico} OOS@{r['frac_pct']}%: {r['wins']}/{r['total']} ({r['win_rate']:.1f}%) · EV {r['ev_pct']:+.1f}%")
    lines.append("\n📋 <b>Топ і слабкі стратегії:</b>")
    stats = sorted(((int(g["win"].sum()) / len(g), len(g), int(g["win"].sum()), st) for st, g in df.groupby("strategy")), reverse=True)
    shown = stats if len(stats) <= 30 else (stats[:15] + stats[-10:])
    for wr, gn, gw, st in shown:
        ico = "🟢" if wr >= be else ("🟡" if wr >= PRUNE_WR_THRESHOLD else "⛔")
        lines.append(f"{ico} {html.escape(st)}: {gw}/{gn} ({wr * 100:.1f}%)")
    return "\n".join(lines)


def _clean_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)
    out = out.rename(columns=str.lower)
    if len([c for c in ("open", "high", "low", "close") if c in out.columns]) < 4:
        return pd.DataFrame()
    if "volume" not in out.columns:
        out["volume"] = 0.0
    if out.index.tz is not None:
        out.index = out.index.tz_convert("UTC").tz_localize(None)
    out = out.sort_index().dropna(subset=["open", "high", "low", "close"])
    return out.iloc[:-1] if len(out) > 1 else pd.DataFrame()


def _download_yf(pair_name, interval, period):
    if pair_name not in PAIRS_MAP:
        raise ValueError("Невідома пара")
    cleaned = pd.DataFrame()
    try:
        cleaned = _clean_ohlcv(yf.download(YAHOO_PAIRS_MAP[pair_name], interval=interval, period=period, progress=False, auto_adjust=True))
    except Exception:
        cleaned = pd.DataFrame()
    if cleaned.empty and BIQUOTE_ENABLED:
        bq = fetch_biquote_ohlc(pair_name, interval=interval, limit=1000)
        if not bq.empty:
            return bq
    return cleaned


def _download_yf_batch(interval, period) -> dict[str, pd.DataFrame]:
    result = {}
    try:
        raw = yf.download(" ".join(YAHOO_PAIRS_MAP.values()), interval=interval, period=period, group_by="ticker", threads=True, progress=False, auto_adjust=True)
        if raw is not None and not raw.empty and isinstance(raw.columns, pd.MultiIndex):
            top = set(raw.columns.get_level_values(0))
            for pair, y_ticker in YAHOO_PAIRS_MAP.items():
                if y_ticker in top:
                    cleaned = _clean_ohlcv(raw[y_ticker])
                    if not cleaned.empty:
                        result[pair] = cleaned
    except Exception:
        pass
    if BIQUOTE_ENABLED:
        for pair in PAIRS_MAP:
            if pair not in result or result[pair].empty:
                bq = fetch_biquote_ohlc(pair, interval=interval, limit=1000)
                if not bq.empty:
                    result[pair] = bq
    return result


def load_5m(pair_name):
    return _download_yf(pair_name, "5m", "60d")


def _build_frames_dict(df_1m, df_5m, df_15m, df_60m):
    df_3m = pd.DataFrame()
    if df_1m is not None and not df_1m.empty:
        df_3m = df_1m.resample("3min", label="left", closed="left").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna(subset=["open", "high", "low", "close"])
        if df_5m is None or df_5m.empty:
            df_5m = df_1m.resample("5min", label="left", closed="left").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna(subset=["open", "high", "low", "close"])
        if df_15m is None or df_15m.empty:
            df_15m = df_1m.resample("15min", label="left", closed="left").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna(subset=["open", "high", "low", "close"])
        if df_60m is None or df_60m.empty:
            df_60m = df_1m.resample("60min", label="left", closed="left").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna(subset=["open", "high", "low", "close"])
    return {
        "1m": df_1m if df_1m is not None else pd.DataFrame(),
        "3m": df_3m,
        "5m": df_5m if df_5m is not None else pd.DataFrame(),
        "15m": df_15m if df_15m is not None else pd.DataFrame(),
        "60m": df_60m if df_60m is not None else pd.DataFrame(),
    }


def load_frames_for_backtest(pair_name, source: str = "yahoo", days: int = 90):
    if source == "dukascopy":
        df_1m = download_dukascopy_chunked(pair_name, days=days)
        if not df_1m.empty:
            return _build_frames_dict(df_1m, pd.DataFrame(), pd.DataFrame(), pd.DataFrame())
    return _build_frames_dict(
        _download_yf(pair_name, "1m", "7d"),
        _download_yf(pair_name, "5m", "60d"),
        _download_yf(pair_name, "15m", "60d"),
        _download_yf(pair_name, "60m", "180d"),
    )


def simulate_strategy_suite(pair_name, frames, strategies_status=None, pair_enabled=None, include_all_strategies=False, expiry_mode="FIX"):
    settings = dict(load_full_strategy_settings() if strategies_status is None else strategies_status)
    use_session = bool(settings.get("session_filter", False))
    use_regime = bool(settings.get("regime_filter", True))

    trades = []
    df_5m = frames.get("5m")
    if df_5m is not None and len(df_5m) >= 201:
        rev_settings = dict(settings)
        if include_all_strategies:
            for k in PRESETS:
                if k in STRATEGIES_META:
                    rev_settings[k] = True
            trades.extend(simulate_reversion_pair(pair_name, df_5m, rev_settings, pair_enabled=None))
        elif any(settings.get(k, True) for k in PRESETS if k in STRATEGIES_META):
            trades.extend(simulate_reversion_pair(pair_name, df_5m, rev_settings, pair_enabled=pair_enabled))

    ind_cache, htf_cache = {}, {}
    df_1m = frames.get("1m")

    for strategy_key, meta in list(STRATEGIES_META.items()):
        if strategy_key in PRESETS:
            continue
        if not include_all_strategies:
            if not settings.get(strategy_key, False):
                continue
            if pair_enabled is not None and not pair_enabled(pair_name, strategy_key):
                continue

        tf_name, tf_min = meta["tf"], meta["tf_min"]
        df_tf = frames.get(tf_name)
        min_bars = 201 if (tf_min == 5 or strategy_key.startswith("PSAR_EMA")) else 120
        if df_tf is None or len(df_tf) < min_bars:
            continue

        if tf_name not in ind_cache:
            ind_cache[tf_name] = compute_base_indicators(df_tf)
        ind = ind_cache[tf_name]

        htf_min = meta.get("htf")
        htf_ctx = None
        if htf_min:
            htf_key = (tf_name, htf_min)
            if htf_key not in htf_cache:
                htf_cache[htf_key] = htf_alignment(df_tf, frames.get(f"{htf_min}m"), tf_min, htf_min)
            htf_ctx = htf_cache[htf_key]

        sig_series = evaluate_strategy_series(df_tf, strategy_key, ind=ind, htf_ctx=htf_ctx, regime_filter=use_regime)
        base_exp = int(meta["exp"])
        next_allowed = df_tf.index[0]

        for i in range(min_bars - 1, len(df_tf)):
            sv = int(sig_series[i])
            if sv == 0:
                continue
            entry_time = df_tf.index[i] + timedelta(minutes=tf_min)
            if entry_time < next_allowed:
                continue
            if use_session and not session_allowed(strategy_key, entry_time):
                continue

            if str(expiry_mode).upper() == "DYN":
                vr = float(ind["vol_ratio"][i]) if not pd.isna(ind["vol_ratio"][i]) else 1.0
                exp = calculate_dynamic_expiration([{"strategy": strategy_key, "suggested_exp": base_exp, "tf_minutes": tf_min, "vol_ratio": vr}], "DYN")
            else:
                exp = base_exp

            price_ref = df_1m if (df_1m is not None and not df_1m.empty and exp % tf_min != 0) else df_tf
            exit_time = entry_time + timedelta(minutes=exp)
            if entry_time not in price_ref.index or exit_time not in price_ref.index:
                continue
            entry_p, exit_p = float(price_ref.loc[entry_time, "open"]), float(price_ref.loc[exit_time, "open"])
            if exit_p == entry_p:
                continue
            win = (exit_p > entry_p) if sv > 0 else (exit_p < entry_p)
            trades.append({
                "pair": pair_name, "tf": tf_name, "strategy": strategy_key,
                "signal": "CALL" if sv > 0 else "PUT", "exp": exp, "win": bool(win),
                "confirmations": 1 if htf_min else 0, "regime": meta["regime"],
                "entry_time": entry_time, "exit_time": exit_time,
            })
            next_allowed = exit_time

    return trades


def compute_pair_strategy_stats(trades: list[dict]) -> list[dict]:
    if not trades:
        return []
    df = pd.DataFrame(trades)
    rows = []
    for (pair, st), grp in df.groupby(["pair", "strategy"]):
        total, wins = int(len(grp)), int(grp["win"].sum())
        rows.append({"pair": pair, "strategy": st, "wins": wins, "losses": total - wins, "total": total, "win_rate": wins / total if total else 0.0})
    rows.sort(key=lambda r: (r["pair"], -r["win_rate"], -r["total"]))
    return rows


def prune_strategies_below_threshold(
    stats_rows: list[dict] | None = None,
    config_path: str | Path | None = None,
    min_wr: float = PRUNE_WR_THRESHOLD,
    min_trades: int = PRUNE_MIN_TRADES,
    dry_run: bool = False,
) -> dict:
    agg = {}
    if stats_rows is not None:
        for r in stats_rows:
            st = r["strategy"]
            d = agg.setdefault(st, {"wins": 0, "total": 0})
            d["wins"] += int(r["wins"])
            d["total"] += int(r["total"])
    else:
        for sk, d in database.get_strategy_winrate_summary().items():
            if d.get("total", 0) > 0 and d.get("wr") is not None:
                tot = int(d["total"])
                agg[sk] = {"wins": round(float(d["wr"]) * tot / 100.0), "total": tot}

    to_disable, sub_breakeven, kept = [], [], []
    for st, counts in sorted(agg.items()):
        if st not in STRATEGIES_META:
            continue
        tot, wins = counts["total"], counts["wins"]
        if tot < min_trades:
            continue
        wr = wins / tot
        entry = {"strategy": st, "wins": wins, "total": tot, "win_rate": round(wr, 4)}
        if wr < float(min_wr):
            to_disable.append(entry)
        elif wr < BREAK_EVEN:
            sub_breakeven.append(entry)
        else:
            kept.append(entry)

    cfg_path = Path(config_path) if config_path else Path(__file__).with_name("strategies_config.json")
    if not dry_run and to_disable and cfg_path.exists():
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        for item in to_disable:
            st = item["strategy"]
            if st in data and st not in CONFIG_META_FLAGS:
                data[st] = False
        tmp_path = cfg_path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_path, cfg_path)

    return {"disabled": to_disable, "sub_breakeven": sub_breakeven, "profitable": kept, "threshold": float(min_wr), "break_even": round(BREAK_EVEN, 4)}


def format_pair_strategy_report(trades: list[dict], title: str, payout: float = PAYOUT, wr_threshold: float = AUTO_DISABLE_WR_THRESHOLD) -> str:
    base = summarize(trades, title, payout=payout, wr_threshold=wr_threshold)
    if not trades:
        return base
    be = 1.0 / (1.0 + float(payout))
    df = pd.DataFrame(trades)
    lines = [base, "\n🔎 <b>Детально: Пара × Стратегія (Топ і гірші)</b>"]
    for pair in sorted(df["pair"].unique()):
        pdf = df[df["pair"] == pair]
        pw, pn = int(pdf["win"].sum()), len(pdf)
        p_ico = "🟢" if pw / pn >= be else ("🟡" if pw / pn >= float(wr_threshold) else "🔴")
        lines.append(f"\n{p_ico} <b>{html.escape(pair)}</b> ({pw / pn * 100:.1f}% · {pw}/{pn})")
        st_rows = sorted(((int(g["win"].sum()) / len(g), len(g), int(g["win"].sum()), st) for st, g in pdf.groupby("strategy")), reverse=True)
        for wr, sn, sw, st in (st_rows if len(st_rows) <= 12 else (st_rows[:6] + st_rows[-4:])):
            ico = "🟢" if wr >= be else ("🟡" if wr >= PRUNE_WR_THRESHOLD else "⛔")
            lines.append(f"  {ico} <code>{html.escape(st)}</code>: {wr * 100:.1f}% ({sw}/{sn})")
    return "\n".join(lines)


def build_backtest_csv(stats_rows: list[dict], wr_threshold: float = AUTO_DISABLE_WR_THRESHOLD, prune_th: float = PRUNE_WR_THRESHOLD) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["Pair", "Strategy", "Category", "TF", "ExpiryMin", "Wins", "Losses", "Total", "WinRatePct", "BelowPrune", "BelowThreshold", "BelowBreakEven"])
    for r in stats_rows:
        meta = STRATEGIES_META.get(r["strategy"], {})
        writer.writerow([
            r["pair"], r["strategy"], meta.get("category", ""), meta.get("tf", ""), meta.get("exp", ""),
            r["wins"], r["losses"], r["total"], round(r["win_rate"] * 100.0, 2),
            "YES" if r["win_rate"] < float(prune_th) else "NO",
            "YES" if r["win_rate"] < float(wr_threshold) else "NO",
            "YES" if r["win_rate"] < BREAK_EVEN else "NO",
        ])
    return buf.getvalue().encode("utf-8-sig")


def comparison(pair_name, df, strategies_status=None):
    settings = dict(load_strategy_settings() if strategies_status is None else strategies_status)
    results = {}
    for enabled in (False, True):
        settings["session_filter"] = enabled
        results[enabled] = simulate_reversion_pair(pair_name, df, settings, pair_enabled=database.get_pair_strategy_status)
    return results


def run_backtest(pair_name, period="60d", strategies_status=None):
    df = load_5m(pair_name)
    results = comparison(pair_name, df, strategies_status)
    return "\n\n".join(summarize(trades, f"📊 <b>{pair_name}: REV 5m · сесії {'ON' if enabled else 'OFF'}</b>") for enabled, trades in results.items()) + "\nResearch only: без новин, SegmentFilter та затримки."


def run_backtest_all_detailed(period="60d", strategies_status=None):
    combined = {False: [], True: []}
    batch_5m = _download_yf_batch("5m", "60d")
    for pair in PAIRS_MAP:
        df_5m = batch_5m.get(pair)
        if df_5m is None or df_5m.empty:
            df_5m = load_5m(pair)
        if df_5m.empty:
            continue
        for enabled, trades in comparison(pair, df_5m, strategies_status).items():
            combined[enabled].extend(trades)
    return [summarize(trades, f"🌐 <b>21 пара · REV 5m · сесії {'ON' if enabled else 'OFF'}</b>") for enabled, trades in combined.items()]


def run_full_backtest_with_stats(pair_name: str, strategies_status=None, include_all_strategies: bool = True, payout: float = PAYOUT, wr_threshold: float = AUTO_DISABLE_WR_THRESHOLD, expiry_mode: str = "FIX", source: str = "yahoo", days: int = 90) -> tuple[str, list[dict]]:
    frames = load_frames_for_backtest(pair_name, source=source, days=days)
    trades = simulate_strategy_suite(pair_name, frames, strategies_status, pair_enabled=database.get_pair_strategy_status, include_all_strategies=include_all_strategies, expiry_mode=expiry_mode)
    stats_rows = compute_pair_strategy_stats(trades)
    mode_lbl = f"усі {len(STRATEGIES_META)}" if include_all_strategies else "активні"
    src_lbl = f"Dukascopy {days}д" if source == "dukascopy" else "Yahoo (7д/60д)"
    report = format_pair_strategy_report(trades, f"📊 <b>{html.escape(pair_name)} · Бектест ({mode_lbl} · {expiry_mode} · {src_lbl})</b>", payout=payout, wr_threshold=wr_threshold)
    return report, stats_rows


def run_full_backtest_all_with_stats(strategies_status=None, include_all_strategies: bool = True, payout: float = PAYOUT, wr_threshold: float = AUTO_DISABLE_WR_THRESHOLD, expiry_mode: str = "FIX", source: str = "yahoo", days: int = 90) -> tuple[str, list[dict]]:
    all_trades = []
    if source == "dukascopy":
        for pair in PAIRS_MAP:
            frames = load_frames_for_backtest(pair, source="dukascopy", days=days)
            all_trades.extend(simulate_strategy_suite(pair, frames, strategies_status, pair_enabled=database.get_pair_strategy_status, include_all_strategies=include_all_strategies, expiry_mode=expiry_mode))
    else:
        b1, b5, b15, b60 = _download_yf_batch("1m", "7d"), _download_yf_batch("5m", "60d"), _download_yf_batch("15m", "60d"), _download_yf_batch("60m", "180d")
        for pair in PAIRS_MAP:
            frames = _build_frames_dict(b1.get(pair), b5.get(pair), b15.get(pair), b60.get(pair))
            all_trades.extend(simulate_strategy_suite(pair, frames, strategies_status, pair_enabled=database.get_pair_strategy_status, include_all_strategies=include_all_strategies, expiry_mode=expiry_mode))
    stats_rows = compute_pair_strategy_stats(all_trades)
    mode_lbl = f"усі {len(STRATEGIES_META)}" if include_all_strategies else "активні"
    src_lbl = f"Dukascopy {days}д" if source == "dukascopy" else "Yahoo (7д/60д)"
    report = format_pair_strategy_report(all_trades, f"🌐 <b>21 пара · Бектест ({mode_lbl} · {expiry_mode} · {src_lbl})</b>", payout=payout, wr_threshold=wr_threshold)
    return report, stats_rows


def run_full_backtest(pair_name, strategies_status=None, include_all_strategies=True):
    return run_full_backtest_with_stats(pair_name, strategies_status, include_all_strategies)[0]


def run_full_backtest_all(strategies_status=None, include_all_strategies=True):
    return run_full_backtest_all_with_stats(strategies_status, include_all_strategies)[0]
