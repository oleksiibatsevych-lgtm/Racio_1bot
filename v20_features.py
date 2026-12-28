"""V20 runtime helpers for Racio_1bot:
- AI Day Map auto-mute state & manual override toggles
- Proactive high-impact news alert checker (15-30 min before event)
- 21-pair regime classifier (FLAT / TREND / STORM)
- 30-day quick single-pair backtest helper
- 'Why no signal?' diagnostic funnel formatter
- Live rolling WR monitor (auto-pause check on 20-30 live trades)
- Clean HTML formatters for V20 cards
"""
from __future__ import annotations

import html
import json
import logging
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

import channels_patterns as cp

logger = logging.getLogger(__name__)

import threading
_SENT_NEWS_LOCK = threading.Lock()
_SENT_NEWS_KEYS: set[tuple[str, str]] = set()
_AI_DAY_MAP_CACHE: tuple[str, dict[str, Any]] | None = None


# ---------------------------------------------------------------------------
# AI Day Map state (persisted via database.get_bot_setting / set_bot_setting)
# ---------------------------------------------------------------------------
def load_ai_day_map(database_mod) -> dict[str, Any]:
    global _AI_DAY_MAP_CACHE
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    if _AI_DAY_MAP_CACHE is not None and _AI_DAY_MAP_CACHE[0] == today:
        return dict(_AI_DAY_MAP_CACHE[1])
    try:
        raw = database_mod.get_bot_setting("ai_day_map_json", "")
        if raw:
            data = json.loads(raw)
            if isinstance(data, dict):
                data.setdefault("muted_pairs", [])
                data.setdefault("pair_states", {})
                data.setdefault("summary", "")
                data.setdefault("date", "")
                data.setdefault("macro_label", "")
                _AI_DAY_MAP_CACHE = (today, data)
                return dict(data)
    except Exception as e:
        logger.debug(f"load_ai_day_map error: {e}")
    return {"date": "", "summary": "", "muted_pairs": [], "pair_states": {}, "macro_label": ""}


def save_ai_day_map(database_mod, data: dict[str, Any]) -> None:
    global _AI_DAY_MAP_CACHE
    try:
        database_mod.set_bot_setting("ai_day_map_json", json.dumps(data, ensure_ascii=False))
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        _AI_DAY_MAP_CACHE = (today, dict(data))
    except Exception as e:
        logger.warning(f"save_ai_day_map error: {e}")


def is_pair_ai_muted(database_mod, pair_name: str) -> bool:
    st = load_ai_day_map(database_mod)
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    if st.get("date") != today:
        return False
    return pair_name in set(st.get("muted_pairs") or [])


def toggle_pair_ai_mute(database_mod, pair_name: str) -> tuple[bool, list[str]]:
    """Toggle a pair's AI day-map mute flag manually. Returns (is_now_muted, muted_list)."""
    st = load_ai_day_map(database_mod)
    muted = list(st.get("muted_pairs") or [])
    if pair_name in muted:
        muted.remove(pair_name)
        now_muted = False
    else:
        muted.append(pair_name)
        now_muted = True
    st["muted_pairs"] = sorted(set(muted))
    st["date"] = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    save_ai_day_map(database_mod, st)
    return now_muted, st["muted_pairs"]


def reset_ai_mutes(database_mod) -> None:
    st = load_ai_day_map(database_mod)
    st["muted_pairs"] = []
    save_ai_day_map(database_mod, st)


# ---------------------------------------------------------------------------
# Regime classifier for 21 pairs: FLAT / TREND / STORM
# ---------------------------------------------------------------------------
def classify_pair_regime(df5: pd.DataFrame | None, df15: pd.DataFrame | None = None) -> str:
    df = df15 if (df15 is not None and len(df15) >= 60) else df5
    if df is None or len(df) < 60:
        return "UNKNOWN"
    h = df["high"].to_numpy(dtype=float)
    l = df["low"].to_numpy(dtype=float)
    c = df["close"].to_numpy(dtype=float)
    atr = cp.calc_atr_wilder(h, l, c, 14)
    adx = cp.calc_adx(h, l, c, 14)
    a_last = float(atr[-1]) if np.isfinite(atr[-1]) else 0.0
    a_med = float(np.nanmedian(atr[-30:])) if len(atr) >= 30 else a_last
    adx_last = float(adx[-1]) if np.isfinite(adx[-1]) else 18.0
    if a_med > 0 and a_last >= a_med * 1.9:
        return "STORM"
    if adx_last >= 25.0:
        return "TREND"
    return "FLAT"


# ---------------------------------------------------------------------------
# Proactive High-Impact News Alerts (15-30 min before event)
# ---------------------------------------------------------------------------
def _load_sent_news_keys(database_mod, now_dt: datetime) -> set[tuple[str, str]]:
    cutoff = now_dt.timestamp() - 48 * 3600
    keys: set[tuple[str, str]] = set()
    for k in list(_SENT_NEWS_KEYS):
        if isinstance(k, tuple) and len(k) == 2:
            keys.add(k)
    if database_mod is not None:
        try:
            raw = database_mod.get_bot_setting("sent_news_keys_json", "")
            if raw:
                for item in json.loads(raw):
                    if isinstance(item, list) and len(item) == 3 and float(item[2]) >= cutoff:
                        keys.add((str(item[0]), str(item[1])))
        except Exception:
            pass
    return keys


def _save_sent_news_keys(database_mod, keys: set[tuple[str, str]], now_dt: datetime) -> None:
    if database_mod is None:
        return
    try:
        ts = now_dt.timestamp()
        payload = [[k[0], k[1], ts] for k in sorted(keys)[-200:]]
        database_mod.set_bot_setting("sent_news_keys_json", json.dumps(payload, ensure_ascii=False))
    except Exception:
        pass


def fetch_public_fx_rss(currency: str = "", max_items: int = 6, timeout: int = 6) -> list[str]:
    """Fetch recent public FX headlines from free RSS feeds (best-effort, zero API keys)."""
    import urllib.request
    import xml.etree.ElementTree as ET
    feeds = [
        "https://www.fxstreet.com/rss/news",
        "https://www.investing.com/rss/news_1.rss",
        "https://feeds.finance.yahoo.com/rss/2.0/headline?s=EURUSD=X,GBPUSD=X,USDJPY=X&region=US&lang=en-US",
    ]
    ccy = (currency or "").upper().strip()
    out: list[str] = []
    seen: set[str] = set()
    for url in feeds:
        if len(out) >= max_items:
            break
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 Racio1bot"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read(200_000)
            root = ET.fromstring(raw)
            for item in root.findall(".//item"):
                t_el = item.find("title")
                title = (t_el.text or "").strip() if t_el is not None else ""
                if not title or title in seen:
                    continue
                if ccy and ccy not in title.upper() and len(out) >= 2:
                    continue
                seen.add(title)
                out.append(title[:160])
                if len(out) >= max_items:
                    break
        except Exception:
            continue
    return out


def check_upcoming_news_alerts(
    get_upcoming_news_fn,
    pairs: list[str],
    now: datetime | None = None,
    min_ahead_min: int = 5,
    max_ahead_min: int = 30,
    database_mod=None,
    ai_analyzer_fn=None,
    macro_label: str = "",
    pair_context_fn=None,
) -> list[str]:
    """Return list of new alert HTML messages for high-impact news arriving ~10 min ahead (7..14 min)."""
    now_dt = now or datetime.now(timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=timezone.utc)
    alerts: list[str] = []
    with _SENT_NEWS_LOCK:
        persisted = _load_sent_news_keys(database_mod, now_dt)
        if persisted:
            _SENT_NEWS_KEYS.update(persisted)
    seen_events: set[tuple[str, str]] = set()
    for pair in pairs:
        try:
            events = get_upcoming_news_fn(pair, now=now_dt, hours=2) or []
        except Exception:
            continue
        for ev in events:
            if not isinstance(ev, dict):
                continue
            impact = str(ev.get("impact") or "").lower()
            if impact not in ("high", "red", "3", "високий", ""):
                # Allow if impact missing but from high-impact list
                if impact:
                    continue
            title = str(ev.get("title") or ev.get("event") or "Важлива новина").strip()
            ccy = str(ev.get("currency") or ev.get("country") or "").upper().strip()
            ev_dt = ev.get("time") or ev.get("datetime") or ev.get("dt")
            if isinstance(ev_dt, str):
                try:
                    ev_dt = datetime.fromisoformat(ev_dt.replace("Z", "+00:00"))
                except Exception:
                    continue
            if not isinstance(ev_dt, datetime):
                continue
            if ev_dt.tzinfo is None:
                ev_dt = ev_dt.replace(tzinfo=timezone.utc)
            mins_left = (ev_dt - now_dt).total_seconds() / 60.0
            if not (min_ahead_min <= mins_left <= max_ahead_min):
                continue
            ev_key = (f"{ev_dt.strftime('%Y-%m-%d %H:%M')}_{ccy}", title)
            with _SENT_NEWS_LOCK:
                if ev_key in _SENT_NEWS_KEYS or ev_key in seen_events:
                    continue
                seen_events.add(ev_key)
                _SENT_NEWS_KEYS.add(ev_key)
            forecast = str(ev.get("forecast") or "").strip()
            previous = str(ev.get("previous") or "").strip()
            affected = [p for p in pairs if ccy and ccy in p.upper()]
            ai_block = ""
            if callable(ai_analyzer_fn):
                try:
                    headlines = fetch_public_fx_rss(ccy, max_items=6)
                    p_ctxs = []
                    if callable(pair_context_fn):
                        for ap in affected[:6]:
                            try:
                                ctx_s = pair_context_fn(ap)
                                if ctx_s:
                                    p_ctxs.append(ctx_s)
                            except Exception:
                                pass
                    ai_txt = ai_analyzer_fn(
                        event_title=title,
                        currency=ccy or pair,
                        forecast=forecast,
                        previous=previous,
                        mins_left=int(round(mins_left)),
                        headlines=headlines,
                        macro_label=macro_label,
                        pair_contexts=p_ctxs,
                    )
                    if ai_txt:
                        ai_block = f"\n\n🤖 <b>ШІ-аналіз і прогноз:</b>\n{html.escape(ai_txt)}"
                except Exception:
                    ai_block = ""
            meta_line = ""
            if forecast or previous:
                meta_line = f"\nПрогноз: <b>{html.escape(forecast or '—')}</b> · Попереднє: <b>{html.escape(previous or '—')}</b>"
            aff_line = f"\nЗачеплені пари: <code>{html.escape(', '.join(affected[:8]))}</code>" if affected else ""
            alerts.append(
                f"📰 <b>ВАЖЛИВА НОВИНА через ~{int(round(mins_left))} хв</b>\n"
                f"Валюта: <b>{html.escape(ccy or pair)}</b> · {html.escape(title)}"
                f"{meta_line}{aff_line}{ai_block}\n\n"
                f"<i>Порада: уникайте входів за 10–15 хв до та після виходу.</i>"
            )
    if alerts:
        with _SENT_NEWS_LOCK:
            _save_sent_news_keys(database_mod, set(_SENT_NEWS_KEYS), now_dt)
    return alerts


# ---------------------------------------------------------------------------
# Quick 30-day honest single-pair check (for button under Signal / Radar)
# ---------------------------------------------------------------------------
def run_pair_quick_bt(pair_name: str, df_1m: pd.DataFrame, strategy_key: str) -> dict[str, Any]:
    import strategy_engine as se
    import pipeline_backtest as pb

    meta = se.STRATEGIES_META.get(strategy_key)
    if not meta or df_1m is None or len(df_1m) < 400:
        return {"ok": False, "error": "Недостатньо історичних даних"}
    tf_name = meta.get("tf", "5m")
    tf_min = int(meta.get("tf_min", 5))
    exp_min = max(1, int(meta.get("exp", tf_min)))
    df_tf = df_1m if tf_name == "1m" else pb._resample(df_1m, tf_min)
    if len(df_tf) < 120:
        return {"ok": False, "error": f"Замало барів для {tf_name}"}
    ind = se.compute_base_indicators(df_tf)
    sig = np.asarray(se.evaluate_strategy_series(df_tf, strategy_key, ind=ind, htf_ctx=None, regime_filter=True, pair_name=pair_name), dtype=np.int8)
    closes = df_tf["close"].to_numpy(dtype=float)
    step_bars = max(1, int(round(exp_min / tf_min)))
    wins = losses = cur_l = max_l = 0
    by_hour: dict[int, list[int]] = {}
    for i in range(60, len(sig) - step_bars):
        d = int(sig[i])
        if d == 0:
            continue
        mv = closes[i + step_bars] - closes[i]
        if mv == 0:
            continue
        win = (mv > 0) if d == 1 else (mv < 0)
        hr = int(df_tf.index[i].hour)
        by_hour.setdefault(hr, [0, 0])
        by_hour[hr][1] += 1
        if win:
            wins += 1
            cur_l = 0
            by_hour[hr][0] += 1
        else:
            losses += 1
            cur_l += 1
            if cur_l > max_l:
                max_l = cur_l
    total = wins + losses
    wr = (wins / total * 100.0) if total > 0 else 0.0
    best_hours = sorted(
        [(h, w, t, w / t * 100.0) for h, (w, t) in by_hour.items() if t >= 3],
        key=lambda x: x[3],
        reverse=True,
    )[:3]
    return {
        "ok": True,
        "pair": pair_name,
        "strategy": strategy_key,
        "wins": wins,
        "losses": losses,
        "total": total,
        "wr": round(wr, 1),
        "max_loss_streak": max_l,
        "best_hours": best_hours,
    }


def format_quick_bt(res: dict[str, Any]) -> str:
    if not res.get("ok"):
        return f"⚠️ {html.escape(str(res.get('error') or 'Помилка перевірки'))}"
    lines = [
        f"📊 <b>30д зріз: {html.escape(res['pair'])} · {html.escape(res['strategy'])}</b>",
        f"Результат: <b>{res['wr']:.1f}%</b> ({res['wins']}W / {res['losses']}L, {res['total']} угод)",
        f"Макс. серія мінусів: <b>{res['max_loss_streak']}</b>",
    ]
    if res.get("best_hours"):
        bh = ", ".join(f"{h:02d}:00 ({p:.0f}%, {t})" for h, _, t, p in res["best_hours"])
        lines.append(f"Кращі години UTC: {bh}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Live Rolling WR Monitor (auto-pause weak strategy after 20-30 live trades)
# ---------------------------------------------------------------------------
def check_live_rolling_wr(
    closed_signals: list[dict],
    active_keys: list[str],
    window: int = 25,
    min_trades: int = 20,
    min_wr_pct: float = 50.0,
) -> list[dict[str, Any]]:
    """Return list of strategies whose recent live WR fell below min_wr_pct."""
    by_s: dict[str, list[int]] = {}
    for s in closed_signals or []:
        k = str(s.get("strategy") or "")
        if k not in active_keys:
            continue
        res = str(s.get("result") or "").upper()
        if res == "WIN":
            by_s.setdefault(k, []).append(1)
        elif res == "LOSS":
            by_s.setdefault(k, []).append(0)
    flagged = []
    for k, outcomes in by_s.items():
        recent = outcomes[-window:]
        if len(recent) < min_trades:
            continue
        wr = sum(recent) / len(recent) * 100.0
        if wr < min_wr_pct:
            flagged.append({"strategy": k, "wins": sum(recent), "total": len(recent), "wr": round(wr, 1)})
    return flagged


# ---------------------------------------------------------------------------
# 'Why no signal?' Diagnostic Funnel Formatter
# ---------------------------------------------------------------------------
def format_why_no_signal(
    pair_name: str,
    regime: str,
    ai_muted: bool,
    news_reason: str | None,
    ch_info: dict | None,
    pat_info: dict | None,
    rl_info: dict | None,
    active_votes: list[str],
    min_conf: int = 0,
    conflict_mode: str = "IND",
) -> str:
    lines = [f"🔍 <b>Чому не було сигналу: {html.escape(pair_name)}</b>"]
    lines.append(f"• Режим ринку: <b>{regime}</b>" + (" · ⛔ <b>Авто-вимкнено ШІ-картою дня</b>" if ai_muted else ""))
    if news_reason:
        lines.append(f"• Блок новин: ⛔ {html.escape(news_reason)}")
    if ch_info:
        us = " (⚠️ недохід — відбиття скасовано)" if ch_info.get("undershoot") else ""
        lines.append(f"• Канал 15m: <b>{ch_info.get('type', '—')}</b> · торкань {ch_info.get('top_touches', 0)}+{ch_info.get('bot_touches', 0)} · ширина {float(ch_info.get('width_atr') or 0):.1f} ATR{us}")
    if pat_info:
        lines.append(f"• Фігура 15m: 🔥 <b>{html.escape(pat_info['name'])} ({pat_info['direction']})</b> — {html.escape(pat_info['reason'])}")
    if rl_info and rl_info.get("label"):
        lines.append(f"• Круглий рівень: {html.escape(rl_info['label'])}")
    lines.append(f"• Активні фільтри: <code>{conflict_mode}</code> · мін. впевненість <b>{min_conf}%</b>")
    if active_votes:
        lines.append(f"• Голоси з 11 стратегій: {', '.join(html.escape(v) for v in active_votes)}")
    else:
        lines.append("• Зараз жодна з 11 стратегій не дала закритий тригер входу.")
    return "\n".join(lines)


def format_bvm_report(bvm: dict, currency: str = "") -> str:
    cur = f" {html.escape(currency)}" if currency else ""
    b = bvm.get("bot") or {}
    m = bvm.get("manual") or {}
    return (
        "⚔️ <b>СИГНАЛИ БОТА vs МОЇ РУЧНІ УГОДИ</b>\n"
        f"🤖 За ботом: <b>{b.get('total', 0)}</b> уг. · WR <b>{b.get('wr', 0):.1f}%</b> · PnL <b>{(b.get('pnl') or 0):+,.2f}{cur}</b>\n"
        f"✋ Вручну: <b>{m.get('total', 0)}</b> уг. · WR <b>{m.get('wr', 0):.1f}%</b> · PnL <b>{m.get('pnl', 0):+,.2f}{cur}</b>"
    )
