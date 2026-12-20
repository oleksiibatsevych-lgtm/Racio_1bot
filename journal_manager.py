# -*- coding: utf-8 -*-
"""
Trading Journal (Щоденник трейдера) for Racio_1bot:
- Parses broker .xlsx exports (deduplicated by UUID `Сделка`)
- Computes session / day / week / cycle PnL & % return vs deposit
- Supports deposit updates (withdrawals/top-ups), cycle resets, and goal/days forecast
- Detects leaks: OTC vs Real, Turbo (<60s) vs Normal (>=60s), tilt & double-clicks
- Exports CSV and builds plain-language AI commentary
"""
import csv
import html
import io
import logging
import math
import re
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

logger = logging.getLogger(__name__)

_EXP_RE = re.compile(r"^([SMHD])(\d+)$", re.IGNORECASE)


def _parse_expiry_sec(val) -> int:
    s = str(val or "").strip().upper()
    m = _EXP_RE.match(s)
    if not m:
        return 0
    unit, num = m.group(1), int(m.group(2))
    mult = {"S": 1, "M": 60, "H": 3600, "D": 86400}.get(unit, 1)
    return num * mult


def _parse_dt(val):
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return None
    if isinstance(val, datetime):
        return val
    s = str(val).strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%d.%m.%Y %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(s[:19], fmt)
        except Exception:
            continue
    try:
        return pd.to_datetime(s).to_pydatetime()
    except Exception:
        return None


def parse_broker_xlsx(file_bytes: bytes) -> list[dict]:
    """Parse broker .xlsx export into normalized trade dicts."""
    df = pd.read_excel(io.BytesIO(file_bytes), engine="openpyxl")
    if df is None or df.empty:
        return []
    df.columns = [str(c).strip() for c in df.columns]
    if "Сделка" not in df.columns or "Прибыль" not in df.columns:
        raise ValueError("Файл не схожий на виписку брокера (немає колонок 'Сделка' та 'Прибыль').")

    trades = []
    for _, row in df.iterrows():
        uuid_val = str(row.get("Сделка") or "").strip()
        if not uuid_val or uuid_val.lower() == "nan":
            continue
        asset = str(row.get("Актив") or "").strip()
        expiry = str(row.get("Экспирация") or "").strip()
        open_dt = _parse_dt(row.get("Время открытия"))
        close_dt = _parse_dt(row.get("Время закрытия"))
        if open_dt is None:
            continue
        try:
            stake = float(row.get("Размер сделки") or 0.0)
        except Exception:
            stake = 0.0
        try:
            profit = float(row.get("Прибыль") or 0.0)
        except Exception:
            profit = 0.0
        try:
            open_p = float(row.get("Цена открытия")) if pd.notna(row.get("Цена открытия")) else None
        except Exception:
            open_p = None
        try:
            close_p = float(row.get("Цена закрытия")) if pd.notna(row.get("Цена закрытия")) else None
        except Exception:
            close_p = None

        trades.append({
            "trade_uuid": uuid_val,
            "direction": str(row.get("Направление") or "").strip().upper(),
            "expiry": expiry,
            "expiry_sec": _parse_expiry_sec(expiry),
            "asset": asset,
            "is_otc": "otc" in asset.lower(),
            "open_time": open_dt,
            "close_time": close_dt or open_dt,
            "open_price": open_p,
            "close_price": close_p,
            "stake": stake,
            "profit": profit,
            "currency": str(row.get("Валюта") or "$").strip() or "$",
        })
    trades.sort(key=lambda t: t["open_time"])
    return trades


def compute_metrics(trades: list[dict], deposit_base: float = 0.0) -> dict:
    total = len(trades)
    wins = sum(1 for t in trades if float(t.get("profit") or 0) > 0)
    losses = sum(1 for t in trades if float(t.get("profit") or 0) < 0)
    draws = total - wins - losses
    decided = wins + losses
    wr = (wins / decided * 100.0) if decided else 0.0
    net = sum(float(t.get("profit") or 0) for t in trades)
    pct = (net / deposit_base * 100.0) if deposit_base and deposit_base > 0 else None
    return {
        "total": total,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "wr": wr,
        "net": net,
        "pct": pct,
    }


def _to_naive_dt(dt):
    if dt is None:
        return None
    if isinstance(dt, str):
        dt = _parse_dt(dt)
    if dt is not None and getattr(dt, "tzinfo", None) is not None:
        return dt.replace(tzinfo=None)
    return dt


def compute_deposit_and_goal(
    all_trades: list[dict],
    settings: dict,
    adjustments: list[dict],
    session_trades: list[dict] | None = None,
    tz_name: str = "Europe/Kyiv",
) -> dict:
    try:
        tz = ZoneInfo(tz_name)
    except Exception:
        tz = ZoneInfo("Europe/Kyiv")
    now_local = datetime.now(tz).replace(tzinfo=None)
    today_start = now_local.replace(hour=0, minute=0, second=0, microsecond=0)
    week_start = today_start - timedelta(days=today_start.weekday())

    cycle_dt = _to_naive_dt(settings.get("cycle_started_at"))
    deposit_start = float(settings.get("deposit_start") or 0.0)
    currency = str(settings.get("deposit_currency") or (all_trades[-1]["currency"] if all_trades else "$"))

    cycle_trades = [
        t for t in all_trades
        if cycle_dt is None or _to_naive_dt(t["open_time"]) >= cycle_dt
    ]
    cycle_adjs = [
        a for a in adjustments
        if cycle_dt is None or _to_naive_dt(a.get("created_at")) >= cycle_dt
    ]
    adj_sum = sum(float(a.get("amount") or 0.0) for a in cycle_adjs)
    cycle_pnl = sum(float(t.get("profit") or 0.0) for t in cycle_trades)
    current_balance = deposit_start + adj_sum + cycle_pnl

    sess_list = session_trades or []
    sess_pnl = sum(float(t.get("profit") or 0.0) for t in sess_list)
    bal_before_sess = current_balance - sess_pnl

    today_list = [t for t in cycle_trades if _to_naive_dt(t["open_time"]) >= today_start]
    today_pnl = sum(float(t.get("profit") or 0.0) for t in today_list)
    bal_day_start = current_balance - today_pnl

    week_list = [t for t in cycle_trades if _to_naive_dt(t["open_time"]) >= week_start]
    week_pnl = sum(float(t.get("profit") or 0.0) for t in week_list)
    bal_week_start = current_balance - week_pnl

    sess_m = compute_metrics(sess_list, bal_before_sess if deposit_start > 0 else 0.0)
    day_m = compute_metrics(today_list, bal_day_start if deposit_start > 0 else 0.0)
    week_m = compute_metrics(week_list, bal_week_start if deposit_start > 0 else 0.0)
    cycle_base = deposit_start + max(adj_sum, 0.0)
    cycle_m = compute_metrics(cycle_trades, cycle_base if deposit_start > 0 else 0.0)

    # Goal & days forecast
    goal_amount = float(settings.get("goal_amount") or 0.0)
    goal_pct = float(settings.get("goal_pct") or 0.0)
    target_balance = goal_amount if goal_amount > 0 else (deposit_start * (1.0 + goal_pct / 100.0) if goal_pct > 0 and deposit_start > 0 else 0.0)

    active_dates = sorted({_to_naive_dt(t["open_time"]).date() for t in cycle_trades if t.get("open_time")})
    n_days = len(active_dates)
    avg_daily_pnl = (cycle_pnl / n_days) if n_days > 0 else 0.0

    clean_trades = [t for t in cycle_trades if (not t.get("is_otc")) and int(t.get("expiry_sec") or 0) >= 60]
    clean_days = len({_to_naive_dt(t["open_time"]).date() for t in clean_trades if t.get("open_time")})
    clean_daily_pnl = (sum(float(t.get("profit") or 0.0) for t in clean_trades) / clean_days) if clean_days > 0 else 0.0

    remaining = (target_balance - current_balance) if target_balance > 0 else 0.0
    days_to_goal = math.ceil(remaining / avg_daily_pnl) if (target_balance > 0 and remaining > 0 and avg_daily_pnl > 0) else None
    clean_days_to_goal = math.ceil(remaining / clean_daily_pnl) if (target_balance > 0 and remaining > 0 and clean_daily_pnl > 0) else None

    return {
        "currency": currency,
        "deposit_start": deposit_start,
        "adj_sum": adj_sum,
        "current_balance": current_balance,
        "session": sess_m,
        "day": day_m,
        "week": week_m,
        "cycle": cycle_m,
        "active_days": n_days,
        "avg_daily_pnl": avg_daily_pnl,
        "clean_daily_pnl": clean_daily_pnl,
        "target_balance": target_balance,
        "remaining": remaining,
        "days_to_goal": days_to_goal,
        "clean_days_to_goal": clean_days_to_goal,
        "cycle_trades": cycle_trades,
        "today_trades": today_list,
    }


def analyze_errors(trades: list[dict]) -> dict:
    real_t = [t for t in trades if not t.get("is_otc")]
    otc_t = [t for t in trades if t.get("is_otc")]
    turbo_t = [t for t in trades if 0 < int(t.get("expiry_sec") or 0) < 60]
    norm_t = [t for t in trades if int(t.get("expiry_sec") or 0) >= 60]

    exp_1m = [t for t in trades if int(t.get("expiry_sec") or 0) == 60]
    exp_2_3m = [t for t in trades if 60 < int(t.get("expiry_sec") or 0) <= 180]
    exp_5m_plus = [t for t in trades if int(t.get("expiry_sec") or 0) > 180]

    call_t = [t for t in trades if str(t.get("direction") or "").upper() in ("CALL", "UP", "BUY")]
    put_t = [t for t in trades if str(t.get("direction") or "").upper() in ("PUT", "DOWN", "SELL")]

    ordered = sorted(trades, key=lambda t: _to_naive_dt(t["open_time"]) or datetime.min)
    tilt_reentries = 0
    tilt_pnl = 0.0
    double_clicks = 0

    max_win_streak = 0
    max_loss_streak = 0
    cur_w = 0
    cur_l = 0
    win_stakes = []
    loss_stakes = []
    gross_win = 0.0
    gross_loss = 0.0

    by_hour = {}
    by_weekday = {}
    for i, cur in enumerate(ordered):
        p = float(cur.get("profit") or 0.0)
        st = float(cur.get("stake") or 0.0)
        if p > 0:
            cur_w += 1
            cur_l = 0
            max_win_streak = max(max_win_streak, cur_w)
            gross_win += p
            if st > 0:
                win_stakes.append(st)
        elif p < 0:
            cur_l += 1
            cur_w = 0
            max_loss_streak = max(max_loss_streak, cur_l)
            gross_loss += abs(p)
            if st > 0:
                loss_stakes.append(st)

        t_cur = _to_naive_dt(cur.get("open_time"))
        if t_cur is not None:
            by_hour.setdefault(t_cur.hour, []).append(cur)
            by_weekday.setdefault(t_cur.weekday(), []).append(cur)

        if i > 0:
            prev = ordered[i - 1]
            t_prev = _to_naive_dt(prev.get("open_time"))
            if t_prev and t_cur:
                gap = (t_cur - t_prev).total_seconds()
                if float(prev.get("profit") or 0) < 0 and 0 <= gap <= 60:
                    tilt_reentries += 1
                    tilt_pnl += p
                if 0 <= gap <= 5 and prev.get("asset") == cur.get("asset") and prev.get("direction") == cur.get("direction"):
                    double_clicks += 1

    hourly_stats = []
    for hr in sorted(by_hour.keys()):
        m = compute_metrics(by_hour[hr])
        hourly_stats.append({"hour": hr, **m})

    weekday_names = ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Нд"]
    weekday_stats = []
    for wd in sorted(by_weekday.keys()):
        m = compute_metrics(by_weekday[wd])
        weekday_stats.append({"wd": wd, "name": weekday_names[wd], **m})

    by_asset = {}
    for t in trades:
        a = t.get("asset") or "?"
        by_asset.setdefault(a, []).append(t)
    asset_stats = []
    for a, items in by_asset.items():
        if len(items) >= 3:
            m = compute_metrics(items)
            asset_stats.append({"asset": a, **m})
    asset_stats.sort(key=lambda x: x["net"], reverse=True)

    n_all = len(trades)
    expectancy = ((gross_win - gross_loss) / n_all) if n_all else 0.0
    profit_factor = (gross_win / gross_loss) if gross_loss > 0 else (99.0 if gross_win > 0 else 0.0)
    avg_stake_win = (sum(win_stakes) / len(win_stakes)) if win_stakes else 0.0
    avg_stake_loss = (sum(loss_stakes) / len(loss_stakes)) if loss_stakes else 0.0

    return {
        "real": compute_metrics(real_t),
        "otc": compute_metrics(otc_t),
        "turbo": compute_metrics(turbo_t),
        "normal": compute_metrics(norm_t),
        "exp_1m": compute_metrics(exp_1m),
        "exp_2_3m": compute_metrics(exp_2_3m),
        "exp_5m_plus": compute_metrics(exp_5m_plus),
        "call": compute_metrics(call_t),
        "put": compute_metrics(put_t),
        "tilt_reentries": tilt_reentries,
        "tilt_pnl": tilt_pnl,
        "double_clicks": double_clicks,
        "max_win_streak": max_win_streak,
        "max_loss_streak": max_loss_streak,
        "avg_stake_win": avg_stake_win,
        "avg_stake_loss": avg_stake_loss,
        "profit_factor": profit_factor,
        "expectancy": expectancy,
        "hourly_stats": hourly_stats,
        "weekday_stats": weekday_stats,
        "best_assets": asset_stats[:3],
        "worst_assets": list(reversed(asset_stats[-3:])) if len(asset_stats) > 3 else [],
    }


def _fmt_pct(pct) -> str:
    if pct is None:
        return ""
    return f" ({pct:+.2f}%)"


def format_session_summary(info: dict, new_count: int, dupes: int, ai_note: str = "") -> str:
    cur = html.escape(info["currency"])
    s = info["session"]
    d = info["day"]
    w = info["week"]
    c = info["cycle"]
    lines = [
        f"📒 <b>Сесію додано до щоденника</b> (+{new_count} нових угод, дублів пропущено: {dupes})",
        f"• <b>Ця сесія:</b> {s['wins']}W / {s['losses']}L ({s['wr']:.1f}%) · <b>{s['net']:+.2f} {cur}</b>{_fmt_pct(s['pct'])}",
        f"• <b>За сьогодні:</b> {d['wins']}W / {d['losses']}L ({d['wr']:.1f}%) · <b>{d['net']:+.2f} {cur}</b>{_fmt_pct(d['pct'])}",
        f"• <b>За тиждень:</b> {w['wins']}W / {w['losses']}L ({w['wr']:.1f}%) · <b>{w['net']:+.2f} {cur}</b>{_fmt_pct(w['pct'])}",
        f"• <b>За цикл:</b> {c['wins']}W / {c['losses']}L ({c['wr']:.1f}%) · <b>{c['net']:+.2f} {cur}</b>{_fmt_pct(c['pct'])}",
    ]
    if info["deposit_start"] > 0:
        lines.append(f"💰 <b>Поточний депозит:</b> {info['current_balance']:.2f} {cur} (старт циклу: {info['deposit_start']:.2f} {cur})")
    else:
        lines.append("💡 <i>Вкажіть свій депозит у «💰 Депозит і ціль», щоб бачити % доходу і прогноз до цілі.</i>")
    if info["target_balance"] > 0:
        if info["remaining"] <= 0:
            lines.append(f"🏆 <b>Ціль {info['target_balance']:.2f} {cur} досягнуто!</b>")
        elif info["days_to_goal"]:
            lines.append(f"🎯 <b>До цілі {info['target_balance']:.2f} {cur}:</b> ~{info['days_to_goal']} торг. днів (при темпі {info['avg_daily_pnl']:+.2f} {cur}/день)")
    if ai_note:
        lines.append("")
        lines.append(f"🤖 <b>Висновок:</b> {html.escape(ai_note)}")
    return "\n".join(lines)


def format_period_summary(info: dict, mode: str = "cycle") -> str:
    cur = html.escape(info["currency"])
    m = info["day"] if mode == "day" else info["cycle"]
    title = "📅 <b>Щоденник · За сьогодні</b>" if mode == "day" else "📈 <b>Щоденник · За поточний цикл</b>"
    lines = [
        title,
        f"• Угод: <b>{m['total']}</b> ({m['wins']}W / {m['losses']}L, WR <b>{m['wr']:.1f}%</b>)",
        f"• Результат: <b>{m['net']:+.2f} {cur}</b>{_fmt_pct(m['pct'])}",
    ]
    if mode != "day" and info["active_days"] > 0:
        lines.append(f"• Торгових днів: <b>{info['active_days']}</b> · середній день: <b>{info['avg_daily_pnl']:+.2f} {cur}</b>")
    if info["deposit_start"] > 0:
        lines.append(f"• Баланс зараз: <b>{info['current_balance']:.2f} {cur}</b> (старт: {info['deposit_start']:.2f} {cur})")
    return "\n".join(lines)


def format_error_report(err: dict, currency: str = "$") -> str:
    cur = html.escape(currency)
    r, o = err["real"], err["otc"]
    tb, nm = err["turbo"], err["normal"]
    c_m, p_m = err["call"], err["put"]
    e1, e23, e5 = err["exp_1m"], err["exp_2_3m"], err["exp_5m_plus"]
    lines = [
        "🔍 <b>Розширена статистика і нюанси</b>",
        "",
        "<b>1. Ринок та експірації:</b>",
        f"• <b>Real FX:</b> {r['total']} уг. · WR <b>{r['wr']:.1f}%</b> · {r['net']:+.2f} {cur}",
        f"• <b>OTC:</b> {o['total']} уг. · WR <b>{o['wr']:.1f}%</b> · {o['net']:+.2f} {cur}",
        f"• <b>Турбо (&lt;60с):</b> {tb['total']} уг. · WR <b>{tb['wr']:.1f}%</b> · {tb['net']:+.2f} {cur}",
        f"• <b>1хв (60с):</b> {e1['total']} уг. · WR <b>{e1['wr']:.1f}%</b> · {e1['net']:+.2f} {cur}",
        f"• <b>2–3хв:</b> {e23['total']} уг. · WR <b>{e23['wr']:.1f}%</b> · {e23['net']:+.2f} {cur}",
        f"• <b>5хв+:</b> {e5['total']} уг. · WR <b>{e5['wr']:.1f}%</b> · {e5['net']:+.2f} {cur}",
        "",
        "<b>2. Напрямок, серії та дисципліна:</b>",
        f"• <b>CALL / PUT:</b> CALL {c_m['wr']:.1f}% ({c_m['net']:+.1f}) | PUT {p_m['wr']:.1f}% ({p_m['net']:+.1f})",
        f"• <b>Серії:</b> макс. WIN підряд <b>{err['max_win_streak']}</b> · макс. LOSS підряд <b>{err['max_loss_streak']}</b>",
        f"• <b>Profit Factor:</b> <b>{err['profit_factor']:.2f}</b> · <b>Очікування/угода:</b> {err['expectancy']:+.2f} {cur}",
        f"• <b>Середня ставка:</b> на WIN <b>{err['avg_stake_win']:.2f}</b> vs на LOSS <b>{err['avg_stake_loss']:.2f}</b> {cur}",
        f"• <b>Поспіх після мінусу (&lt;60с):</b> {err['tilt_reentries']} уг. ({err['tilt_pnl']:+.2f} {cur}) · <b>Подвійні кліки:</b> {err['double_clicks']}",
    ]
    if err.get("avg_stake_loss", 0) > err.get("avg_stake_win", 0) * 1.25 and err.get("avg_stake_win", 0) > 0:
        lines.append("⚠️ <i>Помічено завищення ставки на збиткових угодах (ризик догона/тілту).</i>")

    h_list = [h for h in (err.get("hourly_stats") or []) if h["total"] >= 2]
    if h_list:
        best_h = sorted(h_list, key=lambda x: x["net"], reverse=True)[:3]
        worst_h = sorted(h_list, key=lambda x: x["net"])[:2]
        lines.append("")
        lines.append("<b>3. Години та дні тижня:</b>")
        lines.append("• 🟢 <b>Кращі години:</b> " + ", ".join(f"{h['hour']:02d}:00 ({h['wr']:.0f}%, {h['net']:+.1f})" for h in best_h))
        if worst_h and worst_h[0]["net"] < 0:
            lines.append("• 🔴 <b>Слабкі години:</b> " + ", ".join(f"{h['hour']:02d}:00 ({h['wr']:.0f}%, {h['net']:+.1f})" for h in worst_h if h["net"] < 0))
    w_list = err.get("weekday_stats") or []
    if w_list:
        lines.append("• <b>По днях:</b> " + " | ".join(f"{w['name']} {w['wr']:.0f}% ({w['net']:+.0f})" for w in w_list))

    if err["best_assets"] or err["worst_assets"]:
        lines.append("")
        lines.append("<b>4. Активи (мін. 3 угоди):</b>")
        if err["best_assets"]:
            lines.append("✅ <b>Топ:</b> " + ", ".join(f"{html.escape(a['asset'])} ({a['wr']:.0f}%, {a['net']:+.1f})" for a in err["best_assets"]))
        if err["worst_assets"]:
            lines.append("⚠️ <b>Аутсайдери:</b> " + ", ".join(f"{html.escape(a['asset'])} ({a['wr']:.0f}%, {a['net']:+.1f})" for a in err["worst_assets"]))
    return "\n".join(lines)


def format_deposit_goal_report(info: dict) -> str:
    cur = html.escape(info["currency"])
    lines = ["💰 <b>Депозит і ціль</b>"]
    if info["deposit_start"] <= 0:
        lines.append("Стартовий депозит ще не задано. Натисніть <b>«💵 Вказати депозит»</b>.")
        return "\n".join(lines)

    lines.append(f"• Старт циклу: <b>{info['deposit_start']:.2f} {cur}</b>")
    if abs(info["adj_sum"]) > 1e-6:
        lines.append(f"• Поповнення / виводи: <b>{info['adj_sum']:+.2f} {cur}</b>")
    lines.append(f"• Поточний баланс: <b>{info['current_balance']:.2f} {cur}</b>")
    lines.append(f"• За день: <b>{info['day']['net']:+.2f} {cur}</b>{_fmt_pct(info['day']['pct'])}")
    lines.append(f"• За тиждень: <b>{info['week']['net']:+.2f} {cur}</b>{_fmt_pct(info['week']['pct'])}")
    lines.append(f"• За цикл: <b>{info['cycle']['net']:+.2f} {cur}</b>{_fmt_pct(info['cycle']['pct'])}")

    if info["target_balance"] > 0:
        lines.append("")
        lines.append(f"🎯 <b>Ціль:</b> {info['target_balance']:.2f} {cur}")
        if info["remaining"] <= 0:
            lines.append("🏆 <b>Вітаю! Ціль уже досягнута.</b>")
        else:
            lines.append(f"• Залишилось: <b>{info['remaining']:.2f} {cur}</b>")
            if info["days_to_goal"]:
                lines.append(
                    f"• Прогноз по поточному темпу ({info['avg_daily_pnl']:+.2f} {cur}/день): "
                    f"<b>~{info['days_to_goal']} торг. днів</b>"
                )
                if info["clean_days_to_goal"] and info["clean_days_to_goal"] < info["days_to_goal"]:
                    lines.append(
                        f"• Без OTC і турбо ({info['clean_daily_pnl']:+.2f} {cur}/день): "
                        f"<b>~{info['clean_days_to_goal']} торг. днів</b>"
                    )
            else:
                lines.append(
                    f"⚠️ Поточний середній день: <b>{info['avg_daily_pnl']:+.2f} {cur}</b> — "
                    "потрібно вийти в стабільний плюс (прибрати OTC/турбо), щоб розрахувати строк."
                )
    else:
        lines.append("\n🎯 Ціль ще не задана. Натисніть <b>«🎯 Задати ціль»</b>.")
    return "\n".join(lines)


def build_ai_journal_commentary(ai_advisor, info: dict, err: dict) -> str:
    s = info["session"]
    # Deterministic fallback first
    fallback_parts = []
    if s["total"] > 0:
        if s["wr"] >= 60:
            fallback_parts.append(f"Сильна сесія ({s['wr']:.1f}% WR, {s['net']:+.2f} {info['currency']}).")
        elif s["wr"] >= 52:
            fallback_parts.append(f"Рівна сесія ({s['wr']:.1f}% WR, {s['net']:+.2f} {info['currency']}).")
        else:
            fallback_parts.append(f"Складна сесія ({s['wr']:.1f}% WR, {s['net']:+.2f} {info['currency']}).")
    if err["otc"]["total"] >= 3 and err["otc"]["net"] < 0 and err["real"]["net"] > err["otc"]["net"]:
        fallback_parts.append(f"OTC тягне вниз ({err['otc']['net']:+.2f} {info['currency']}) — краще триматися чистих FX-пар.")
    if err["tilt_reentries"] > 0:
        fallback_parts.append(f"Виявлено {err['tilt_reentries']} швидких входів (<60с) після мінусу ({err['tilt_pnl']:+.2f} {info['currency']}) — робіть паузу.")
    fallback = " ".join(fallback_parts) or "Продовжуйте фіксувати кожну сесію для точної статистики."

    if not ai_advisor or not getattr(ai_advisor, "api_key", None):
        return fallback
    try:
        prompt = (
            "Ти простий, доброзичливий коуч трейдера. Поясни 3–4 короткими реченнями українською мовою "
            "без складних термінів, як пройшла сесія і що варто покращити:\n"
            f"- Сесія: {s['wins']}W/{s['losses']}L ({s['wr']:.1f}%), PnL {s['net']:+.2f} {info['currency']}\n"
            f"- Real FX: {err['real']['wr']:.1f}% ({err['real']['net']:+.2f}), OTC: {err['otc']['wr']:.1f}% ({err['otc']['net']:+.2f})\n"
            f"- Турбо (<60с): {err['turbo']['wr']:.1f}% ({err['turbo']['net']:+.2f}), Робочі (>=60с): {err['normal']['wr']:.1f}% ({err['normal']['net']:+.2f})\n"
            f"- Швидкі перезаходи після мінусу: {err['tilt_reentries']} ({err['tilt_pnl']:+.2f}), подвійні кліки: {err['double_clicks']}"
        )
        ans = ai_advisor._generate_text(prompt, max_tokens=280) if hasattr(ai_advisor, "_generate_text") else ""
        if ans and not ans.startswith("⚠️"):
            return ans.strip()[:600]
    except Exception:
        pass
    return fallback


def export_journal_csv(trades: list[dict]) -> io.BytesIO:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["UUID", "Asset", "OTC", "Direction", "Expiry", "OpenTime", "CloseTime", "Stake", "Profit", "Currency"])
    for t in trades:
        writer.writerow([
            t.get("trade_uuid"), t.get("asset"), t.get("is_otc"), t.get("direction"),
            t.get("expiry"), t.get("open_time"), t.get("close_time"),
            t.get("stake"), t.get("profit"), t.get("currency"),
        ])
    raw = io.BytesIO(buf.getvalue().encode("utf-8-sig"))
    raw.name = "racio_journal_export.csv"
    raw.seek(0)
    return raw


def calculate_ramp_plan(start_balance: float, target_balance: float, days: int) -> dict:
    """
    Build a compound deposit ramp-up plan with a smooth linear daily % taper
    (p_start -> p_end) such that:
      - ending balance is approximately target_balance
      - every next day produces strictly more absolute profit than the previous day.
    """
    start = float(start_balance)
    target = float(target_balance)
    n = int(days)
    if start <= 0 or target <= start or n < 1:
        raise ValueError("Потрібно: старт > 0, ціль > старту, днів >= 1.")
    n = min(n, 60)

    def _simulate(p_start: float, alpha: float):
        bal = start
        rows = []
        p_end = p_start * alpha
        for d in range(1, n + 1):
            frac = ((d - 1) / (n - 1)) if n > 1 else 0.0
            pct = p_start + (p_end - p_start) * frac
            profit = bal * pct
            end_bal = bal + profit
            rows.append({
                "day": d,
                "start": bal,
                "profit": profit,
                "end": end_bal,
                "pct": pct * 100.0,
            })
            bal = end_bal
        return bal, rows

    def _is_strictly_increasing_profit(rows: list[dict]) -> bool:
        for i in range(1, len(rows)):
            if rows[i]["profit"] <= rows[i - 1]["profit"]:
                return False
        return True

    def _solve_for_alpha(alpha: float):
        lo, hi = 0.0001, 2.0
        for _ in range(60):
            mid = (lo + hi) / 2.0
            end_b, _ = _simulate(mid, alpha)
            if end_b < target:
                lo = mid
            else:
                hi = mid
        p_s = (lo + hi) / 2.0
        end_b, rows = _simulate(p_s, alpha)
        return p_s, end_b, rows

    # Try smooth taper starting from 0.39 (like 32% -> 12.5%) and gently raise alpha
    # if needed to guarantee strictly increasing daily absolute profit.
    chosen = None
    for alpha in (0.39, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.0):
        p_s, end_b, rows = _solve_for_alpha(alpha)
        if _is_strictly_increasing_profit(rows):
            chosen = (p_s, p_s * alpha, end_b, rows)
            break
    if chosen is None:
        p_s, end_b, rows = _solve_for_alpha(1.0)
        chosen = (p_s, p_s, end_b, rows)

    p_start, p_end, final_bal, rows = chosen
    return {
        "start": start,
        "target": target,
        "end": final_bal,
        "days": n,
        "p_start_pct": p_start * 100.0,
        "p_end_pct": p_end * 100.0,
        "rows": rows,
    }


def _fmt_num(val: float) -> str:
    if abs(val) >= 1000:
        return f"{round(val):,}".replace(",", " ")
    if abs(val) >= 100:
        return f"{val:.0f}"
    return f"{val:.2f}"


def format_ramp_plan_text(plan: dict, currency: str = "") -> str:
    cur = f" {html.escape(currency)}" if currency else ""
    lines = [
        f"🚀 <b>ПЛАН РОЗГОНУ • {plan['days']} ДНІВ</b>",
        f"{_fmt_num(plan['start'])}{cur} → ~{_fmt_num(plan['end'])}{cur} | "
        f"Плавний спад <b>{plan['p_start_pct']:.1f}% → {plan['p_end_pct']:.1f}%</b>",
        "<i>Кожен наступний день дає більший абсолютний профіт, при меншому % ризику.</i>",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# V20: Separate Ramp-Cycle Statistics, Bot-vs-Manual Split & Discipline Map
# ---------------------------------------------------------------------------
def get_daily_pnl_map(trades: list[dict]) -> dict[str, float]:
    out: dict[str, float] = {}
    for t in trades or []:
        dt = _to_naive_dt(t.get("close_time") or t.get("open_time"))
        if dt is None:
            continue
        k = dt.strftime("%Y-%m-%d")
        out[k] = round(out.get(k, 0.0) + float(t.get("profit") or 0.0), 2)
    return out


def compute_ramp_cycle_stats(trades: list[dict], plan: dict) -> dict:
    """Compute statistics strictly for trades inside the current ramp cycle."""
    started_raw = plan.get("started_at")
    started_dt = _parse_dt(started_raw) if started_raw else None
    started_naive = _to_naive_dt(started_dt) if started_dt else None
    scoped = []
    for t in trades or []:
        tdt = _to_naive_dt(t.get("open_time") or t.get("close_time"))
        if started_naive is not None and tdt is not None and tdt < started_naive:
            continue
        scoped.append(t)

    total = len(scoped)
    wins = sum(1 for t in scoped if float(t.get("profit") or 0.0) > 0)
    losses = sum(1 for t in scoped if float(t.get("profit") or 0.0) < 0)
    gross_win = sum(float(t.get("profit") or 0.0) for t in scoped if float(t.get("profit") or 0.0) > 0)
    gross_loss = abs(sum(float(t.get("profit") or 0.0) for t in scoped if float(t.get("profit") or 0.0) < 0))
    net_pnl = sum(float(t.get("profit") or 0.0) for t in scoped)
    pf = (gross_win / gross_loss) if gross_loss > 0 else (99.0 if gross_win > 0 else 0.0)
    wr = (wins / (wins + losses) * 100.0) if (wins + losses) > 0 else 0.0

    # Max consecutive losses
    cur_l = 0
    max_l = 0
    for t in sorted(scoped, key=lambda x: _to_naive_dt(x.get("close_time") or x.get("open_time")) or _to_naive_dt("2000-01-01")):
        p = float(t.get("profit") or 0.0)
        if p < 0:
            cur_l += 1
            if cur_l > max_l:
                max_l = cur_l
        elif p > 0:
            cur_l = 0

    daily = get_daily_pnl_map(scoped)
    best_day = max(daily.items(), key=lambda x: x[1]) if daily else None
    worst_day = min(daily.items(), key=lambda x: x[1]) if daily else None
    start_b = float(plan.get("start") or 0.0)
    target_b = float(plan.get("target") or plan.get("end") or 0.0)
    cur_bal = start_b + net_pnl
    remaining = max(0.0, target_b - cur_bal)
    avg_daily = (net_pnl / len(daily)) if daily else 0.0
    est_days_left = (remaining / avg_daily) if avg_daily > 0 else None
    done_days = len(plan.get("done_days") or plan.get("completed_days") or [])
    planned_profit = sum(float(r.get("profit") or 0.0) for r in (plan.get("rows") or [])[: max(1, done_days)]) if done_days > 0 else 0.0

    return {
        "cycle_id": plan.get("cycle_id", 1),
        "started_at": started_raw or "—",
        "total": total,
        "wins": wins,
        "losses": losses,
        "wr": round(wr, 1),
        "net_pnl": round(net_pnl, 2),
        "pf": round(pf, 2),
        "max_loss_streak": max_l,
        "days_traded": len(daily),
        "best_day": best_day,
        "worst_day": worst_day,
        "current_balance": round(cur_bal, 2),
        "remaining": round(remaining, 2),
        "avg_daily_pnl": round(avg_daily, 2),
        "est_days_left": round(est_days_left, 1) if est_days_left is not None else None,
        "planned_profit_so_far": round(planned_profit, 2),
        "delta_vs_plan": round(net_pnl - planned_profit, 2) if done_days > 0 else round(net_pnl, 2),
        "daily_map": daily,
    }


def format_ramp_cycle_report(stats: dict, plan: dict, currency: str = "") -> str:
    cur = f" {html.escape(currency)}" if currency else ""
    lines = [
        f"📊 <b>СТАТИСТИКА РОЗГОНУ (Цикл #{stats['cycle_id']})</b>",
        f"Старт: <code>{html.escape(str(stats['started_at'])[:10])}</code> · Днів у торгівлі: <b>{stats['days_traded']}</b>",
        f"Угод: <b>{stats['total']}</b> ({stats['wins']}W / {stats['losses']}L) · WR: <b>{stats['wr']:.1f}%</b> · PF: <b>{stats['pf']:.2f}</b>",
        f"PnL циклу: <b>{stats['net_pnl']:+,.2f}{cur}</b> · Баланс: <b>{stats['current_balance']:,.2f}{cur}</b>",
        f"До цілі ({_fmt_num(float(plan.get('target') or plan.get('end') or 0))}{cur}): <b>{_fmt_num(stats['remaining'])}{cur}</b>",
    ]
    if stats["est_days_left"] is not None:
        lines.append(f"Прогноз за поточним темпом: <b>~{stats['est_days_left']:.1f} торг. дн.</b>")
    if stats["best_day"]:
        lines.append(f"Найкращий день: <b>{stats['best_day'][0]}</b> ({stats['best_day'][1]:+.2f}{cur})")
    if stats["worst_day"]:
        lines.append(f"Найгірший день: <b>{stats['worst_day'][0]}</b> ({stats['worst_day'][1]:+.2f}{cur})")
    lines.append(f"Макс. серія мінусів: <b>{stats['max_loss_streak']}</b>")
    return "\n".join(lines)


def _norm_asset(raw: str) -> str:
    s = str(raw or "").upper().replace("OANDA:", "").replace("IC MARKETS:", "").replace("-OTC", "").replace(" OTC", "").replace("_", "/").strip()
    if len(s) == 6 and "/" not in s:
        return f"{s[:3]}/{s[3:]}"
    return s


def compare_bot_vs_manual(trades: list[dict], bot_signals: list[dict], tolerance_sec: int = 240) -> dict:
    """Split broker trades into Bot-assisted vs Manual by matching (pair, dir, time)."""
    sig_index: dict[tuple[str, str], list] = {}
    for s in bot_signals or []:
        pair = _norm_asset(s.get("ticker") or s.get("pair") or "")
        d = str(s.get("signal_type") or s.get("direction") or "").upper()
        if d in ("BUY", "UP", "ВГОРУ"):
            d = "CALL"
        elif d in ("SELL", "DOWN", "ВНИЗ"):
            d = "PUT"
        dt = _to_naive_dt(s.get("created_at") or s.get("timestamp"))
        if pair and d in ("CALL", "PUT") and dt is not None:
            sig_index.setdefault((pair, d), []).append(dt)

    bot_t, man_t = [], []
    for t in trades or []:
        pair = _norm_asset(t.get("asset") or t.get("ticker") or "")
        d_raw = str(t.get("direction") or "").upper()
        if any(x in d_raw for x in ("CALL", "BUY", "UP", "ВЫШЕ", "ВГОРУ")):
            d = "CALL"
        elif any(x in d_raw for x in ("PUT", "SELL", "DOWN", "НИЖЕ", "ВНИЗ")):
            d = "PUT"
        else:
            d = ""
        tdt = _to_naive_dt(t.get("open_time") or t.get("close_time"))
        matched = False
        if pair and d and tdt is not None:
            for sdt in sig_index.get((pair, d), []):
                if abs((tdt - sdt).total_seconds()) <= tolerance_sec:
                    matched = True
                    break
        (bot_t if matched else man_t).append(t)

    def _agg(lst):
        w = sum(1 for x in lst if float(x.get("profit") or 0.0) > 0)
        l = sum(1 for x in lst if float(x.get("profit") or 0.0) < 0)
        pnl = sum(float(x.get("profit") or 0.0) for x in lst)
        wr = (w / (w + l) * 100.0) if (w + l) > 0 else 0.0
        return {"total": len(lst), "wins": w, "losses": l, "wr": round(wr, 1), "pnl": round(pnl, 2)}

    return {"bot": _agg(bot_t), "manual": _agg(man_t)}

