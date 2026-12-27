# -*- coding: utf-8 -*-
import html
import math
from datetime import timedelta

from config import AUTO_DISABLE_WR_THRESHOLD, PAYOUT, PRUNE_WR_THRESHOLD, normalize_pair_name
from strategy_engine import STRATEGIES_META, STRATEGY_CATEGORIES, get_strategy_expiration
from trading_sessions import get_tz_info, session_name, utc_datetime

HOLDOUT = {"REV_RSI14": (276, 67.03), "REV_BB3": (351, 65.24), "REV_RSI7": (921, 60.80)}
PERIODS = {"today": "сьогодні", "7": "7 днів", "30": "30 днів", "all": "все"}

SESSION_LABELS = {
    "Overlap": "Overlap (Лондон + Нью-Йорк)",
    "London": "Лондон",
    "NY": "Нью-Йорк",
    "Asia": "Азія",
    "Other": "Міжсесійний перехід",
}


def format_pair_name(ticker: str | None) -> str:
    return normalize_pair_name(ticker) or "—"


def _is_jpy_pair(pair: str | None, price: float | None = None) -> bool:
    clean = format_pair_name(pair)
    if clean and clean != "—":
        return "JPY" in clean
    if price is not None:
        return abs(float(price)) >= 20.0
    return False


def format_price(price: float | None, pair: str | None = None) -> str:
    if price is None:
        return "немає котирування"
    fmt = "{:.3f}" if _is_jpy_pair(pair, price) else "{:.5f}"
    return fmt.format(float(price))


def localized_session_name(value) -> str:
    raw = session_name(value)
    return SESSION_LABELS.get(raw, raw)


def break_even_pct(payout: float = PAYOUT) -> float:
    return 50.0


def wr_badge(wins: int, total: int, payout: float = PAYOUT, wr_threshold: float = AUTO_DISABLE_WR_THRESHOLD) -> str:
    if total <= 0:
        return "⚪"
    wr = wins / total
    if wr * 100.0 >= break_even_pct(payout):
        return "🟢"
    if wr >= float(wr_threshold):
        return "🟡"
    return "🔴"


def format_wr_tag(wr_entry: dict | None, payout: float = PAYOUT, prune_th: float = PRUNE_WR_THRESHOLD) -> str:
    if not wr_entry or not wr_entry.get("total") or wr_entry.get("wr") is None:
        return "[—]"
    wr_pct = float(wr_entry["wr"])
    tot = int(wr_entry["total"])
    tot_s = f"{tot / 1000:.1f}k" if tot >= 1000 else str(tot)
    src = "L" if wr_entry.get("source") == "LIVE" else "B"
    return f"[{src}:{wr_pct:.0f}%·{tot_s}]"


def progress_bar(percent):
    filled = max(0, min(10, round(percent / 10)))
    return "█" * filled + "░" * (10 - filled)


def _wilson_lower(wins: int, total: int, z: float = 1.96) -> float:
    if total <= 0:
        return 0.5
    p = wins / total
    denom = 1.0 + (z * z) / total
    center = p + (z * z) / (2.0 * total)
    rad = z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)
    return max(0.0, min(1.0, (center - rad) / denom))


def compute_signal_confidence(cand: dict, payout: float = PAYOUT) -> tuple[int, str, str]:
    preset = str(cand.get("strategy") or "")
    sig_dir = str(cand.get("signal") or "CALL").upper()
    score = 50.0

    c_votes = int(cand.get("call_votes") or 0)
    p_votes = int(cand.get("put_votes") or 0)
    total_votes = c_votes + p_votes
    if total_votes > 0:
        win_votes = max(c_votes, p_votes)
        opp_votes = min(c_votes, p_votes)
        c_score = float(cand.get("confluence_score") or win_votes)
        net_ratio = (win_votes - opp_votes) / total_votes
        score += min(16.0, max(0.0, (c_score - 0.8) * 6.5)) * net_ratio
        score -= opp_votes * 3.5
    else:
        prio = float(cand.get("priority") or 80)
        score += 3.0 if prio >= 90 else 1.5

    confs = int(cand.get("confirmations") or 0)
    if confs > 0:
        score += min(7.0, confs * 5.5)

    chop = cand.get("chop")
    adx = cand.get("adx")
    meta = STRATEGIES_META.get(preset, {})
    regime = str(cand.get("regime") or meta.get("regime") or "").upper()
    cat = str(meta.get("family") or meta.get("category") or "").upper()
    is_reversion_style = (
        regime in ("REVERSION", "RANGE", "SMC", "PA")
        or cat in ("REVERSION", "OSCILLATOR", "SMC", "PA", "MEAN", "DIV")
        or preset.startswith(("REV_", "LIQ_", "DIV_", "BB_", "CRSI_", "PIVOT_", "MR_", "SM_", "DV_"))
    )

    if is_reversion_style:
        if chop is not None:
            score += 5.0 if float(chop) >= 52.0 else (2.0 if float(chop) >= 45.0 else (-6.0 if float(chop) < 38.0 else 0.0))
        if adx is not None:
            score += 3.0 if float(adx) < 22.0 else (-5.0 if float(adx) > 32.0 else 0.0)
    else:
        if adx is not None:
            score += 5.0 if float(adx) >= 25.0 else (-6.0 if float(adx) < 18.0 else 0.0)
        if chop is not None:
            score += 4.0 if float(chop) < 45.0 else (-6.0 if float(chop) >= 58.0 else 0.0)

    rsi = cand.get("rsi")
    if rsi is not None:
        r = float(rsi)
        if is_reversion_style:
            if (sig_dir == "CALL" and r <= 22.0) or (sig_dir == "PUT" and r >= 78.0):
                score += 7.0
            elif (sig_dir == "CALL" and r <= 32.0) or (sig_dir == "PUT" and r >= 68.0):
                score += 4.0
            elif (sig_dir == "CALL" and r >= 65.0) or (sig_dir == "PUT" and r <= 35.0):
                score -= 4.0
        else:
            if (sig_dir == "CALL" and r >= 75.0) or (sig_dir == "PUT" and r <= 25.0):
                score -= 4.0
            elif (sig_dir == "CALL" and 50.0 <= r <= 66.0) or (sig_dir == "PUT" and 34.0 <= r <= 50.0):
                score += 2.5

    be = 0.50
    hw, ht = cand.get("hist_wins"), cand.get("hist_total")
    if hw is not None and ht:
        score += max(-10.0, min(10.0, (_wilson_lower(int(hw), int(ht)) - be) * 80.0))
    elif preset in HOLDOUT:
        n_h, wr_h = HOLDOUT[preset]
        score += max(-3.0, min(3.0, (_wilson_lower(round(n_h * wr_h / 100.0), n_h) - be) * 30.0))

    pct = int(round(max(25.0, min(92.0, score))))
    if pct >= 76:
        return pct, "ВИСОКА", "🔥"
    if pct >= 62:
        return pct, "ДОБРА", "🟢"
    if pct >= 48:
        return pct, "ПОМІРНА", "🟡"
    return pct, "БАЗОВА", "🟠"


def wr_line(title, rows, auto_disabled=False, payout: float = PAYOUT, wr_threshold: float = AUTO_DISABLE_WR_THRESHOLD):
    decisive = [r for r in rows if r.get("status") == "CLOSED" and r.get("result") in ("WIN", "LOSS")]
    n = len(decisive)
    wins = sum(r["result"] == "WIN" for r in decisive)
    losses = n - wins
    percent = 100.0 * wins / n if n else 0.0
    ico = wr_badge(wins, n, payout=payout, wr_threshold=wr_threshold)
    suffix = " ⛔" if auto_disabled else ""
    clean_title = html.escape(
        format_pair_name(title)
        if (":" in title or ("_" in title and "/" not in title and title not in STRATEGIES_META))
        else title
    )
    if not n:
        return f"{ico} <b>{clean_title}</b> — немає угод{suffix}"
    return f"{ico} <b>{clean_title}</b> — <b>{percent:.1f}%</b> ({wins}✅ / {losses}❌ · {n}){suffix}"


def big_digits(value) -> str:
    """Великі цифри-кнопки: Telegram не дозволяє змінювати розмір шрифту."""
    return "".join(f"{d}\ufe0f\u20e3" for d in str(int(value)))


def signal_card(pair, cand, entry, now, tz_name: str = "Europe/Kyiv", risk_amount: float | None = None):
    _ = risk_amount
    exp = get_strategy_expiration(cand)
    tf = cand.get("tf") or STRATEGIES_META.get(cand.get("strategy", ""), {}).get("tf", "5m")
    expires_utc = utc_datetime(now) + timedelta(minutes=exp)
    tz_label, tz_obj = get_tz_info(tz_name)
    expires_local = expires_utc.astimezone(tz_obj)
    direction = "🟢 CALL ↑" if cand["signal"] == "CALL" else "🔴 PUT ↓"
    clean_pair = format_pair_name(pair)
    price_fmt = format_price(entry, clean_pair)
    exp_mode_label = "Золота середина" if cand.get("exp_mode") == "DYN" else "Фіксована"

    conf_pct, conf_label, conf_ico = compute_signal_confidence(cand)
    conf_bar = progress_bar(conf_pct)
    sess_txt = localized_session_name(cand.get("bar_end") or now)

    early_tag = " · ⚡ <b>S/R РАННІЙ ВХІД</b>" if cand.get("early_sr") else ""
    parts = [
        f"<b>{html.escape(clean_pair)} · {direction}</b>{early_tag}",
        f"⏳ <b>ЕКСПІРАЦІЯ: {exp} ХВИЛИН</b>",
        f"👉 {big_digits(exp)} <b>ХВ</b>",
        f"🕒 До <b>{expires_local:%H:%M} {html.escape(tz_label)}</b> ({expires_utc:%H:%M} UTC) · {exp_mode_label}",
        f"{conf_ico} Рейтинг: <b>{conf_pct}% ({conf_label})</b> [{conf_bar}]",
    ]

    rsi_part = f" · RSI: {float(cand['rsi']):.1f}" if cand.get("rsi") is not None else ""
    parts.append(f"📍 Вхід: <b>{price_fmt}</b>{rsi_part}")
    parts.append(f"🌐 Сесія: {html.escape(sess_txt)}")

    agreeing = cand.get("agreeing_strategies") or []
    opposing = cand.get("opposing_strategies") or []
    if len(agreeing) > 1 or opposing:
        parts.append(f"🧩 Збіг сигналів: <b>{len(agreeing)} за</b> · {len(opposing)} проти")

    if cand.get("sr_note"):
        parts.append(f"📐 Рівень: <b>{html.escape(str(cand['sr_note']))}</b>")

    metrics = []
    if cand.get("chop") is not None:
        metrics.append(f"CHOP {float(cand['chop']):.1f}")
    if cand.get("adx") is not None:
        metrics.append(f"ADX {float(cand['adx']):.1f}")
    metrics.append(f"ТФ {html.escape(str(tf))}")
    if cand.get("feed_tag"):
        metrics.append(html.escape(str(cand["feed_tag"])))
    parts.append(f"📊 Ринок: {' | '.join(metrics)}")
    if cand.get("preset_label"):
        _em = str(cand.get("exp_mode") or "FIX").upper()
        parts.append(f"🎛 Режим: <b>{html.escape(str(cand['preset_label']))}</b> · {_em} ({exp} хв)")
    return "\n".join(parts)


def settlement_text(result, exit_price, pips, pair: str | None = None, entry_price: float | None = None, signal_type: str | None = None):
    icon = {"WIN": "✅", "LOSS": "❌", "NEUTRAL": "➖", "VOID": "⚪"}.get(result, "⚪")
    price_str = format_price(exit_price, pair) if exit_price is not None else "немає котирування"
    if exit_price is None:
        return f"🏁 <b>{icon} {html.escape(str(result))}</b> · Вихід: {price_str} · пункти: —"

    pt_mult = 1000.0 if _is_jpy_pair(pair, exit_price) else 100000.0
    if entry_price is not None:
        raw_diff = float(exit_price) - float(entry_price)
        if str(signal_type or "").upper() == "PUT":
            raw_diff = -raw_diff
        elif str(signal_type or "").upper() != "CALL" and pips is not None and float(pips) != 0 and (raw_diff > 0) != (float(pips) > 0):
            raw_diff = -raw_diff
        pts = raw_diff * pt_mult
    else:
        pts = float(pips or 0.0)

    pts_str = f"{pts:+.1f}" if abs(pts - round(pts)) >= 0.05 else f"{round(pts):+d}"
    return f"🏁 <b>{icon} {html.escape(str(result))}</b> · Вихід: {price_str} · пункти: <b>{pts_str} пт</b> ({pts / 10.0:+.1f} піпс)"


def stats_text(rows, period, auto_disabled_global=None, payout: float = PAYOUT, wr_threshold: float = AUTO_DISABLE_WR_THRESHOLD):
    disabled_set = set(auto_disabled_global or ())
    decisive = [r for r in rows if r.get("status") == "CLOSED" and r.get("result") in ("WIN", "LOSS")]
    total = len(decisive)
    wins = sum(r["result"] == "WIN" for r in decisive)
    losses = total - wins
    wr_pct = (100.0 * wins / total) if total else 0.0
    ev_pct = ((wins / total) * float(payout) - (1.0 - wins / total)) * 100.0 if total else 0.0
    be_pct = break_even_pct(payout)
    ev_line = f"EV на ставку: <b>{ev_pct:+.1f}%</b> (орієнтир BE {be_pct:.1f}%)\n" if total else ""

    lines = [f"{ev_line}📊 <b>Статистика · {PERIODS[period]}</b>"]
    if not total:
        lines.append("⚪ <b>Загалом:</b> немає завершених угод\nУгод за цей період немає.")
        return "\n".join(lines)

    lines.append(f"{wr_badge(wins, total, payout, wr_threshold)} <b>Загалом:</b> <b>{wr_pct:.1f}%</b> ({wins}✅ / {losses}❌ · {total} угод)")
    lines.append(f"<i>Поріг авто-вимкнення: &lt;{float(wr_threshold) * 100:.0f}% WR</i>")
    lines.append("\n<b>📌 По стратегіях</b>")
    for cat_key, cat_title in STRATEGY_CATEGORIES.items():
        cat_items = []
        for s_key, meta in STRATEGIES_META.items():
            if meta["category"] != cat_key:
                continue
            sub = [r for r in decisive if r.get("strategy") == s_key]
            if not sub:
                continue
            sw = sum(r["result"] == "WIN" for r in sub)
            cat_items.append((sw / len(sub), len(sub), sw, s_key, meta["title"]))
        if not cat_items:
            continue
        cat_items.sort(reverse=True)
        lines.append(f"<i>{html.escape(cat_title)}</i>")
        for wr, sn, sw, s_key, title in cat_items:
            tag = " ⛔" if s_key in disabled_set else ""
            lines.append(f"  {wr_badge(sw, sn, payout, wr_threshold)} {html.escape(title)} — <b>{wr * 100:.1f}%</b> ({sw}✅/{sn - sw}❌){tag}")

    pair_groups = {}
    for r in decisive:
        pair_groups.setdefault(format_pair_name(r.get("ticker")), []).append(r)
    ranked_pairs = sorted(
        ((sum(x["result"] == "WIN" for x in grp) / len(grp), sum(x["result"] == "WIN" for x in grp), len(grp), p) for p, grp in pair_groups.items()),
        reverse=True,
    )
    if len(ranked_pairs) <= 8:
        lines.append("\n<b>💱 По валютних парах</b>")
        for wr, pw, pn, p in ranked_pairs:
            lines.append(f"  {wr_badge(pw, pn, payout, wr_threshold)} <b>{html.escape(p)}</b> — <b>{wr * 100:.1f}%</b> ({pw}✅/{pn - pw}❌)")
    else:
        lines.append("\n<b>🏆 Топ-5 пар</b>")
        for wr, pw, pn, p in ranked_pairs[:5]:
            lines.append(f"  {wr_badge(pw, pn, payout, wr_threshold)} <b>{html.escape(p)}</b> — <b>{wr * 100:.1f}%</b> ({pw}✅/{pn - pw}❌)")
        lines.append("\n<b>⚠️ Низ-5 пар</b>")
        for wr, pw, pn, p in ranked_pairs[-5:]:
            lines.append(f"  {wr_badge(pw, pn, payout, wr_threshold)} <b>{html.escape(p)}</b> — <b>{wr * 100:.1f}%</b> ({pw}✅/{pn - pw}❌)")
    return "\n".join(lines)


def strategy_ranks_text(wr_summary: dict, page: int = 0, per_page: int = 20, payout: float = PAYOUT, wr_threshold: float = AUTO_DISABLE_WR_THRESHOLD) -> tuple[str, int]:
    items = []
    for sk, meta in STRATEGIES_META.items():
        d = wr_summary.get(sk) or {}
        tot = int(d.get("total") or 0)
        wr = float(d["wr"]) if d.get("wr") is not None else -1.0
        items.append((wr, tot, sk, meta))
    items.sort(key=lambda x: (x[0] >= 0, x[0], x[1]), reverse=True)
    total_pages = max(1, (len(items) + per_page - 1) // per_page)
    page = max(0, min(page, total_pages - 1))
    chunk = items[page * per_page : (page + 1) * per_page]

    lines = [f"📊 <b>Рейтинг усіх {len(items)} стратегій (стор. {page + 1}/{total_pages})</b>"]
    for wr, tot, sk, meta in chunk:
        if wr < 0:
            lines.append(f"⚪ {html.escape(meta['title'])} (<code>{html.escape(sk)}</code>) — <i>немає даних</i>")
        else:
            w_cnt = round(wr * tot / 100.0)
            ico = wr_badge(w_cnt, tot, payout, wr_threshold)
            src = "Live" if (wr_summary.get(sk) or {}).get("source") == "LIVE" else "BT"
            lines.append(f"{ico} <b>{wr:.1f}%</b> ({tot} угод, {src}) · {html.escape(meta['title'])}")
    return "\n".join(lines), total_pages


def stats_matrix_text(live_rows, bt_rows, payout: float = PAYOUT, wr_threshold: float = AUTO_DISABLE_WR_THRESHOLD) -> str:
    live_list = live_rows if isinstance(live_rows, (list, tuple)) else []
    bt_list = bt_rows if isinstance(bt_rows, (list, tuple)) else []
    by_pair = {}
    for r in live_list:
        by_pair.setdefault(format_pair_name(r.get("ticker")), {}).setdefault(r.get("strategy") or "?", {})["live"] = (int(r.get("wins") or 0), int(r.get("total") or 0))
    for r in bt_list:
        by_pair.setdefault(format_pair_name(r.get("pair_name") or r.get("pair")), {}).setdefault(r.get("strategy_key") or r.get("strategy") or "?", {})["bt"] = (int(r.get("wins") or 0), int(r.get("total") or 0))
    if not by_pair:
        return "📋 <b>Матриця Пара × Стратегія</b>\nПоки що немає статистики живих угод або бектесту."

    lines = ["📋 <b>Матриця Пара × Стратегія (Живі | Бектест)</b>"]
    for pair in sorted(by_pair):
        lines.append(f"\n💱 <b>{html.escape(pair)}</b>")
        items = sorted(
            (((lw / lt if lt else (bw / bt if bt else 0.0)), sk, lw, lt, bw, bt) for sk, d in by_pair[pair].items() for lw, lt in [d.get("live", (0, 0))] for bw, bt in [d.get("bt", (0, 0))]),
            reverse=True,
        )
        for _, s_key, lw, lt, bw, bt in items[:15]:
            parts = []
            if lt:
                parts.append(f"Live {wr_badge(lw, lt, payout, wr_threshold)} {lw / lt * 100:.1f}% ({lw}/{lt})")
            if bt:
                parts.append(f"BT {wr_badge(bw, bt, payout, wr_threshold)} {bw / bt * 100:.1f}% ({bw}/{bt})")
            lines.append(f"  • <code>{html.escape(s_key)}</code>: " + " | ".join(parts))
    return "\n".join(lines)


def auto_disabled_text(items: list, wr_threshold: float = AUTO_DISABLE_WR_THRESHOLD) -> str:
    pct = float(wr_threshold) * 100.0
    if not isinstance(items, (list, tuple)) or not items:
        return f"🛡 <b>Авто-вимкнення (&lt;{pct:.0f}% WR)</b>\n✅ Жодна стратегія зараз не заблокована."
    lines = [f"🚫 <b>Авто-вимкнені стратегії (&lt;{pct:.0f}% WR)</b>", "Натисніть на кнопку нижче, щоб вручну ввімкнути стратегію знову:"]
    for it in items[:30]:
        scope = "Глобально" if it["scope_type"] == "GLOBAL" else format_pair_name(it["pair_name"])
        wr = float(it.get("win_rate") or 0.0) * 100.0
        lines.append(f"⛔ <b>{html.escape(scope)}</b> · <code>{html.escape(it['strategy_key'])}</code> — {wr:.1f}% ({it['wins']}/{it['total']}, {html.escape(it.get('source') or '')})")
    return "\n".join(lines)


def active_text(rows, now, live_prices: dict | None = None):
    lines = ["⏳ <b>Активні угоди</b>"]
    if live_prices is not None:
        lines[0] += f" <i>(оновлено {utc_datetime(now):%H:%M:%S} UTC)</i>"
    for r in rows:
        pair = format_pair_name(r.get("ticker"))
        expiry = r.get("expires_at") or utc_datetime(r["created_at"]) + timedelta(minutes=r["expiration_mins"])
        seconds = max(0, int((utc_datetime(expiry) - utc_datetime(now)).total_seconds()))
        status_line = f"{seconds // 60}:{seconds % 60:02d} до експірації" if seconds else "очікуємо результат"
        entry = float(r["entry_price"]) if r.get("entry_price") is not None else None
        live_str = ""
        if live_prices and r.get("ticker") in live_prices and live_prices[r["ticker"]] and entry:
            lp = float(live_prices[r["ticker"]])
            move = lp - entry if r.get("signal_type") == "CALL" else entry - lp
            pts = move * (1000.0 if _is_jpy_pair(pair, lp) else 100000.0)
            ico = "🟢 +" if pts > 0 else ("🔴 " if pts < 0 else "⚪ ")
            live_str = f"\n  📍 Зараз: {format_price(lp, pair)} · {ico}{round(pts)} пт"
        lines.append(f"#{r['id']} {html.escape(pair)} · ⏱ {r['expiration_mins']} хв\n  {html.escape(r['signal_type'])} · {status_line}{live_str}")
    if not rows:
        lines.append("Відкритих угод немає.")
    return "\n".join(lines)


def history_text(rows):
    lines = ["📜 <b>Історія · останні 15</b>"]
    for r in rows:
        pair = format_pair_name(r.get("ticker"))
        result = "VOID" if r["status"] == "VOID" else r["result"]
        lines.append(
            f"#{r['id']} {html.escape(pair)} · {html.escape(r.get('signal_type') or '')} ({r.get('expiration_mins') or '?'} хв)\n"
            + settlement_text(result, float(r["exit_price"]) if r.get("exit_price") is not None else None, r.get("pips") or 0,
                              pair=pair, entry_price=float(r["entry_price"]) if r.get("entry_price") is not None else None, signal_type=r.get("signal_type"))
        )
    return "\n".join(lines) if rows else lines[0] + "\nЗавершених угод немає."


def _human_strat_name(sk: str) -> str:
    return (STRATEGIES_META.get(sk) or {}).get("title") or sk


def _dir_label_ua(sig: str) -> str:
    return "🟢 ВГОРУ (CALL ↑)" if str(sig).upper() == "CALL" else "🔴 ВНИЗ (PUT ↓)"


def pair_radar_text(diag: dict, news_status: tuple[bool, str], upcoming_news: list, live_rows: list, bt_rows: list, live_price: float | None = None, payout: float = PAYOUT, wr_threshold: float = AUTO_DISABLE_WR_THRESHOLD, sr_plan: dict | None = None, signal_preview: dict | None = None, feed_tag: str | None = None, tz_name: str = "Europe/Kyiv", approved_strats: list | None = None, best_exp_min: dict | None = None) -> str:
    pair = diag["pair"]
    price = live_price or diag.get("price")
    p_str = format_price(price, pair) if price else "—"
    chop_v = diag.get("chop") or 50.0
    adx_v = diag.get("adx") or 20.0
    vr_v = diag.get("vol_ratio") or 1.0
    rsi_v = diag.get("rsi14")
    regime_desc = "Коридор (ціна ходить між межами)" if chop_v >= 48 else ("Сильний тренд" if adx_v >= 25 else "Помірний рух за трендом")
    vol_desc = "спокійний темп" if vr_v < 0.45 else ("активний різкий ринок" if vr_v > 1.8 else "нормальна активність")
    rsi_note = ""
    if rsi_v is not None:
        if rsi_v >= 70:
            rsi_note = " · перекуплена (високо)"
        elif rsi_v <= 30:
            rsi_note = " · перепродана (низько)"
    news_bad, news_reason = news_status
    news_line = f"⛔ {html.escape(news_reason)}" if news_bad else "🟢 Спокійно"
    sess_raw = diag.get("session", "Other")
    sess_disp = SESSION_LABELS.get(sess_raw, sess_raw)

    readiness = (sr_plan or {}).get("readiness", "WAIT")
    rec_dir = (sr_plan or {}).get("recommended_direction", "WAIT")
    rec_price = (sr_plan or {}).get("recommended_price")
    rec_exp = (sr_plan or {}).get("recommended_exp", 10)

    if news_bad:
        light = "🔴 КАРАНТИН НОВИН"
        action_line = "👉 <b>Дія:</b> Не заходимо — зараз виходять важливі новини."
    elif readiness == "GO" and rec_dir in ("CALL", "PUT") and rec_price is not None:
        light = "🟢 ГОТОВА ДО ВХОДУ"
        action_line = f"👉 <b>Дія:</b> Вхід <b>{_dir_label_ua(rec_dir)}</b> біля <b>{format_price(rec_price, pair)}</b> · Експірація <b>{rec_exp} хв</b>"
    elif readiness == "NEAR" and rec_dir in ("CALL", "PUT") and rec_price is not None:
        light = "🟡 ПІДХІД ДО РІВНЯ"
        action_line = f"👉 <b>Дія:</b> Готуємось <b>{_dir_label_ua(rec_dir)}</b> — чекаємо ціну біля <b>{format_price(rec_price, pair)}</b>"
    else:
        light = "⚪ ОЧІКУВАННЯ (середина)"
        action_line = "👉 <b>Дія:</b> Зараз чекаємо — хорошої точки входу ще немає."

    feed_part = f" ({html.escape(feed_tag)})" if feed_tag else ""
    lines = [
        f"🔍 <b>Радар {html.escape(pair)}</b> · {light}",
        action_line,
        f"💲 Ціна: <b>{p_str}</b>{feed_part} · Сесія: <b>{html.escape(sess_disp)}</b>",
        f"🧭 <b>Ринок:</b> {regime_desc}, {vol_desc}{rsi_note} · Новини: {news_line}",
        f"   <i>Старший напрямок: 15 хв {diag.get('trend_15m', '—')} | 1 год {diag.get('trend_60m', '—')}</i>",
        f"⚙️ Стратегій у роботі: <b>{diag['checked']}</b> (глоб.вимк: {diag['off_global']}, пара: {diag['off_pair']}, пауза: {diag.get('muted', 0)}, сесія: {diag.get('off_session', 0)})",
    ]
    if sr_plan and sr_plan.get("ok"):
        def _lvl_str(item):
            if not item:
                return "—"
            tags = ",".join(item.get("tags", [])[:2])
            return f"<b>{format_price(item['price'], pair)}</b> ({html.escape(tags)} · x{item['touches']})"
        lines.append("\n📐 <b>Рівні підтримки та опору (S/R):</b>")
        lines.append(f"  🔹 Локальні (M5/M15): Підтр. {_lvl_str(sr_plan.get('local_support'))} | Опір {_lvl_str(sr_plan.get('local_resistance'))}")
        lines.append(f"  🔸 Глобальні (H1/PDH): Підтр. {_lvl_str(sr_plan.get('global_support'))} | Опір {_lvl_str(sr_plan.get('global_resistance'))}")
        pos_pct = sr_plan.get("channel_pos_pct")
        room_atr = sr_plan.get("room_atr")
        if pos_pct is not None:
            slots = 10
            idx = max(0, min(slots - 1, int(round(pos_pct / 100.0 * (slots - 1)))))
            gauge = "━" * idx + "●" + "━" * (slots - 1 - idx)
            room_lbl = (sr_plan or {}).get("room_label", "")
            room_txt = f" · Вільно: <b>{room_atr:.1f} ATR</b> ({room_lbl})" if room_atr is not None else ""
            lines.append(f"  📏 Канал: Підтр. [{gauge}] Опір (<b>{pos_pct:.0f}%</b>){room_txt}")
        scope_ua = "Глобальний рівень" if sr_plan.get("recommended_scope") == "GLOBAL" else "Локальний рівень"
        if rec_dir in ("CALL", "PUT") and rec_price is not None:
            lines.append(f"🎯 <b>Торговий план ({scope_ua}):</b> {_dir_label_ua(rec_dir)}\n  📍 Орієнтир входу: <b>{format_price(rec_price, pair)}</b>\n  ⏳ <b>ЕКСПІРАЦІЯ: {rec_exp} ХВ</b>\n  <i>{html.escape(sr_plan.get('setup_desc', ''))}</i>")
        else:
            lines.append(f"⏳ <b>Сценарій:</b> {html.escape(sr_plan.get('setup_desc', 'Очікування підходу до рівня'))}")
            if sr_plan.get("call_target"):
                ct = sr_plan["call_target"]
                lines.append(f"  🟢 ВГОРУ (CALL ↑) від <b>{format_price(ct['price'], pair)}</b> · Експ. <b>{ct['exp']} ХВ</b>")
            if sr_plan.get("put_target"):
                pt = sr_plan["put_target"]
                lines.append(f"  🔴 ВНИЗ (PUT ↓) від <b>{format_price(pt['price'], pair)}</b> · Експ. <b>{pt['exp']} ХВ</b>")

    app_set = set(approved_strats or [])
    bexp_map = best_exp_min or {}
    def _fmt_radar_s(s):
        mark = "⭐ " if s in app_set else ""
        ex = bexp_map.get(f"{pair}|{s}")
        ex_s = f" ({int(ex)}хв)" if ex else ""
        return f"{mark}{html.escape(_human_strat_name(s))}{ex_s}"
    if signal_preview:
        cs = signal_preview.get("call_strats") or []
        ps = signal_preview.get("put_strats") or []
        nn = signal_preview.get("near_notes") or []
        if cs or ps or nn:
            lines.append("\n📡 <b>Хто підтверджує зараз:</b>")
            if cs:
                cs_names = ", ".join(_fmt_radar_s(s) for s in cs[:4])
                lines.append(f"  🟢 За ВГОРУ (CALL ↑) ({len(cs)}): {cs_names}")
            if ps:
                ps_names = ", ".join(_fmt_radar_s(s) for s in ps[:4])
                lines.append(f"  🔴 За ВНИЗ (PUT ↓) ({len(ps)}): {ps_names}")
            if nn:
                lines.append(f"  ⚡ Зона: {html.escape(' · '.join(nn))}")
        else:
            lines.append("\n📡 <b>Хто підтверджує зараз:</b> індикатори ще чекають точку входу.")
    if app_set:
        app_show = ", ".join(_fmt_radar_s(s) for s in list(approved_strats)[:8])
        extra = f" +{len(app_set) - 8}" if len(app_set) > 8 else ""
        lines.append(f"\n🎯 <b>Пройшли відбір по {html.escape(pair)} ({len(app_set)}):</b> {app_show}{extra}")

    if upcoming_news:
        tz_label, tz_obj = get_tz_info(tz_name)
        lines.append(f"\n<b>🗓 Найближчі події (High · {html.escape(tz_label)}):</b>")
        for ev in upcoming_news[:3]:
            ev_local = utc_datetime(ev["dt"]).astimezone(tz_obj)
            lines.append(f"  • {ev_local:%H:%M} {html.escape(tz_label)} ({ev['country']}): {html.escape(ev['title'])}")
    if live_rows:
        lw, lt = sum(int(r.get("wins") or 0) for r in live_rows), sum(int(r.get("total") or 0) for r in live_rows)
        if lt:
            lines.append(f"\n📈 <b>Жива статистика пари:</b> {wr_badge(lw, lt, payout, wr_threshold)} {lw / lt * 100:.1f}% ({lw}✅/{lt - lw}❌)")
    if bt_rows:
        top_bt = sorted(
            bt_rows,
            key=lambda r: (int(r.get("total") or 0) >= 10, float(r.get("win_rate") or 0.0), int(r.get("total") or 0)),
            reverse=True,
        )[:5]
        lines.append("\n<b>🧪 Топ стратегій за бектестом:</b>")
        for r in top_bt:
            bw, bt = int(r.get("wins") or 0), int(r.get("total") or 0)
            if bt:
                sname = _human_strat_name(r["strategy_key"])
                lines.append(f"  {wr_badge(bw, bt, payout, wr_threshold)} {html.escape(sname)} — {bw / bt * 100:.1f}% ({bw}/{bt})")
    return "\n".join(lines)


def strategy_stat_text(strategy_key: str, live_rows: list, bt_rows: list, payout: float = PAYOUT) -> str:
    lw, lt = sum(int(r.get("wins") or 0) for r in live_rows), sum(int(r.get("total") or 0) for r in live_rows)
    bw, bt = sum(int(r.get("wins") or 0) for r in bt_rows), sum(int(r.get("total") or 0) for r in bt_rows)
    be = break_even_pct(payout)
    l_str = f"{lw / lt * 100:.1f}% ({lw}/{lt})" if lt else "немає даних"
    b_str = f"{bw / bt * 100:.1f}% ({bw}/{bt})" if bt else "немає даних"
    return f"📊 Статистика стратегії\nLive: {l_str}\nBT: {b_str}"


def radar_screener_text(items: list[dict]) -> str:
    go_items = [it for it in (items or []) if it.get("readiness") == "GO"]
    if not go_items:
        return "🔥 <b>Скринер пар · Активні сетапи</b>\nЗараз немає зелених (🟢 GO) ситуацій — сірі та слабкі відфільтровані."
    lines = ["🔥 <b>Скринер пар · Тільки активні (🟢 GO)</b>"]
    for idx, it in enumerate(go_items[:8], 1):
        ico = "🟢"
        dir_s = (" → <b>ВГОРУ (CALL ↑)</b>" if it.get("dir") == "CALL" else (" → <b>ВНИЗ (PUT ↓)</b>" if it.get("dir") == "PUT" else ""))
        exp_s = f" · ~{int(it['exp'])} хв" if it.get("exp") else ""
        pts = it.get("dist_pts")
        if pts is not None:
            dist_s = f" · до рівня ~{pts:.0f} пт"
        elif it.get("dist_atr") is not None:
            dist_s = f" · {it['dist_atr']:.2f} ATR"
        else:
            dist_s = ""
        mkt = "Коридор" if it.get("chop", 50) >= 48 else "Тренд"
        votes_s = f" · 📡 {it['votes']}" if it.get("votes") else ""
        app_cnt = int(it.get("approved_cnt") or 0)
        app_s = f" · 🎯 {app_cnt}" if app_cnt else ""
        hits = it.get("approved_hits") or []
        hits_line = f"\n   ⭐ Відібрані зараз: {html.escape(', '.join(_human_strat_name(s) for s in hits[:4]))}" if hits else ""
        if not hits_line and it.get("approved_top"):
            hits_line = f"\n   🎯 ТОП відбору: {html.escape(', '.join(_human_strat_name(s) for s in it['approved_top'][:3]))}"
        lines.append(
            f"{idx}. {ico} <b>{html.escape(it['pair'])}</b>{dir_s}{exp_s}{dist_s} ({mkt}){votes_s}{app_s}\n"
            f"   <i>{html.escape(it['desc'])}</i>{hits_line}"
        )
    return "\n".join(lines)


def time_stats_text(time_stats: dict, payout: float = PAYOUT, wr_threshold: float = AUTO_DISABLE_WR_THRESHOLD) -> str:
    hours = (time_stats or {}).get("hours") or []
    if not hours:
        return "🕒 <b>Статистика по годинах (UTC)</b>\nПоки що немає закритих угод."
    agg = {}
    for r in hours:
        h = int(r["trade_hour"])
        w, t = agg.get(h, (0, 0))
        agg[h] = (w + int(r["wins"]), t + int(r["total"]))
    lines = ["🕒 <b>Статистика по годинах (UTC)</b>"]
    for h in sorted(agg):
        w, t = agg[h]
        if t <= 0:
            continue
        wr = w / t * 100.0
        lines.append(f"  {wr_badge(w, t, payout, wr_threshold)} <b>{h:02d}:00–{h:02d}:59 UTC</b> — <b>{wr:.1f}%</b> ({w}✅/{t - w}❌ · {t})")
    return "\n".join(lines)


def preset_stats_text(data: dict) -> str:
    """Форматований звіт статистики по 3 розширених профілях + custom та FIX vs DYN."""
    labels = {
        "conservative": "🛡 Консерв.",
        "balanced": "⚖️ Збаланс.",
        "active": "⚡ Активний",
        "custom": "🔧 Ручний (custom)",
        "legacy": "📦 Старі (до V27.3)",
    }
    def _fmt_bucket(title_line: str, b: dict) -> str:
        w, l, n = int(b.get("wins", 0)), int(b.get("losses", 0)), int(b.get("neutral", 0))
        dec = w + l
        wr = (w / dec * 100.0) if dec else 0.0
        ml = int(b.get("micro_loss", 0))
        mls = int(b.get("max_ls", 0))
        warn = " · <i>мала вибірка</i>" if dec < 30 else ""
        ml_pct = f" ({ml}/{l})" if l else ""
        return (
            f"<b>{html.escape(title_line)}</b>\n"
            f"  {w}W / {l}L / {n}N · <b>{wr:.1f}% WR</b>{warn}\n"
            f"  Макс. серія мінусів: <b>{mls}</b> · мікро-мінуси ≤2п: <b>{ml}</b>{ml_pct}"
        )

    lines = ["📊 <b>Статистика за режимами</b>"]
    presets = (data or {}).get("presets") or {}
    if not presets:
        lines.append("\nПоки немає закритих угод для порівняння.")
    else:
        for k in ("conservative", "balanced", "active", "custom", "legacy"):
            if k in presets:
                lines.append("\n" + _fmt_bucket(labels.get(k, k), presets[k]))

    exp_modes = (data or {}).get("exp_modes") or {}
    if exp_modes:
        lines.append("\n⏱ <b>Порівняння експірації (лайв):</b>")
        for ek in ("DYN", "FIX", "UNKNOWN"):
            if ek in exp_modes:
                elbl = {"DYN": "Динамічна (DYN)", "FIX": "Фіксована (FIX)", "UNKNOWN": "Не вказано"}.get(ek, ek)
                lines.append(_fmt_bucket(elbl, exp_modes[ek]))
    return "\n".join(lines)
