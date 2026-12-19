# -*- coding: utf-8 -*-
"""
Thread-safe PNG chart generator for Racio_1bot:
1. Signal / Radar / Screener mini-chart (candles + S/R levels + entry arrow).
2. Trading Journal PnL curve (daily / cycle / all-time equity & per-trade bars).
"""
import io
import logging
from typing import Optional

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch, Rectangle

logger = logging.getLogger(__name__)

_BG = "#0D1117"
_PANEL = "#161B22"
_GRID = "#21262D"
_TEXT = "#E6EDF3"
_MUTED = "#8B949E"
_BULL = "#26A69A"
_BEAR = "#EF5350"
_SUP = "#2EA043"
_RES = "#F85149"
_EMA_FAST = "#58A6FF"
_EMA_SLOW = "#D29922"


def render_signal_chart(
    pair_name: str,
    df: pd.DataFrame,
    direction: Optional[str] = None,
    entry_price: Optional[float] = None,
    sr_plan: Optional[dict] = None,
    tf_label: str = "5M",
    subtitle: str = "",
    max_bars: int = 48,
    poc_price: Optional[float] = None,
    tf_lights: Optional[dict] = None,
    channel: Optional[dict] = None,
) -> Optional[io.BytesIO]:
    """Render a clean dark candlestick PNG chart with S/R zones and optional entry arrow."""
    if df is None or df.empty:
        return None
    try:
        sub = df.tail(max_bars).copy()
        for col in ("open", "high", "low", "close"):
            if col not in sub.columns:
                return None
        o = sub["open"].astype(float).to_numpy()
        h = sub["high"].astype(float).to_numpy()
        l = sub["low"].astype(float).to_numpy()
        c = sub["close"].astype(float).to_numpy()
        n = len(c)
        if n < 5:
            return None

        ema9 = pd.Series(c).ewm(span=9, adjust=False).mean().to_numpy()
        ema21 = pd.Series(c).ewm(span=21, adjust=False).mean().to_numpy()

        fig = Figure(figsize=(7.2, 4.0), dpi=150, facecolor=_BG)
        FigureCanvas(fig)
        ax = fig.add_subplot(111, facecolor=_PANEL)

        # Grid & spines
        ax.grid(True, color=_GRID, linestyle="-", linewidth=0.6, alpha=0.8)
        for spine in ax.spines.values():
            spine.set_color(_GRID)
        ax.tick_params(colors=_MUTED, labelsize=8)

        # Candlesticks
        x = np.arange(n)
        width = 0.62
        for i in range(n):
            color = _BULL if c[i] >= o[i] else _BEAR
            ax.plot([x[i], x[i]], [l[i], h[i]], color=color, linewidth=1.0, zorder=2)
            body_low = min(o[i], c[i])
            body_h = max(abs(c[i] - o[i]), (h.max() - l.min()) * 0.004)
            rect = Rectangle(
                (x[i] - width / 2, body_low),
                width,
                body_h,
                facecolor=color,
                edgecolor=color,
                linewidth=0.6,
                zorder=3,
            )
            ax.add_patch(rect)

        # EMAs
        ax.plot(x, ema9, color=_EMA_FAST, linewidth=1.0, alpha=0.85, label="EMA9", zorder=4)
        ax.plot(x, ema21, color=_EMA_SLOW, linewidth=1.0, alpha=0.85, label="EMA21", zorder=4)

        y_min = float(l.min())
        y_max = float(h.max())
        y_span = max(y_max - y_min, 1e-6)

        # S/R levels
        if isinstance(sr_plan, dict) and sr_plan.get("ok"):
            for key, col, lbl in (
                ("local_support", _SUP, "S loc"),
                ("global_support", _SUP, "S glob"),
                ("local_resistance", _RES, "R loc"),
                ("global_resistance", _RES, "R glob"),
            ):
                lvl = sr_plan.get(key)
                if isinstance(lvl, dict) and lvl.get("price"):
                    p = float(lvl["price"])
                    if (y_min - 0.6 * y_span) <= p <= (y_max + 0.6 * y_span):
                        ls = "--" if "loc" in key else "-"
                        lw = 1.1 if "loc" in key else 1.5
                        ax.axhline(p, color=col, linestyle=ls, linewidth=lw, alpha=0.75, zorder=1)
                        ax.text(
                            0.5,
                            p,
                            f" {lbl} {p:.5f}" if p < 20 else f" {lbl} {p:.3f}",
                            color=col,
                            fontsize=7,
                            va="bottom" if "R" in lbl else "top",
                            alpha=0.9,
                        )
                        y_min = min(y_min, p)
                        y_max = max(y_max, p)

        # Entry price & arrow
        ref = float(entry_price) if entry_price else float(c[-1])
        sig = str(direction or "").upper()
        if sig in ("CALL", "PUT"):
            sig_col = _BULL if sig == "CALL" else _BEAR
            ax.axhline(ref, color=sig_col, linestyle=":", linewidth=1.2, alpha=0.9, zorder=5)
            marker = "^" if sig == "CALL" else "v"
            offset = -0.08 * y_span if sig == "CALL" else 0.08 * y_span
            ax.scatter([n - 1], [ref + offset], color=sig_col, marker=marker, s=110, zorder=6, edgecolors=_TEXT, linewidths=0.7)
            price_str = f"{ref:.5f}" if ref < 20 else f"{ref:.3f}"
            ax.text(
                n - 1,
                ref + offset * 1.9,
                f" {sig} @ {price_str}",
                color=sig_col,
                fontsize=8.5,
                fontweight="bold",
                ha="right",
                va="center",
            )

        pad = max(y_max - y_min, y_span) * 0.14
        ax.set_ylim(y_min - pad, y_max + pad)
        ax.set_xlim(-1, n + 1.5)
        ax.yaxis.tick_right()

        # X ticks (timestamps if DatetimeIndex)
        tick_idx = np.linspace(0, n - 1, min(6, n), dtype=int)
        if hasattr(sub.index, "strftime"):
            tick_lbls = [sub.index[i].strftime("%H:%M") for i in tick_idx]
        else:
            tick_lbls = [str(i) for i in tick_idx]
        ax.set_xticks(tick_idx)
        ax.set_xticklabels(tick_lbls)

        # V20: Volume Profile POC dashed line
        if poc_price is not None and np.isfinite(poc_price):
            ax.axhline(float(poc_price), color="#F59E0B", linestyle=":", linewidth=1.2, alpha=0.85, zorder=2)
            ax.text(n - 0.6, float(poc_price), " POC", color="#F59E0B", fontsize=7.2, va="center", ha="left", fontweight="bold")

        # V20: Linear regression channel overlay
        if isinstance(channel, dict) and channel.get("upper_start") is not None:
            cw = min(int(channel.get("window", n)), n)
            x0, x1 = n - cw, n - 1
            ax.plot([x0, x1], [float(channel["upper_start"]), float(channel["upper"])], color="#58A6FF", linestyle="--", linewidth=1.1, alpha=0.75, zorder=2)
            ax.plot([x0, x1], [float(channel["lower_start"]), float(channel["lower"])], color="#58A6FF", linestyle="--", linewidth=1.1, alpha=0.75, zorder=2)

        # V20: Compact TF traffic-light strip at top-left
        if isinstance(tf_lights, dict) and tf_lights:
            parts = []
            for tk, tv in tf_lights.items():
                sym = "▲" if tv > 0 else ("▼" if tv < 0 else "▪")
                parts.append(f"{tk}:{sym}")
            ax.text(
                0.015, 0.96, "TF  " + "  ".join(parts),
                transform=ax.transAxes, color="#C9D1D9", fontsize=7.6,
                va="top", ha="left", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#161B22", edgecolor="#30363D", alpha=0.88),
                zorder=5,
            )

        title = f"{pair_name} · {tf_label}"
        if sig in ("CALL", "PUT"):
            title += f" · {sig}"
        if subtitle:
            title += f" | {subtitle}"
        ax.set_title(title, color=_TEXT, fontsize=10.5, fontweight="bold", loc="left", pad=8)

        fig.tight_layout(pad=0.8)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor=_BG, dpi=150)
        buf.seek(0)
        buf.name = f"{pair_name.replace('/', '_')}_{tf_label}.png"
        return buf
    except Exception as e:
        logger.warning(f"render_signal_chart error for {pair_name}: {e}")
        return None


def render_journal_chart(
    trades: list[dict],
    title: str = "Щоденник трейдера · Крива балансу",
    deposit_start: Optional[float] = None,
    currency: str = "$",
) -> Optional[io.BytesIO]:
    """Render cumulative PnL equity curve (and % if deposit_start > 0) + per-trade bars."""
    if not trades:
        return None
    try:
        ordered = sorted(trades, key=lambda t: str(t.get("open_time") or ""))
        profits = np.array([float(t.get("profit") or 0.0) for t in ordered], dtype=float)
        n = len(profits)
        if n == 0:
            return None

        cum = np.cumsum(profits)
        use_pct = deposit_start is not None and float(deposit_start) > 0
        dep = float(deposit_start) if use_pct else 0.0
        y_vals = (cum / dep * 100.0) if use_pct else cum
        y_unit = "%" if use_pct else currency

        wins = int(np.sum(profits > 0))
        losses = int(np.sum(profits < 0))
        decided = wins + losses
        wr = (wins / decided * 100.0) if decided else 0.0
        net = float(cum[-1])

        fig = Figure(figsize=(7.6, 4.4), dpi=150, facecolor=_BG)
        FigureCanvas(fig)
        gs = fig.add_gridspec(2, 1, height_ratios=[3, 1], hspace=0.18)

        ax1 = fig.add_subplot(gs[0], facecolor=_PANEL)
        ax2 = fig.add_subplot(gs[1], facecolor=_PANEL, sharex=ax1)

        x = np.arange(1, n + 1)
        curve_col = _BULL if net >= 0 else _BEAR
        ax1.axhline(0.0, color=_MUTED, linestyle="--", linewidth=0.8, alpha=0.6)
        ax1.plot(x, y_vals, color=curve_col, linewidth=2.0, zorder=3)
        ax1.fill_between(x, 0.0, y_vals, where=(y_vals >= 0), color=_BULL, alpha=0.16, interpolate=True)
        ax1.fill_between(x, 0.0, y_vals, where=(y_vals < 0), color=_BEAR, alpha=0.16, interpolate=True)

        ax1.grid(True, color=_GRID, linewidth=0.6, alpha=0.8)
        for sp in ax1.spines.values():
            sp.set_color(_GRID)
        ax1.tick_params(colors=_MUTED, labelsize=8)
        ax1.tick_params(axis="x", labelbottom=False)

        net_str = f"{net:+.2f} {currency}"
        pct_str = f" ({net / dep * 100:+.2f}%)" if use_pct else ""
        header = f"{title} | {wins}W/{losses}L ({wr:.1f}%) | {net_str}{pct_str}"
        ax1.set_title(header, color=_TEXT, fontsize=9.8, fontweight="bold", loc="left", pad=8)
        ax1.set_ylabel(f"PnL ({y_unit})", color=_MUTED, fontsize=8)

        bar_cols = [_BULL if p > 0 else (_BEAR if p < 0 else _MUTED) for p in profits]
        ax2.axhline(0.0, color=_GRID, linewidth=0.7)
        ax2.bar(x, profits, color=bar_cols, width=0.72, alpha=0.9)
        ax2.grid(True, color=_GRID, linewidth=0.5, alpha=0.6)
        for sp in ax2.spines.values():
            sp.set_color(_GRID)
        ax2.tick_params(colors=_MUTED, labelsize=7.5)
        ax2.set_xlabel(f"Угоди (1..{n})", color=_MUTED, fontsize=8)

        fig.tight_layout(pad=0.8)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor=_BG, dpi=150)
        buf.seek(0)
        buf.name = "journal_pnl.png"
        return buf
    except Exception as e:
        logger.warning(f"render_journal_chart error: {e}")
        return None


def render_journal_hourly_chart(
    hourly_stats: list[dict],
    title: str = "Щоденник · Статистика по годинах",
    currency: str = "$",
) -> Optional[io.BytesIO]:
    """Render hourly PnL bars + WinRate% line for active trading hours."""
    if not hourly_stats:
        return None
    try:
        hours = [int(h["hour"]) for h in hourly_stats]
        pnls = [float(h["net"]) for h in hourly_stats]
        wrs = [float(h["wr"]) for h in hourly_stats]
        labels = [f"{h:02d}:00" for h in hours]
        x = np.arange(len(hours))

        fig = Figure(figsize=(7.6, 4.2), dpi=150, facecolor=_BG)
        FigureCanvas(fig)
        ax1 = fig.add_subplot(111, facecolor=_PANEL)
        ax2 = ax1.twinx()

        bar_cols = [_BULL if p >= 0 else _BEAR for p in pnls]
        ax1.axhline(0.0, color=_MUTED, linestyle="--", linewidth=0.8, alpha=0.6)
        ax1.bar(x, pnls, color=bar_cols, width=0.58, alpha=0.85, zorder=2)
        ax2.plot(x, wrs, color=_EMA_FAST, marker="o", markersize=4.5, linewidth=1.8, zorder=4, label="WR %")
        ax2.axhline(55.0, color=_EMA_SLOW, linestyle=":", linewidth=1.0, alpha=0.7)

        ax1.grid(True, color=_GRID, linewidth=0.6, alpha=0.8)
        for sp in ax1.spines.values():
            sp.set_color(_GRID)
        for sp in ax2.spines.values():
            sp.set_color(_GRID)

        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, rotation=30 if len(labels) > 10 else 0, fontsize=7.5, color=_MUTED)
        ax1.tick_params(axis="y", colors=_MUTED, labelsize=8)
        ax2.tick_params(axis="y", colors=_EMA_FAST, labelsize=8)
        ax2.set_ylim(0, 105)

        ax1.set_ylabel(f"PnL ({currency})", color=_MUTED, fontsize=8)
        ax2.set_ylabel("WinRate (%)", color=_EMA_FAST, fontsize=8)
        ax1.set_title(title, color=_TEXT, fontsize=10.0, fontweight="bold", loc="left", pad=8)

        fig.tight_layout(pad=0.8)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor=_BG, dpi=150)
        buf.seek(0)
        buf.name = "journal_hourly.png"
        return buf
    except Exception as e:
        logger.warning(f"render_journal_hourly_chart error: {e}")
        return None


def _fmt_ramp_val(val: float) -> str:
    if abs(val) >= 1000:
        return f"{round(val):,}".replace(",", " ")
    if abs(val) >= 100:
        return f"{val:.0f}"
    return f"{val:.2f}"


def render_ramp_plan_png(plan: dict, currency: str = "") -> Optional[io.BytesIO]:
    """Render a dark-themed rounded-row deposit ramp-up table PNG."""
    rows = plan.get("rows") or []
    if not rows:
        return None
    try:
        from matplotlib.patches import FancyBboxPatch

        n = len(rows)
        fig_w = 5.4
        row_h = 0.44
        header_h = 1.35
        footer_h = 0.25
        fig_h = max(3.6, header_h + (n + 1) * row_h + footer_h)

        fig = Figure(figsize=(fig_w, fig_h), dpi=170, facecolor="#0B0F14")
        FigureCanvas(fig)
        ax = fig.add_axes([0, 0, 1, 1], facecolor="#0B0F14")
        ax.set_xlim(0, fig_w)
        ax.set_ylim(0, fig_h)
        ax.axis("off")

        cur = f" {currency}" if currency else ""
        # Title & subtitle
        title_y = fig_h - 0.48
        sub_y = fig_h - 0.84
        ax.text(
            fig_w / 2, title_y,
            f"ПЛАН РОЗГОНУ • {plan['days']} ДНІВ",
            color="#F0F6FC", fontsize=14, fontweight="bold", ha="center", va="center",
        )
        done_set = {int(x) for x in (plan.get("done_days") or [])}
        done_str = f"  |  Виконано: {len(done_set)}/{plan['days']}" if done_set else ""
        ax.text(
            fig_w / 2, sub_y,
            f"{_fmt_ramp_val(plan['start'])}{cur} → ~{_fmt_ramp_val(plan['end'])}{cur}  |  "
            f"Спад {plan['p_start_pct']:.1f}% → {plan['p_end_pct']:.1f}%{done_str}",
            color="#8B949E", fontsize=8.1, ha="center", va="center",
        )

        # Card outer container
        pad_x = 0.22
        card_w = fig_w - 2 * pad_x
        card_top = fig_h - header_h + 0.12
        card_h = (n + 1) * row_h + 0.08
        card_bot = card_top - card_h

        outer = FancyBboxPatch(
            (pad_x, card_bot), card_w, card_h,
            boxstyle="round,pad=0.02,rounding_size=0.14",
            facecolor="#11161D", edgecolor="#2A3441", linewidth=1.0, zorder=1,
        )
        ax.add_patch(outer)

        # Column centers
        cols_x = [
            pad_x + card_w * 0.08,   # №
            pad_x + card_w * 0.26,   # Старт
            pad_x + card_w * 0.47,   # Профіт
            pad_x + card_w * 0.69,   # Кінець
            pad_x + card_w * 0.89,   # %
        ]

        # Header row
        hdr_y = card_top - row_h * 0.55
        hdr_bg = FancyBboxPatch(
            (pad_x + 0.02, card_top - row_h - 0.02), card_w - 0.04, row_h,
            boxstyle="round,pad=0.0,rounding_size=0.12",
            facecolor="#19212C", edgecolor="none", zorder=2,
        )
        ax.add_patch(hdr_bg)
        for cx, lbl, col in zip(
            cols_x,
            ["№", "Старт", "Профіт", "Кінець", "%"],
            ["#C9D1D9", "#C9D1D9", "#3FB950", "#F0F6FC", "#58A6FF"],
        ):
            ax.text(cx, hdr_y, lbl, color=col, fontsize=8.8, fontweight="bold", ha="center", va="center", zorder=3)

        # Data rows
        for idx, r in enumerate(rows):
            ry_top = card_top - (idx + 1) * row_h - 0.02
            ry_mid = ry_top - row_h * 0.5
            is_done = int(r["day"]) in done_set
            is_last_two = idx >= n - 2
            if is_done:
                bg_col = "#112A1C"
                edge_col = "#2EA043"
                lw = 0.95
            else:
                bg_col = "#131922" if idx % 2 == 0 else "#0F141B"
                edge_col = "#388BFD" if is_last_two else "#1F2630"
                lw = 0.9 if is_last_two else 0.55

            patch = FancyBboxPatch(
                (pad_x + 0.05, ry_top - row_h + 0.05), card_w - 0.10, row_h - 0.07,
                boxstyle="round,pad=0.0,rounding_size=0.06",
                facecolor=bg_col, edgecolor=edge_col, linewidth=lw, zorder=2,
            )
            ax.add_patch(patch)

            day_lbl = f"✓ {r['day']}" if is_done else str(r["day"])
            day_col = "#3FB950" if is_done else "#8B949E"
            pct_col = "#3FB950" if is_done else "#58A6FF"
            vals = [
                (day_lbl, day_col, "bold" if is_done else "normal"),
                (_fmt_ramp_val(r["start"]), "#C9D1D9" if is_done else "#E6EDF3", "normal"),
                (f"+{_fmt_ramp_val(r['profit'])}", "#3FB950", "bold"),
                (_fmt_ramp_val(r["end"]), "#E6EDF3" if is_done else "#FFFFFF", "bold"),
                (f"{r['pct']:.1f}%", pct_col, "bold"),
            ]
            for cx, (txt, col, wt) in zip(cols_x, vals):
                ax.text(cx, ry_mid + 0.015, txt, color=col, fontsize=8.6, fontweight=wt, ha="center", va="center", zorder=3)

        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor="#0B0F14", dpi=170)
        buf.seek(0)
        buf.name = f"ramp_plan_{plan['days']}d.png"
        return buf
    except Exception as e:
        logger.warning(f"render_ramp_plan_png error: {e}")
        return None


def render_currency_strength_png(cs_matrix: dict, title: str = "Карта сили валют") -> Optional[io.BytesIO]:
    """Render dark-theme 7-currency strength heatmap (5m / 15m / 1h)."""
    if not cs_matrix:
        return None
    try:
        tfs = [k for k in ("5m", "15m", "60m") if k in cs_matrix]
        if not tfs:
            return None
        ccys = sorted({c for tf in tfs for c in cs_matrix[tf].keys()})
        if not ccys:
            return None
        # Sort by average strength descending
        ccys.sort(key=lambda c: sum(cs_matrix[tf].get(c, 0.0) for tf in tfs) / len(tfs), reverse=True)
        fig = Figure(figsize=(6.4, 4.2), facecolor="#0B0F14")
        FigureCanvas(fig)
        ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
        ax.set_facecolor("#0B0F14")
        ax.axis("off")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.text(0.04, 0.93, title, color="#FFFFFF", fontsize=12.5, fontweight="bold", va="center")
        ax.text(0.96, 0.93, "відносний імпульс (-100 .. +100)", color="#8B949E", fontsize=8.0, ha="right", va="center")

        tf_labels = {"5m": "5M", "15m": "15M", "60m": "1H"}
        col_x = [0.16 + i * 0.25 for i in range(len(tfs))]
        for cx, tf in zip(col_x, tfs):
            ax.text(cx + 0.10, 0.84, tf_labels.get(tf, tf), color="#8B949E", fontsize=9.0, fontweight="bold", ha="center", va="center")

        row_h = min(0.095, 0.72 / max(len(ccys), 1))
        for ri, ccy in enumerate(ccys):
            y = 0.76 - ri * row_h
            ax.text(0.08, y, ccy, color="#E6EDF3", fontsize=9.8, fontweight="bold", ha="center", va="center")
            for cx, tf in zip(col_x, tfs):
                val = float(cs_matrix[tf].get(ccy, 0.0))
                if val >= 25:
                    bg, fg = "#133A22", "#3FB950"
                elif val > 0:
                    bg, fg = "#162A1F", "#7EE787"
                elif val <= -25:
                    bg, fg = "#3D181C", "#F85149"
                elif val < 0:
                    bg, fg = "#2B181A", "#FFA198"
                else:
                    bg, fg = "#161B22", "#8B949E"
                ax.add_patch(FancyBboxPatch((cx, y - row_h * 0.36), 0.20, row_h * 0.72, boxstyle="round,pad=0.008,rounding_size=0.012", facecolor=bg, edgecolor="#30363D", linewidth=0.6))
                ax.text(cx + 0.10, y, f"{val:+.0f}", color=fg, fontsize=9.2, fontweight="bold", ha="center", va="center")

        # Highlight top imbalance pair
        if len(ccys) >= 2:
            best_txt = f"Максимальний дисбаланс: {ccys[0]} (сильна) vs {ccys[-1]} (слабка)"
            ax.text(0.50, 0.05, best_txt, color="#58A6FF", fontsize=8.4, fontweight="bold", ha="center", va="center")

        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor="#0B0F14", dpi=160)
        buf.seek(0)
        buf.name = "currency_strength.png"
        return buf
    except Exception as e:
        logger.warning(f"render_currency_strength_png error: {e}")
        return None


def render_day_passport_png(
    date_label: str,
    pair_states: dict,
    muted_pairs: set,
    macro_label: str = "Нейтральний фон",
    ramp_progress: tuple = (0, 0, 0.0),
    news_items: Optional[list] = None,
    active_strats_count: int = 11,
) -> Optional[io.BytesIO]:
    """Render compact mobile dark-theme Day Passport PNG dashboard."""
    try:
        fig = Figure(figsize=(6.8, 5.6), facecolor="#0B0F14")
        FigureCanvas(fig)
        ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
        ax.set_facecolor("#0B0F14")
        ax.axis("off")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)

        ax.text(0.04, 0.94, f"ПАСПОРТ ДНЯ · {date_label}", color="#FFFFFF", fontsize=12.5, fontweight="bold", va="center")
        ax.text(0.96, 0.94, f"Стратегій: {active_strats_count}", color="#58A6FF", fontsize=8.5, fontweight="bold", ha="right", va="center")
        ax.text(0.04, 0.885, f"Фон: {macro_label}", color="#C9D1D9", fontsize=8.5, va="center")

        # Ramp progress bar
        done_d, tot_d, pct_d = ramp_progress
        ax.add_patch(FancyBboxPatch((0.04, 0.81), 0.92, 0.045, boxstyle="round,pad=0.004,rounding_size=0.01", facecolor="#161B22", edgecolor="#30363D", linewidth=0.8))
        if tot_d > 0:
            fill_w = max(0.02, min(0.92, 0.92 * (pct_d / 100.0)))
            ax.add_patch(FancyBboxPatch((0.04, 0.81), fill_w, 0.045, boxstyle="round,pad=0.004,rounding_size=0.01", facecolor="#238636", edgecolor="none"))
        ax.text(0.50, 0.832, f"Розгін: {done_d}/{tot_d} дн. ({pct_d:.0f}%)" if tot_d > 0 else "План розгону не активний", color="#FFFFFF", fontsize=8.2, fontweight="bold", ha="center", va="center")

        # 21-pair grid (3 columns x 7 rows)
        ax.text(0.04, 0.755, "СТАН 21 ПАРИ (флет · тренд · шторм · вимк.)", color="#8B949E", fontsize=7.6, fontweight="bold", va="center")
        pairs = sorted(pair_states.keys())
        cols, col_w = 3, 0.30
        row_h = 0.068
        for idx, p in enumerate(pairs[:21]):
            r_i, c_i = divmod(idx, cols)
            x = 0.04 + c_i * 0.31
            y = 0.675 - r_i * row_h
            st = str(pair_states.get(p, "FLAT")).upper()
            if p in muted_pairs:
                bg, fg, tag = "#2A1517", "#F85149", "OFF"
            elif st == "TREND":
                bg, fg, tag = "#12263A", "#58A6FF", "TREND"
            elif st == "STORM":
                bg, fg, tag = "#3B280D", "#F59E0B", "STORM"
            else:
                bg, fg, tag = "#13291B", "#3FB950", "FLAT"
            ax.add_patch(FancyBboxPatch((x, y), col_w, 0.054, boxstyle="round,pad=0.003,rounding_size=0.008", facecolor=bg, edgecolor="#30363D", linewidth=0.5))
            ax.text(x + 0.015, y + 0.027, p, color="#E6EDF3", fontsize=7.8, fontweight="bold", va="center")
            ax.text(x + col_w - 0.015, y + 0.027, tag, color=fg, fontsize=7.2, fontweight="bold", ha="right", va="center")

        # News timeline at bottom
        ax.text(0.04, 0.175, "НАЙБЛИЖЧІ ВАЖЛИВІ НОВИНИ", color="#8B949E", fontsize=7.6, fontweight="bold", va="center")
        if news_items:
            for ni, n_txt in enumerate(news_items[:3]):
                ax.text(0.04, 0.125 - ni * 0.038, f"• {str(n_txt)[:72]}", color="#E6EDF3", fontsize=7.7, va="center")
        else:
            ax.text(0.04, 0.125, "• Критичних новин найближчим часом немає", color="#3FB950", fontsize=7.9, va="center")

        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor="#0B0F14", dpi=160)
        buf.seek(0)
        buf.name = "day_passport.png"
        return buf
    except Exception as e:
        logger.warning(f"render_day_passport_png error: {e}")
        return None


def render_discipline_heatmap_png(
    daily_pnl: dict,
    daily_target: float = 0.0,
    title: str = "Календар дисципліни (останні 35 днів)",
) -> Optional[io.BytesIO]:
    """Render GitHub-style square discipline heatmap PNG."""
    try:
        from datetime import date, timedelta
        today = date.today()
        start = today - timedelta(days=34)
        fig = Figure(figsize=(6.4, 3.3), facecolor="#0B0F14")
        FigureCanvas(fig)
        ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
        ax.set_facecolor("#0B0F14")
        ax.axis("off")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.text(0.04, 0.90, title, color="#FFFFFF", fontsize=11.5, fontweight="bold", va="center")

        cols, rows = 7, 5
        cw, ch = 0.118, 0.132
        x0, y0 = 0.06, 0.68
        for i in range(35):
            d = start + timedelta(days=i)
            key = d.isoformat()
            val = daily_pnl.get(key)
            r_i, c_i = divmod(i, cols)
            x = x0 + c_i * (cw + 0.01)
            y = y0 - r_i * (ch + 0.012)
            if val is None:
                bg, fg = "#161B22", "#6E7681"
            elif val > 0 and (daily_target <= 0 or val >= daily_target):
                bg, fg = "#238636", "#FFFFFF"
            elif val > 0:
                bg, fg = "#133A22", "#7EE787"
            elif val < 0:
                bg, fg = "#8E1F27", "#FFDCD7"
            else:
                bg, fg = "#21262D", "#C9D1D9"
            ax.add_patch(FancyBboxPatch((x, y), cw, ch, boxstyle="round,pad=0.004,rounding_size=0.012", facecolor=bg, edgecolor="#30363D", linewidth=0.6))
            ax.text(x + cw / 2, y + ch * 0.60, d.strftime("%d.%m"), color=fg, fontsize=6.6, ha="center", va="center")
            if val is not None:
                ax.text(x + cw / 2, y + ch * 0.28, f"{val:+.0f}", color=fg, fontsize=6.9, fontweight="bold", ha="center", va="center")

        # Legend
        ax.text(0.04, 0.055, "■ Ціль/великий +   ■ Малий +   ■ Мінус   ■ Без торгів", color="#8B949E", fontsize=7.6, va="center")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor="#0B0F14", dpi=160)
        buf.seek(0)
        buf.name = "discipline_heatmap.png"
        return buf
    except Exception as e:
        logger.warning(f"render_discipline_heatmap_png error: {e}")
        return None
