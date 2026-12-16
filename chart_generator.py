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
from matplotlib.patches import Rectangle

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
