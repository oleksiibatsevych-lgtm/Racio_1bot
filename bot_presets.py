# -*- coding: utf-8 -*-
"""V28.3 extracted presets & post-backtest metadata helpers (first step of bot.py modularization)."""
from __future__ import annotations

SETTINGS_PRESETS = {
    "conservative": {
        "label": "🛡 Консерв.",
        "min_confidence": 68, "sr_require_near": True, "conflict_mode": "CONC", "confluence_threshold": 2.5,
        "early_sr": False, "meta_ml": True, "approved_only": True, "news_filter": True, "bt_tier": "lb50",
    },
    "balanced": {
        "label": "⚖️ Збаланс.",
        "min_confidence": 62, "sr_require_near": False, "conflict_mode": "CONC", "confluence_threshold": 2.0,
        "early_sr": True, "meta_ml": True, "approved_only": True, "news_filter": True, "bt_tier": "v24",
    },
    "active": {
        "label": "⚡ Активний",
        "min_confidence": 56, "sr_require_near": False, "conflict_mode": "CONC", "confluence_threshold": 1.5,
        "early_sr": True, "meta_ml": False, "approved_only": False, "news_filter": True, "bt_tier": "v24",
    },
}


def detect_preset(rt: dict) -> str | None:
    for pk, p in SETTINGS_PRESETS.items():
        if (
            int(rt.get("min_confidence", 0)) == p["min_confidence"]
            and bool(rt.get("sr_require_near", False)) == p["sr_require_near"]
            and str(rt.get("conflict_mode", "")) == p["conflict_mode"]
            and abs(float(rt.get("confluence_threshold", 0.0)) - p["confluence_threshold"]) < 0.05
            and bool(rt.get("early_sr", True)) == p["early_sr"]
            and bool(rt.get("meta_ml", True)) == p["meta_ml"]
            and bool(rt.get("approved_only", False)) == p["approved_only"]
            and bool(rt.get("news_filter", True)) == p["news_filter"]
            and str(rt.get("bt_tier", "v24")) == p["bt_tier"]
        ):
            return pk
    return None


def compute_backtest_metadata(bt_db_rows: list[dict], approved_list: list) -> tuple[list[str], dict[str, float]]:
    """Compute high_streak_combos (>7 max loss streak) and OOS-blended confluence_weights."""
    approved_keys = {(str(p), str(k)) for p, k in (approved_list or [])}
    bt_hs: list[str] = []
    bt_cw: dict[str, float] = {}
    for row in (bt_db_rows or []):
        pk = (str(row.get("pair") or ""), str(row.get("strategy") or ""))
        if pk not in approved_keys:
            continue
        key_s = f"{pk[0]}|{pk[1]}"
        if int(row.get("max_loss_streak") or 0) > 7:
            bt_hs.append(key_s)
        w, t = float(row.get("wins") or 0), float(row.get("total") or 0)
        sf = (w + 25.0) / (t + 50.0)
        ow, ot = float(row.get("oos_wins") or 0), float(row.get("oos_total") or 0)
        eff = (0.60 * sf + 0.40 * ((ow + 12.5) / (ot + 25.0))) if ot >= 15 else sf
        bt_cw[key_s] = round(max(0.95, min(1.48, 0.95 + (eff - 0.50) * 6.0)), 2)
    return bt_hs, bt_cw
