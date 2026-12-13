# -*- coding: utf-8 -*-
"""Каузальні локальні та глобальні рівні S/R, запас ходу, свіжість рівнів і побудова плану входу для Радара пари."""
import re

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from config import normalize_pair_name


def _clean_df(df: pd.DataFrame | None) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)
    out = out.rename(columns=str.lower)
    for col in ("open", "high", "low", "close"):
        if col not in out.columns:
            return pd.DataFrame()
    if out.index.tz is not None:
        out.index = out.index.tz_convert("UTC").tz_localize(None)
    return out.sort_index().dropna(subset=["open", "high", "low", "close"])


def _calc_atr(df: pd.DataFrame, period: int = 14) -> float:
    if df is None or len(df) < 2:
        return 0.0
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    c_prev = df["close"].astype(float).shift(1)
    tr = pd.concat([(h - l).abs(), (h - c_prev).abs(), (l - c_prev).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / period, min_periods=min(period, len(tr)), adjust=False).mean()
    val = float(atr.iloc[-1])
    return val if np.isfinite(val) and val > 0 else float((h - l).median() or 0.0)


def _calc_chop_adx(df: pd.DataFrame, period: int = 14) -> tuple[float | None, float | None]:
    if df is None or len(df) < period * 2 + 5:
        return None, None
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    c = df["close"].astype(float)
    c_prev = c.shift(1)
    tr = pd.concat([(h - l).abs(), (h - c_prev).abs(), (l - c_prev).abs()], axis=1).max(axis=1)
    atr_sum = tr.rolling(period).sum()
    hh = h.rolling(period).max()
    ll = l.rolling(period).min()
    span = (hh - ll).replace(0, np.nan)
    chop = 100.0 * np.log10((atr_sum / span).clip(lower=1e-9)) / np.log10(period)

    up_move = h.diff()
    dn_move = -l.diff()
    plus_dm = np.where((up_move > dn_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((dn_move > up_move) & (dn_move > 0), dn_move, 0.0)
    atr_ema = tr.ewm(alpha=1.0 / period, adjust=False).mean().replace(0, np.nan)
    pdi = 100.0 * pd.Series(plus_dm, index=df.index).ewm(alpha=1.0 / period, adjust=False).mean() / atr_ema
    mdi = 100.0 * pd.Series(minus_dm, index=df.index).ewm(alpha=1.0 / period, adjust=False).mean() / atr_ema
    dx = 100.0 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    adx = dx.ewm(alpha=1.0 / period, adjust=False).mean()

    c_val = float(chop.iloc[-1]) if np.isfinite(chop.iloc[-1]) else None
    a_val = float(adx.iloc[-1]) if np.isfinite(adx.iloc[-1]) else None
    return c_val, a_val


def _calc_vol_ratio(df: pd.DataFrame) -> float:
    if df is None or len(df) < 30:
        return 1.0
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    c_prev = df["close"].astype(float).shift(1)
    tr = pd.concat([(h - l).abs(), (h - c_prev).abs(), (l - c_prev).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / 14, adjust=False).mean()
    med = atr.rolling(180, min_periods=30).median().iloc[-1]
    cur = atr.iloc[-1]
    if pd.isna(med) or pd.isna(cur) or med <= 0:
        return 1.0
    return float(max(0.4, min(2.5, cur / med)))


def _htf_trend_dir(df: pd.DataFrame) -> str:
    if df is None or len(df) < 55:
        return "FLAT"
    cl = df["close"].astype(float)
    e21 = float(cl.ewm(span=21, adjust=False).mean().iloc[-1])
    e50 = float(cl.ewm(span=50, adjust=False).mean().iloc[-1])
    last_c = float(cl.iloc[-1])
    if e21 > e50 and last_c > e50:
        return "UP"
    if e21 < e50 and last_c < e50:
        return "DOWN"
    return "FLAT"


def _causal_swings(df: pd.DataFrame, left: int = 3, right: int = 3, weight: float = 1.0, tag: str = "Swing") -> list[dict]:
    if df is None or len(df) < left + right + 5:
        return []
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    n = len(df)
    size = left + right + 1
    # ті самі свінги, що й раніше (єдиний максимум/мінімум у вікні), але без циклу по кожній свічці
    win_h = sliding_window_view(highs, size)
    win_l = sliding_window_view(lows, size)
    mid_h = highs[left : n - right]
    mid_l = lows[left : n - right]
    is_high = (mid_h == win_h.max(axis=1)) & ((win_h == mid_h[:, None]).sum(axis=1) == 1)
    is_low = (mid_l == win_l.min(axis=1)) & ((win_l == mid_l[:, None]).sum(axis=1) == 1)
    levels = []
    for k in np.nonzero(is_high | is_low)[0].tolist():
        i = k + left
        recency = 0.7 + 0.6 * (i / max(1, n - 1))
        if is_high[k]:
            levels.append({"price": float(highs[i]), "kind": "R", "weight": weight * recency, "tag": tag})
        if is_low[k]:
            levels.append({"price": float(lows[i]), "kind": "S", "weight": weight * recency, "tag": tag})
    return levels


def _cluster_levels(
    raw_levels: list[dict],
    tolerance: float,
    ref_price: float,
    df_recent: pd.DataFrame | None = None,
) -> tuple[list[dict], list[dict]]:
    if not raw_levels or tolerance <= 0:
        return [], []
    ordered = sorted(raw_levels, key=lambda x: x["price"])
    clusters = []
    cur = [ordered[0]]
    for item in ordered[1:]:
        mean_p = sum(x["price"] * x["weight"] for x in cur) / sum(x["weight"] for x in cur)
        if abs(item["price"] - mean_p) <= tolerance:
            cur.append(item)
        else:
            clusters.append(cur)
            cur = [item]
    clusters.append(cur)

    body_lo = body_hi = None
    if df_recent is not None and not df_recent.empty:
        opens = df_recent["open"].to_numpy(dtype=float)
        closes = df_recent["close"].to_numpy(dtype=float)
        body_lo, body_hi = np.minimum(opens, closes), np.maximum(opens, closes)

    supports, resistances = [], []
    for grp in clusters:
        tot_w = sum(x["weight"] for x in grp)
        price = sum(x["price"] * x["weight"] for x in grp) / tot_w
        tags = sorted({x["tag"] for x in grp})
        strength = tot_w + 0.35 * (len(grp) - 1)
        cuts = int(np.sum((body_lo < price) & (price < body_hi))) if body_lo is not None else 0
        if cuts >= 3:
            strength *= 0.45
        entry = {
            "price": float(price),
            "strength": round(strength, 2),
            "touches": len(grp),
            "tags": tags,
            "cuts": cuts,
        }
        if price < ref_price:
            supports.append(entry)
        elif price > ref_price:
            resistances.append(entry)
        else:
            supports.append(entry)
            resistances.append(entry)

    supports.sort(key=lambda x: ref_price - x["price"])
    resistances.sort(key=lambda x: x["price"] - ref_price)
    return supports, resistances


def _daily_pivots_and_pdhl(df_60m: pd.DataFrame, ref_price: float) -> list[dict]:
    if df_60m is None or df_60m.empty:
        return []
    grp = df_60m.resample("1D", label="left", closed="left")
    daily = grp.agg({"open": "first", "high": "max", "low": "min", "close": "last"})
    daily["cnt"] = grp["close"].count()
    daily = daily.dropna()
    if daily.empty:
        return []

    full_days = daily[daily["cnt"] >= 6]
    if full_days.empty:
        full_days = daily

    cur_date = pd.Timestamp(df_60m.index[-1]).normalize()
    prev_days = full_days[full_days.index.normalize() < cur_date]
    if prev_days.empty:
        return []

    prev = prev_days.iloc[-1]
    ph, pl, pc = float(prev["high"]), float(prev["low"]), float(prev["close"])
    pp = (ph + pl + pc) / 3.0
    r1 = 2.0 * pp - pl
    s1 = 2.0 * pp - ph
    r2 = pp + (ph - pl)
    s2 = pp - (ph - pl)

    out = []
    for p, tag, w in [
        (ph, "PDH", 2.2),
        (pl, "PDL", 2.2),
        (pp, "Pivot", 1.3),
        (r1, "R1", 1.5),
        (s1, "S1", 1.5),
        (r2, "R2", 1.8),
        (s2, "S2", 1.8),
    ]:
        out.append({"price": float(p), "kind": "S" if p <= ref_price else "R", "weight": w, "tag": tag})

    if len(prev_days) >= 5:
        prev_week = prev_days.tail(7)
        out.append({"price": float(prev_week["high"].max()), "kind": "R", "weight": 2.4, "tag": "7D_High"})
        out.append({"price": float(prev_week["low"].min()), "kind": "S", "weight": 2.4, "tag": "7D_Low"})
    return out


def _round_psych_levels(ref_price: float, is_jpy: bool, atr_h1: float) -> list[dict]:
    step = 0.50 if is_jpy else 0.0050
    base = np.floor(ref_price / step) * step
    levels = []
    for k in range(-3, 4):
        lvl = round(float(base + k * step), 3 if is_jpy else 5)
        if abs(lvl - ref_price) <= max(step * 2.5, atr_h1 * 3.5):
            is_major = abs((lvl / (step * 2)) - round(lvl / (step * 2))) < 1e-6
            levels.append({
                "price": lvl,
                "kind": "S" if lvl <= ref_price else "R",
                "weight": 1.6 if is_major else 1.1,
                "tag": "Psych.00" if is_major else "Psych.50",
            })
    return levels


def _suggest_expiry(scope: str, vol_ratio: float) -> int:
    if scope == "LOCAL":
        if vol_ratio >= 1.25:
            return 5
        if vol_ratio <= 0.85:
            return 10
        return 7
    if vol_ratio >= 1.25:
        return 15
    if vol_ratio <= 0.85:
        return 45
    return 30


def analyze_pair_sr(
    pair_name: str,
    df_5m: pd.DataFrame | None,
    df_15m: pd.DataFrame | None = None,
    df_60m: pd.DataFrame | None = None,
    live_price: float | None = None,
) -> dict:
    clean_pair = normalize_pair_name(pair_name)
    is_jpy = "JPY" in clean_pair
    pt_mult = 1000.0 if is_jpy else 100000.0

    d5 = _clean_df(df_5m)
    if d5.empty:
        return {"ok": False, "pair": clean_pair}

    d15 = _clean_df(df_15m)
    if d15.empty and len(d5) >= 30:
        d15 = d5.resample("15min", label="left", closed="left").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last"}
        ).dropna()

    d60 = _clean_df(df_60m)
    if d60.empty and len(d5) >= 120:
        d60 = d5.resample("60min", label="left", closed="left").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last"}
        ).dropna()

    ref_price = float(live_price) if live_price else float(d5["close"].iloc[-1])
    atr_5m = _calc_atr(d5, 14)
    atr_15m = _calc_atr(d15, 14) if not d15.empty else atr_5m * 1.7
    atr_60m = _calc_atr(d60, 14) if not d60.empty else atr_5m * 3.2
    vol_ratio = _calc_vol_ratio(d5)
    chop_5m, adx_5m = _calc_chop_adx(d5, 14)
    recent_m5 = d5.tail(30)

    local_raw = []
    local_raw.extend(_causal_swings(d5.tail(220), left=3, right=3, weight=1.0, tag="M5"))
    if not d15.empty:
        local_raw.extend(_causal_swings(d15.tail(140), left=3, right=2, weight=1.45, tag="M15"))

    piv_all = _daily_pivots_and_pdhl(d60, ref_price)
    for item in piv_all:
        if item["tag"] in ("Pivot", "S1", "R1"):
            local_raw.append(item)

    loc_sup, loc_res = _cluster_levels(local_raw, max(atr_5m * 0.45, 1e-6), ref_price, df_recent=recent_m5)

    global_raw = []
    if not d60.empty:
        global_raw.extend(_causal_swings(d60.tail(240), left=3, right=2, weight=2.0, tag="H1"))
        d240 = d60.resample("4h", label="left", closed="left").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last"}
        ).dropna()
        if len(d240) >= 12:
            global_raw.extend(_causal_swings(d240.tail(120), left=2, right=2, weight=2.6, tag="H4"))
    for item in piv_all:
        if item["tag"] in ("PDH", "PDL", "S2", "R2", "7D_High", "7D_Low"):
            global_raw.append(item)
    global_raw.extend(_round_psych_levels(ref_price, is_jpy, atr_60m))

    glob_sup, glob_res = _cluster_levels(global_raw, max(atr_60m * 0.40, atr_15m * 0.65, 1e-6), ref_price, df_recent=recent_m5)

    best_loc_s = loc_sup[0] if loc_sup else None
    best_loc_r = loc_res[0] if loc_res else None
    best_glob_s = glob_sup[0] if glob_sup else None
    best_glob_r = glob_res[0] if glob_res else None

    all_sups = [l for l in (best_loc_s, best_glob_s) if l]
    all_ress = [l for l in (best_loc_r, best_glob_r) if l]
    nearest_sup = min(all_sups, key=lambda l: abs(ref_price - l["price"])) if all_sups else None
    nearest_res = min(all_ress, key=lambda l: abs(l["price"] - ref_price)) if all_ress else None

    trend_15m = _htf_trend_dir(d15)
    trend_60m = _htf_trend_dir(d60)
    htf_aligned_dir = trend_60m if (trend_15m == trend_60m and trend_60m in ("UP", "DOWN")) else "FLAT"

    candidates = []
    for scope, lvl, side in [
        ("GLOBAL", best_glob_s, "CALL"),
        ("GLOBAL", best_glob_r, "PUT"),
        ("LOCAL", best_loc_s, "CALL"),
        ("LOCAL", best_loc_r, "PUT"),
    ]:
        if lvl is None:
            continue
        dist = abs(ref_price - lvl["price"])
        dist_atr = dist / max(atr_5m, 1e-9)
        opp_lvl = nearest_res if side == "CALL" else nearest_sup
        room_atr = abs(opp_lvl["price"] - ref_price) / max(atr_5m, 1e-9) if opp_lvl else 3.0

        scope_bonus = 1.35 if scope == "GLOBAL" else 1.0
        room_mult = 0.55 if room_atr < 1.2 else 1.0
        htf_mult = 1.0
        if scope == "LOCAL" and htf_aligned_dir != "FLAT":
            if (htf_aligned_dir == "UP" and side == "PUT") or (htf_aligned_dir == "DOWN" and side == "CALL"):
                htf_mult = 0.60

        score = (lvl["strength"] * scope_bonus * room_mult * htf_mult) / (0.65 + dist_atr)
        candidates.append({
            "scope": scope,
            "level": lvl,
            "side": side,
            "dist": dist,
            "dist_atr": dist_atr,
            "dist_pts": dist * pt_mult,
            "room_atr": round(room_atr, 2),
            "score": score,
        })

    candidates.sort(key=lambda c: c["score"], reverse=True)

    is_strong_trend = (adx_5m is not None and adx_5m >= 26.0) and (chop_5m is not None and chop_5m < 44.0)
    trend_dir = "UP" if trend_15m == "UP" else ("DOWN" if trend_15m == "DOWN" else "FLAT")

    def _entry_for(lvl_price: float, side: str, scope: str) -> float:
        buf = (0.15 if scope == "GLOBAL" else 0.12) * atr_5m
        raw = (lvl_price + buf) if side == "CALL" else (lvl_price - buf)
        if side == "CALL" and ref_price <= raw:
            raw = ref_price
        if side == "PUT" and ref_price >= raw:
            raw = ref_price
        return round(float(raw), 3 if is_jpy else 5)

    chosen = candidates[0] if candidates else None
    action_dir = "WAIT"
    rec_price = None
    rec_exp = 10
    rec_scope = "LOCAL"
    readiness = "WAIT"
    room_atr_val = chosen["room_atr"] if chosen else None
    setup_desc = "Недостатньо рівнів для розрахунку"

    if chosen is not None:
        rec_scope = chosen["scope"]
        rec_exp = _suggest_expiry(rec_scope, vol_ratio)
        lvl_p = chosen["level"]["price"]
        tags_txt = "/".join(chosen["level"]["tags"][:2])
        room_atr_val = chosen["room_atr"]

        if (
            is_strong_trend
            and rec_scope == "LOCAL"
            and chosen["dist_atr"] <= 1.2
            and ((trend_dir == "UP" and chosen["side"] == "PUT") or (trend_dir == "DOWN" and chosen["side"] == "CALL"))
        ):
            action_dir = "CALL" if trend_dir == "UP" else "PUT"
            rec_price = round(float(lvl_p), 3 if is_jpy else 5)
            readiness = "GO" if chosen["dist_atr"] <= 0.6 else "NEAR"
            setup_desc = f"Пробій і ретест локального рівня ({tags_txt}) за трендом"
        else:
            rec_price = _entry_for(lvl_p, chosen["side"], rec_scope)
            is_counter_htf = (
                rec_scope == "LOCAL"
                and htf_aligned_dir != "FLAT"
                and ((htf_aligned_dir == "UP" and chosen["side"] == "PUT") or (htf_aligned_dir == "DOWN" and chosen["side"] == "CALL"))
            )
            if round(room_atr_val, 1) < 1.2:
                action_dir = "WAIT"
                readiness = "WAIT"
                setup_desc = f"Тісний канал: до протилежної стіни лише {room_atr_val:.1f} ATR"
            elif is_counter_htf:
                action_dir = "WAIT"
                readiness = "WAIT"
                setup_desc = f"Увага: локальний {chosen['side']} проти тренду 15m/60m ({htf_aligned_dir})"
            elif chosen["dist_atr"] <= 0.65:
                action_dir = chosen["side"]
                readiness = "GO"
                scope_ua = "глобального" if rec_scope == "GLOBAL" else "локального"
                side_ua = "підтримки" if chosen["side"] == "CALL" else "опору"
                setup_desc = f"Відбій від {scope_ua} рівня {side_ua} ({tags_txt})"
            elif chosen["dist_atr"] <= 1.4:
                action_dir = chosen["side"]
                readiness = "NEAR"
                scope_ua = "глобального" if rec_scope == "GLOBAL" else "локального"
                side_ua = "підтримки" if chosen["side"] == "CALL" else "опору"
                setup_desc = f"Підхід до {scope_ua} рівня {side_ua} ({tags_txt}, {chosen['dist_atr']:.1f} ATR)"
            else:
                action_dir = "WAIT"
                readiness = "WAIT"
                scope_ua = "глобального" if rec_scope == "GLOBAL" else "локального"
                setup_desc = f"Ціна посередині каналу ({chosen['dist_pts']:.0f} пт до {scope_ua} {tags_txt}) — чекайте рівень"

    channel_pos_pct = None
    if nearest_sup and nearest_res and nearest_res["price"] > nearest_sup["price"]:
        channel_pos_pct = round(
            max(0.0, min(100.0, 100.0 * (ref_price - nearest_sup["price"]) / (nearest_res["price"] - nearest_sup["price"]))),
            1,
        )

    best_call = next((c for c in candidates if c["side"] == "CALL"), None)
    best_put = next((c for c in candidates if c["side"] == "PUT"), None)

    return {
        "ok": True,
        "pair": clean_pair,
        "is_jpy": is_jpy,
        "ref_price": ref_price,
        "atr_5m": atr_5m,
        "atr_5m_pts": round(atr_5m * pt_mult, 1),
        "vol_ratio": vol_ratio,
        "local_support": best_loc_s,
        "local_resistance": best_loc_r,
        "global_support": best_glob_s,
        "global_resistance": best_glob_r,
        "nearest_support": nearest_sup,
        "nearest_resistance": nearest_res,
        "channel_pos_pct": channel_pos_pct,
        "room_atr": room_atr_val,
        "readiness": readiness,
        "htf_trend": htf_aligned_dir,
        "recommended_direction": action_dir,
        "recommended_price": rec_price,
        "recommended_exp": rec_exp,
        "recommended_scope": rec_scope,
        "setup_desc": setup_desc,
        "best_dist_atr": round(chosen["dist_atr"], 2) if chosen else None,
        "best_dist_pts": round(chosen["dist_pts"], 1) if chosen else None,
        "best_touches": int(chosen["level"].get("touches", 1)) if chosen else 0,
        "room_label": ("достатньо простору" if (room_atr_val is not None and round(room_atr_val, 1) >= 1.5) else ("середній запас" if (room_atr_val is not None and round(room_atr_val, 1) >= 1.2) else "тісний коридор")),
        "call_target": {
            "price": _entry_for(best_call["level"]["price"], "CALL", best_call["scope"]),
            "exp": _suggest_expiry(best_call["scope"], vol_ratio),
            "scope": best_call["scope"],
            "tags": best_call["level"]["tags"],
            "dist_atr": round(best_call["dist_atr"], 2),
        } if best_call else None,
        "put_target": {
            "price": _entry_for(best_put["level"]["price"], "PUT", best_put["scope"]),
            "exp": _suggest_expiry(best_put["scope"], vol_ratio),
            "scope": best_put["scope"],
            "tags": best_put["level"]["tags"],
            "dist_atr": round(best_put["dist_atr"], 2),
        } if best_put else None,
    }


_BREAKOUT_NAME_RE = re.compile(r"(?:BRK|ORB|SQZ|EXP)")


def check_sr_live_filter(
    sr_plan: dict | None,
    cand: dict,
    live_price: float | None = None,
    veto_atr: float = 0.35,
    boost_atr: float = 0.60,
    require_near: bool = False,
) -> tuple[bool, str]:
    """
    Живий S/R-фільтр для кандидата.
      • Вето: CALL впритул під опором / PUT впритул над підтримкою (<= veto_atr ATR) — крім пробійних стратегій.
      • Якщо require_near=True (режим S/R-магніт): вимагає опори на правильний рівень у межах boost_atr ATR.
    """
    if not sr_plan or not sr_plan.get("ok"):
        return True, ""
    atr = float(cand.get("atr") or 0.0)
    ref = float(live_price or sr_plan.get("ref_price") or cand.get("current_price") or 0.0)
    if not (atr > 0 and ref > 0):
        return True, ""

    regime = str(cand.get("regime") or "").upper()
    is_breakout = regime == "BREAKOUT" or bool(_BREAKOUT_NAME_RE.search(str(cand.get("strategy") or "")))
    supports = [l for l in (sr_plan.get("local_support"), sr_plan.get("global_support")) if l]
    resistances = [l for l in (sr_plan.get("local_resistance"), sr_plan.get("global_resistance")) if l]

    if cand.get("signal") == "CALL":
        if not is_breakout:
            for lvl in resistances:
                dist = (lvl["price"] - ref) / atr
                eff_veto = max(veto_atr, 0.50) if (regime == "TREND" and lvl is sr_plan.get("global_resistance")) else veto_atr
                if -0.1 <= dist <= eff_veto:
                    return False, f"S/R вето: CALL прямо під опором ({dist:.2f} ATR)"
        for lvl in supports:
            dist = abs(ref - lvl["price"]) / atr
            if dist <= boost_atr:
                return True, f"S/R підтримка ({dist:.2f} ATR)"
        if require_near and not is_breakout:
            return False, f"S/R магніт: немає підтримки поруч (>{boost_atr:.2f} ATR)"
    else:
        if not is_breakout:
            for lvl in supports:
                dist = (ref - lvl["price"]) / atr
                eff_veto = max(veto_atr, 0.50) if (regime == "TREND" and lvl is sr_plan.get("global_support")) else veto_atr
                if -0.1 <= dist <= eff_veto:
                    return False, f"S/R вето: PUT прямо над підтримкою ({dist:.2f} ATR)"
        for lvl in resistances:
            dist = abs(lvl["price"] - ref) / atr
            if dist <= boost_atr:
                return True, f"S/R опір ({dist:.2f} ATR)"
        if require_near and not is_breakout:
            return False, f"S/R магніт: немає опору поруч (>{boost_atr:.2f} ATR)"
    return True, ""
