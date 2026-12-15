# -*- coding: utf-8 -*-
"""Активні стратегії V1 (очищено в V9 від неактивного коду)."""
import numpy as np
import pandas as pd

EXTENDED_CATEGORIES = {
    "MEAN": "🧲 Mean Reversion і Канали",
    "DIV": "📉 Дивергенції та Осцилятори",
    "SMC": "🏦 ICT / Smart Money",
    "PA": "🕯 Price Action (Свічки)",
}

EXTENDED_META = {
    "MR_VWAP_Z_5M": {"title": "VWAP Z-Score 5m", "category": "MEAN", "tf": "5m", "tf_min": 5, "exp": 15, "htf": None, "regime": "RANGE", "priority": 88, "weight": 1.15},
    "DV_OBV_5M": {"title": "OBV Divergence 5m", "category": "DIV", "tf": "5m", "tf_min": 5, "exp": 15, "htf": None, "regime": "PA", "priority": 88, "weight": 1.15},
    "SM_OB_RET_5M": {"title": "Order Block 5m", "category": "SMC", "tf": "5m", "tf_min": 5, "exp": 15, "htf": None, "regime": "SMC", "priority": 89, "weight": 1.20},
    "PA_OOPS_5M": {"title": "Williams Oops 5m", "category": "PA", "tf": "5m", "tf_min": 5, "exp": 15, "htf": None, "regime": "PA", "priority": 86, "weight": 1.10},
}


def _prev(a, k=1):
    res = np.empty_like(a, dtype=float)
    res[:k] = np.nan
    res[k:] = a[:-k]
    return res


def _sig(call, put):
    out = np.zeros(len(call), dtype=np.int8)
    cm, pm = np.asarray(call, dtype=bool), np.asarray(put, dtype=bool)
    out[cm & ~pm] = 1
    out[pm & ~cm] = -1
    return out


def _std(a, n):
    return pd.Series(a).rolling(n, min_periods=n).std(ddof=0).to_numpy(float)


def eval_extended_strategy(df: pd.DataFrame, key: str, ind: dict, htf_trend: np.ndarray) -> np.ndarray:
    o, h, l, c = ind["o"], ind["h"], ind["l"], ind["c"]
    v = df["volume"].to_numpy(float) if "volume" in df.columns else np.zeros(len(df), dtype=float)
    n = len(c)
    atr14 = ind["atr14"]
    w = v if np.sum(v) > 0 else np.maximum(h - l, 1e-6)

    if key in ("MR_VWAP_Z_5M", "MR_VWAP_Z_15M"):
        tp = (h + l + c) / 3.0
        dtmp = pd.DataFrame({"pv": tp * w, "w": w}, index=ind["index"])
        grp = dtmp.groupby(dtmp.index.date)
        vwap = grp["pv"].cumsum().to_numpy() / (grp["w"].cumsum().to_numpy() + 1e-12)
        diff = c - vwap
        z = diff / (_std(diff, 30) + 1e-12)
        pz = _prev(z)
        th = 2.0 if key.endswith("5M") else 2.1
        return _sig((pz < -th) & (z > pz) & (c > o), (pz > th) & (z < pz) & (c < o))

    if key in ("DV_OBV_5M", "DV_OBV_15M"):
        obv = pd.Series(np.nan_to_num(np.sign(c - _prev(c))) * w).cumsum()
        ohi = obv.rolling(10, min_periods=10).max().shift(1).to_numpy(float)
        olo = obv.rolling(10, min_periods=10).min().shift(1).to_numpy(float)
        phi = pd.Series(h).rolling(10, min_periods=10).max().shift(1).to_numpy(float)
        plo = pd.Series(l).rolling(10, min_periods=10).min().shift(1).to_numpy(float)
        return _sig((l < plo) & (obv.to_numpy(float) > olo) & (c > o), (h > phi) & (obv.to_numpy(float) < ohi) & (c < o))

    if key in ("SM_OB_RET_5M", "SM_OB_RET_15M"):
        po, pc = _prev(o), _prev(c)
        bh = np.full(n, np.nan)
        bl = np.full(n, np.nan)
        sh = np.full(n, np.nan)
        sl = np.full(n, np.nan)
        lbh = lbl = lsh = lsl = np.nan
        for i in range(2, n):
            imp = c[i - 1] - o[i - 1]
            if c[i - 2] < o[i - 2] and imp > 1.2 * atr14[i - 1]:
                lbh, lbl = h[i - 2], l[i - 2]
            if c[i - 2] > o[i - 2] and -imp > 1.2 * atr14[i - 1]:
                lsh, lsl = h[i - 2], l[i - 2]
            bh[i], bl[i], sh[i], sl[i] = lbh, lbl, lsh, lsl
        return _sig(
            np.isfinite(bh) & (l <= bh) & (c >= bl) & (c > o) & (pc < po),
            np.isfinite(sl) & (h >= sl) & (c <= sh) & (c < o) & (pc > po),
        )

    if key == "PA_OOPS_5M":
        return _sig(
            (o < _prev(l) + 0.05 * atr14) & (c > _prev(c)) & (c > o),
            (o > _prev(h) - 0.05 * atr14) & (c < _prev(c)) & (c < o),
        )

    return np.zeros(n, dtype=np.int8)
