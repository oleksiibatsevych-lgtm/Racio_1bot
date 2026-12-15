# -*- coding: utf-8 -*-
"""Крос-парні стратегії V10: Індекс сили валют (§1) та Розрив кореляції пар (§2)."""
import numpy as np
import pandas as pd

XPR_CATEGORIES = {
    "XPR": "🌐 Крос-парний арбітраж (21 пара)",
}

XPR_META = {
    "XPR_CCY_STR_5M": {
        "title": "Currency Strength Z-Rev 5m",
        "category": "XPR",
        "tf": "5m",
        "tf_min": 5,
        "exp": 5,
        "htf": None,
        "regime": "RANGE",
        "priority": 92,
        "weight": 1.25,
    },
    "XPR_SPREAD_Z_5M": {
        "title": "Pair Spread Snapback 5m",
        "category": "XPR",
        "tf": "5m",
        "tf_min": 5,
        "exp": 5,
        "htf": None,
        "regime": "RANGE",
        "priority": 91,
        "weight": 1.20,
    },
}

CURRENCIES = ("AUD", "CAD", "CHF", "EUR", "GBP", "JPY", "USD")

SPREAD_PAIRS = (
    ("EUR/USD", "GBP/USD"),
    ("EUR/USD", "USD/CHF"),
    ("AUD/USD", "AUD/CAD"),
    ("EUR/JPY", "GBP/JPY"),
    ("AUD/JPY", "CAD/JPY"),
    ("EUR/CHF", "GBP/CHF"),
    ("USD/CAD", "CAD/CHF"),
)


def compute_cross_signals(pair_closes_5m: dict[str, pd.Series]) -> dict[str, dict[str, np.ndarray]]:
    """
    Обчислює сигнали XPR_CCY_STR_5M та XPR_SPREAD_Z_5M для всіх доступних пар.
    Повертає {pair: {"XPR_CCY_STR_5M": np.int8[], "XPR_SPREAD_Z_5M": np.int8[]}},
    вирівняний строго під індекс pair_closes_5m[pair].
    """
    out: dict[str, dict[str, np.ndarray]] = {
        p: {
            "XPR_CCY_STR_5M": np.zeros(len(s), dtype=np.int8),
            "XPR_SPREAD_Z_5M": np.zeros(len(s), dtype=np.int8),
        }
        for p, s in pair_closes_5m.items()
    }
    if len(pair_closes_5m) < 6:
        return out

    df_all = pd.DataFrame(pair_closes_5m).sort_index().ffill(limit=2)
    n = len(df_all)
    if n < 60:
        return out

    pairs = list(df_all.columns)
    log_p = np.log(np.maximum(df_all.to_numpy(dtype=float), 1e-9))

    # --- 1. Currency Strength Reversion (k=3 бари = 15 хв, вікно z=48 барів = 240 хв) ---
    ccy_idx = {c: i for i, c in enumerate(CURRENCIES)}
    valid_pairs = [(j, p) for j, p in enumerate(pairs) if "/" in p and all(x in ccy_idx for x in p.split("/"))]
    if len(valid_pairs) >= 6:
        A = np.zeros((len(valid_pairs) + 1, len(CURRENCIES)), dtype=float)
        col_indices = []
        for row_i, (col_j, p) in enumerate(valid_pairs):
            b, q = p.split("/")
            A[row_i, ccy_idx[b]] = 1.0
            A[row_i, ccy_idx[q]] = -1.0
            col_indices.append(col_j)
        A[-1, :] = 1.0  # обмеження: сума сил = 0
        pinv = np.linalg.pinv(A)[:, :-1]  # (7, n_valid_pairs)

        r15 = np.zeros((n, len(valid_pairs)), dtype=float)
        sub_lp = log_p[:, col_indices]
        r15[3:] = sub_lp[3:] - sub_lp[:-3]
        r15 = np.nan_to_num(r15, nan=0.0)
        strength = r15 @ pinv.T  # (n, 7)

        str_df = pd.DataFrame(strength, index=df_all.index, columns=CURRENCIES)
        mean_s = str_df.rolling(48, min_periods=48).mean()
        std_s = str_df.rolling(48, min_periods=48).std(ddof=0).replace(0.0, np.nan)
        z_s = ((str_df - mean_s) / std_s).to_numpy(dtype=float)

        valid_cnt = np.sum(np.isfinite(sub_lp), axis=1)
        enough = valid_cnt >= max(6, len(valid_pairs) // 2)

        for _, p in valid_pairs:
            b, q = p.split("/")
            zb = z_s[:, ccy_idx[b]]
            zq = z_s[:, ccy_idx[q]]
            put_m = enough & np.isfinite(zb) & np.isfinite(zq) & (zb > 2.0) & (zq < -1.0)
            call_m = enough & np.isfinite(zb) & np.isfinite(zq) & (zb < -2.0) & (zq > 1.0)
            sig_full = np.zeros(n, dtype=np.int8)
            sig_full[call_m & ~put_m] = 1
            sig_full[put_m & ~call_m] = -1

            idx_p = pair_closes_5m[p].index
            pos = df_all.index.get_indexer(idx_p)
            valid_pos = pos >= 0
            out[p]["XPR_CCY_STR_5M"][valid_pos] = sig_full[pos[valid_pos]]

    # --- 2. Spread Snapback (1440 хв = 288 барів на 5m, z=48 барів = 240 хв) ---
    if n >= 288:
        log_df = pd.DataFrame(log_p, index=df_all.index, columns=pairs)
        ret1_df = log_df.diff().abs()
        for pa, pb in SPREAD_PAIRS:
            if pa not in log_df.columns or pb not in log_df.columns:
                continue
            sa = log_df[pa]
            sb = log_df[pb]
            corr = sa.rolling(288, min_periods=200).corr(sb)
            var_b = sb.rolling(288, min_periods=200).var(ddof=0).replace(0.0, np.nan)
            cov_ab = sa.rolling(288, min_periods=200).cov(sb)
            beta = cov_ab / var_b

            spread = sa - beta * sb
            sp_mean = spread.rolling(48, min_periods=48).mean()
            sp_std = spread.rolling(48, min_periods=48).std(ddof=0).replace(0.0, np.nan)
            z_sp = ((spread - sp_mean) / sp_std).to_numpy(dtype=float)

            c_arr = corr.to_numpy(dtype=float)
            b_arr = beta.to_numpy(dtype=float)
            ra = ret1_df[pa].to_numpy(dtype=float)
            rb = ret1_df[pb].to_numpy(dtype=float)

            ok = np.isfinite(z_sp) & np.isfinite(c_arr) & np.isfinite(b_arr) & (np.abs(c_arr) > 0.70)
            a_moved_more = np.nan_to_num(ra, nan=0.0) >= np.nan_to_num(rb, nan=0.0)

            sig_a = np.zeros(n, dtype=np.int8)
            sig_b = np.zeros(n, dtype=np.int8)

            hi = ok & (z_sp > 2.2)
            lo = ok & (z_sp < -2.2)

            sig_a[hi & a_moved_more] = -1
            sig_a[lo & a_moved_more] = 1

            # Якщо різкіше рухалась B: при z > 2.2 B недооцінена відносно A (якщо beta > 0 -> CALL B, якщо beta < 0 -> PUT B)
            b_sign = np.where(b_arr >= 0, 1, -1).astype(np.int8)
            sig_b[hi & (~a_moved_more)] = b_sign[hi & (~a_moved_more)]
            sig_b[lo & (~a_moved_more)] = (-b_sign[lo & (~a_moved_more)]).astype(np.int8)

            for p_leg, sig_full in ((pa, sig_a), (pb, sig_b)):
                idx_p = pair_closes_5m[p_leg].index
                pos = df_all.index.get_indexer(idx_p)
                valid_pos = pos >= 0
                cur = out[p_leg]["XPR_SPREAD_Z_5M"][valid_pos]
                # Не перезаписуємо вже існуючий ненульовий сигнал іншої пари
                mask = (cur == 0) & (sig_full[pos[valid_pos]] != 0)
                cur[mask] = sig_full[pos[valid_pos]][mask]
                out[p_leg]["XPR_SPREAD_Z_5M"][valid_pos] = cur

    return out
