# -*- coding: utf-8 -*-
"""
Meta-labeling L2 (логістична регресія) поверх живих угод.

Модель навчається на закритих WIN/LOSS сигналах із БД і відхиляє кандидатів,
у яких оцінена ймовірність виграшу нижча за META_FILTER_MIN_PROB.
Вмикається ТІЛЬКИ коли:
  1) назбиралось >= META_FILTER_MIN_TRADES live-угод;
  2) на хронологічному OOS (останні 30%) відібрані моделлю угоди мають WR
     не нижчий за беззбиток і за базовий WR (>= 10 відібраних).
Інакше фільтр пасивний (пропускає все) — бот не «гальмує» без доказів користі.
"""
import logging
import math
import threading
import time

import numpy as np

from config import META_FILTER_ENABLED, META_FILTER_MIN_PROB, META_FILTER_MIN_TRADES

logger = logging.getLogger(__name__)

NUM_FEATURES = 11


def _tf_to_minutes(tf) -> int:
    clean = str(tf or "5m").strip().lower()
    try:
        if clean.endswith("h"):
            return max(1, int(float(clean[:-1])) * 60)
        return max(1, int(float(clean.replace("m", ""))))
    except ValueError:
        return 5


def _num(value, default):
    try:
        if value is None:
            return default
        v = float(value)
        return default if math.isnan(v) else v
    except (TypeError, ValueError):
        return default


def row_to_features(row: dict) -> list[float]:
    """row: rsi, adx, volatility_ratio, score, hour, expiration_mins, primary_tf, signal_type, divergence."""
    rsi = _num(row.get("rsi"), 50.0)
    adx = _num(row.get("adx"), 22.0)
    vr = max(0.25, min(_num(row.get("volatility_ratio"), 1.0), 4.0))
    score = min(_num(row.get("score"), 1.0), 6.0)
    exp = min(_num(row.get("expiration_mins"), 15.0) or 15.0, 60.0)
    tf_min = _tf_to_minutes(row.get("primary_tf"))
    is_call = 1.0 if str(row.get("signal_type", "")).upper() == "CALL" else 0.0
    reg = str(row.get("divergence") or "").upper()
    is_range = 1.0 if reg in ("RANGE", "REVERSION") else 0.0
    ang = 2.0 * math.pi * (int(_num(row.get("hour"), 0)) % 24) / 24.0
    return [
        (rsi - 50.0) / 20.0,
        abs(rsi - 50.0) / 30.0,
        (adx - 22.0) / 10.0,
        math.log(vr),
        score / 3.0,
        math.sin(ang),
        math.cos(ang),
        exp / 30.0,
        tf_min / 15.0,
        is_call,
        is_range,
    ]


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


def fit_logreg(X: np.ndarray, y: np.ndarray, l2: float = 2.5, steps: int = 350, lr: float = 0.08) -> dict:
    n = X.shape[0]
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.where(std > 1e-6, std, 1.0)
    Xs = (X - mean) / std
    y_mean = float(min(0.95, max(0.05, y.mean())))
    w = np.zeros(X.shape[1])
    b = math.log(y_mean / (1.0 - y_mean))
    for _ in range(steps):
        err = _sigmoid(Xs @ w + b) - y
        b -= lr * float(err.mean())
        w -= lr * (Xs.T @ err / n + (l2 / n) * w)
    return {"w": w, "b": b, "mean": mean, "std": std}


def predict_prob(model: dict, x) -> float:
    xs = (np.asarray(x, dtype=float) - model["mean"]) / model["std"]
    return float(_sigmoid(float(xs @ model["w"]) + model["b"]))


class MetaFilter:
    def __init__(self, fetch_rows, min_trades: int = META_FILTER_MIN_TRADES, min_prob: float = META_FILTER_MIN_PROB, ttl_sec: int = 1800):
        """fetch_rows(limit) -> список dict (хронологічно, старі першими) з полями row_to_features + result."""
        self.fetch_rows = fetch_rows
        self.min_trades = max(40, int(min_trades))
        self.min_prob = float(min_prob)
        self.ttl = max(60, int(ttl_sec))
        self._lock = threading.Lock()
        self._last_train = 0.0
        self._model = None
        self.enabled = None  # None -> значення з .env; True/False -> кнопка в Telegram
        self._info = self._blank_info()

    def is_on(self) -> bool:
        return META_FILTER_ENABLED if self.enabled is None else bool(self.enabled)

    def _blank_info(self) -> dict:
        return {
            "enabled": self.is_on(), "active": False, "samples": 0,
            "min_trades": self.min_trades, "min_prob": self.min_prob, "oos_wr": None,
            "reason": "очікування live-угод" if self.is_on() else "вимкнено",
        }

    def reset(self):
        with self._lock:
            self._last_train = 0.0
            self._model = None
            self._info = self._blank_info()

    def _maybe_retrain(self, break_even: float):
        now = time.time()
        if now - self._last_train < self.ttl:
            return
        self._last_train = now
        try:
            rows = [r for r in (self.fetch_rows(5000) or []) if r.get("result") in ("WIN", "LOSS")]
        except Exception as e:
            logger.warning(f"MetaFilter: не вдалося прочитати угоди: {e}")
            self._last_train = now - self.ttl + 60.0
            return
        n = len(rows)
        info = self._blank_info()
        info["enabled"] = True
        info["samples"] = n
        if n < self.min_trades:
            self._model = None
            info["reason"] = f"зібрано {n}/{self.min_trades} live-угод"
            self._info = info
            return

        X = np.array([row_to_features(r) for r in rows], dtype=float)
        y = np.array([1.0 if r["result"] == "WIN" else 0.0 for r in rows])
        split = int(n * 0.7)
        train_model = fit_logreg(X[:split], y[:split])
        probs = np.array([predict_prob(train_model, X[i]) for i in range(split, n)])
        y_oos = y[split:]
        selected = probs >= self.min_prob
        sel_count = int(selected.sum())
        sel_wins = int(y_oos[selected].sum()) if sel_count > 0 else 0
        base_wr = float(y_oos.mean()) if len(y_oos) else 0.0
        oos_wr = (sel_wins / sel_count) if sel_count > 0 else base_wr
        # Wilson 95% lower bound (prevents ~45% false activation on random noise)
        if sel_count > 0:
            z = 1.96
            denom = 1.0 + z * z / sel_count
            center = oos_wr + z * z / (2.0 * sel_count)
            spread = z * ((oos_wr * (1.0 - oos_wr) / sel_count + z * z / (4.0 * sel_count * sel_count)) ** 0.5)
            wlb = max(0.0, (center - spread) / denom)
        else:
            wlb = 0.0
        info["oos_wr"] = round(oos_wr * 100.0, 1)
        info["oos_wilson_lb"] = round(wlb * 100.0, 1)
        info["oos_selected"] = sel_count

        # Hysteresis: stricter to turn ON, slightly softer to stay ON (no flip-flop)
        was_active = self._model is not None
        min_sel = 25 if was_active else 40
        lb_floor = (break_even - 0.02) if was_active else break_even
        if sel_count >= min_sel and wlb >= lb_floor and oos_wr >= base_wr:
            self._model = fit_logreg(X, y)
            info["active"] = True
            info["reason"] = f"OK (n={sel_count}, LB={wlb*100:.1f}%)"
        else:
            self._model = None
            info["reason"] = f"недостатній OOS (n={sel_count}/{min_sel}, LB={wlb*100:.1f}%)"
        self._info = info

    def evaluate(self, cand: dict, hour_utc: int, break_even: float = 0.5405) -> tuple:
        """Повертає (ok, prob|None, reason). Без активної моделі завжди ok=True."""
        if not self.is_on():
            return True, None, "вимкнено"
        with self._lock:
            self._maybe_retrain(break_even)
            model, reason = self._model, self._info["reason"]
        if model is None:
            return True, None, reason
        x = row_to_features({
            "rsi": cand.get("rsi"), "adx": cand.get("adx"), "volatility_ratio": cand.get("vol_ratio"),
            "score": cand.get("confirmations", 1), "hour": hour_utc,
            "expiration_mins": cand.get("suggested_exp") or 15, "primary_tf": cand.get("tf") or "5m",
            "signal_type": cand.get("signal"), "divergence": cand.get("regime"),
        })
        prob = predict_prob(model, x)
        if prob < self.min_prob:
            return False, prob, f"Meta-ML відхилив ({prob * 100:.1f}% < {self.min_prob * 100:.0f}%)"
        return True, prob, "OK"

    def status(self, break_even: float = 0.5405) -> dict:
        with self._lock:
            if self.is_on():
                self._maybe_retrain(break_even)
            return dict(self._info)
