# -*- coding: utf-8 -*-
"""
Калібрування «впевненості» сигналу за фактичними результатами.

compute_signal_confidence() — це евристичний індекс (сума ручних бонусів), а не ймовірність.
Тут ми зіставляємо індекс із реальним WR закритих угод і показуємо Wilson-межі та беззбиток.
"""
import math

from quality_gate import wilson_bounds

BUCKETS = ((0, 47, "БАЗОВА (<48)"), (48, 61, "ПОМІРНА (48–61)"), (62, 75, "ДОБРА (62–75)"), (76, 100, "ВИСОКА (76+)"))


def break_even(payout: float) -> float:
    """Беззбитковий WR для виплати payout (0.85 → 54.05%)."""
    p = max(0.01, float(payout))
    return 1.0 / (1.0 + p)


def build_calibration(rows: list[dict], payout: float = 0.85) -> dict:
    """rows: [{confidence:int, result:'WIN'|'LOSS'}]. Повертає кошики та ознаку монотонності."""
    be = break_even(payout)
    out, usable = [], 0
    for lo, hi, label in BUCKETS:
        sub = [r for r in rows if r.get("confidence") is not None and lo <= int(r["confidence"]) <= hi and r.get("result") in ("WIN", "LOSS")]
        n = len(sub)
        w = sum(1 for r in sub if r["result"] == "WIN")
        usable += n
        lb, ub = wilson_bounds(w, n) if n else (0.0, 1.0)
        out.append({"label": label, "n": n, "wins": w, "wr": (w / n if n else None), "lb": lb if n else None, "ub": ub if n else None,
                    "ev_per_unit": ((w / n) * payout - (1 - w / n)) if n else None})
    wrs = [b["wr"] for b in out if b["n"] >= 20]
    monotonic = all(wrs[i] <= wrs[i + 1] + 0.02 for i in range(len(wrs) - 1)) if len(wrs) >= 2 else None
    return {"buckets": out, "break_even": be, "samples": usable, "monotonic": monotonic}


def format_calibration(cal: dict) -> str:
    lines = [f"🎯 <b>Калібрування впевненості</b> (угод із записаним індексом: {cal['samples']})",
             f"Беззбиток: <b>{cal['break_even'] * 100:.1f}%</b>"]
    for b in cal["buckets"]:
        if b["n"] == 0:
            lines.append(f"• {b['label']}: —")
            continue
        flag = "✅" if (b["lb"] or 0) >= cal["break_even"] else ("⚠️" if (b["wr"] or 0) < cal["break_even"] else "▫️")
        lines.append(f"• {b['label']}: <b>{b['wr'] * 100:.1f}%</b> ({b['wins']}/{b['n']}), 95% [{b['lb'] * 100:.0f}–{b['ub'] * 100:.0f}%] {flag}")
    if cal["monotonic"] is False:
        lines.append("❗ Індекс <b>не</b> монотонний: вища впевненість не дає вищого WR — не покладайтесь на нього як на ймовірність.")
    elif cal["monotonic"] is None:
        lines.append("ℹ️ Замало даних (потрібно ≥20 угод у 2+ кошиках), щоб судити про калібрування.")
    lines.append("Це індекс якості збігу умов, а не ймовірність виграшу.")
    return "\n".join(lines)
