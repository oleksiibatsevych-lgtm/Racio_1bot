# -*- coding: utf-8 -*-
"""
Черга ручного сигналу: якщо зараз умов немає, бот перевіряє кожне наступне закриття свічки
до найближчого закриття 5m (або 15m) і надсилає сигнал, щойно він з'явиться.
"""
import logging
import threading
import time

logger = logging.getLogger(__name__)

# Секунди кожної хвилини, на яких робиться спроба (друга — якщо котирування запізнились).
ATTEMPT_SECONDS = (5, 25)


def target_close(now_ts: float, wait_min: int) -> int:
    """Epoch найближчого майбутнього закриття свічки wait_min хвилин."""
    step = int(wait_min) * 60
    return (int(now_ts) // step + 1) * step


def next_attempt(now_ts: float) -> float:
    base = int(now_ts) // 60 * 60
    for minute in (base, base + 60):
        for sec in ATTEMPT_SECONDS:
            if minute + sec > now_ts:
                return float(minute + sec)
    return float(base + 60 + ATTEMPT_SECONDS[0])


class ManualQueue:
    def __init__(self, clock=time.time, wait=None):
        self._clock = clock
        self._wait = wait or (lambda event, seconds: event.wait(seconds))
        self._lock = threading.Lock()
        self._jobs = {}

    def active(self, key) -> bool:
        with self._lock:
            return key in self._jobs

    def cancel(self, key) -> bool:
        with self._lock:
            event = self._jobs.pop(key, None)
        if event is None:
            return False
        event.set()
        return True

    def cancel_all(self):
        with self._lock:
            events, self._jobs = list(self._jobs.values()), {}
        for event in events:
            event.set()

    def run(self, key, wait_min: int, attempt, on_wait, on_done) -> bool:
        """
        attempt() -> (found: bool, text: str); on_wait(close_ts); on_done(found, text, waited).
        Блокує потік до результату. False — якщо для цього ключа вже йде очікування.
        """
        with self._lock:
            if key in self._jobs:
                return False
            event = self._jobs[key] = threading.Event()
        try:
            found, text = attempt()
            waited = False
            if not found and wait_min > 0 and not event.is_set():
                close_ts = target_close(self._clock(), wait_min)
                deadline = close_ts + max(ATTEMPT_SECONDS)
                waited = True
                on_wait(close_ts)
                while True:
                    when = next_attempt(self._clock())
                    if when > deadline:
                        break
                    self._wait(event, max(0.0, when - self._clock()))
                    if event.is_set():
                        return True
                    found, text = attempt()
                    if found:
                        break
            if not event.is_set():
                on_done(found, text, waited)
            return True
        finally:
            with self._lock:
                if self._jobs.get(key) is event:
                    del self._jobs[key]
