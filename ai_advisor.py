# -*- coding: utf-8 -*-
import logging
import os
import re
import threading
import time
from collections import deque

import requests

from config import normalize_pair_name

logger = logging.getLogger(__name__)

try:
    from google import genai as google_genai
    from google.genai import types as genai_types
    HAS_NEW_GENAI = True
except ImportError:
    google_genai = None
    genai_types = None
    HAS_NEW_GENAI = False

try:
    import google.generativeai as legacy_genai
    HAS_LEGACY_GENAI = True
except ImportError:
    legacy_genai = None
    HAS_LEGACY_GENAI = False

PREFERRED_MODELS = ["gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite", "gemini-2.5-flash-lite"]
SKIP_MODEL_WORDS = ("image", "tts", "live", "embedding", "aqa", "thinking", "exp", "learnlm", "gemma", "robotics", "audio")


class RateLimiter:
    def __init__(self, max_calls: int):
        self.max_calls = max_calls
        self._calls = deque()
        self._lock = threading.Lock()

    def try_acquire(self) -> bool:
        now = time.time()
        with self._lock:
            while self._calls and now - self._calls[0] > 60:
                self._calls.popleft()
            if len(self._calls) >= self.max_calls:
                return False
            self._calls.append(now)
            return True


def classify_error(e: Exception) -> tuple:
    name, text = type(e).__name__, str(e)
    low = text.lower()
    if "ResourceExhausted" in name or "429" in text or "quota" in low or "rate limit" in low:
        m = re.search(r"retry in ([\d.]+)s", low)
        wait = int(float(m.group(1))) + 1 if m else 60
        return "quota", "ліміт запитів Gemini (429)", max(30, min(wait, 600))
    if "NotFound" in name or "404" in text or "is not found" in low:
        return "notfound", "модель недоступна (404)", 3600
    if "PermissionDenied" in name or "Unauthenticated" in name or "API key" in text or "403" in text or "401" in text:
        return "auth", "проблема з API-ключем (401/403)", 600
    if "DeadlineExceeded" in name or "timeout" in low or "timed out" in low:
        return "timeout", "таймаут відповіді", 20
    if "ServiceUnavailable" in name or "503" in text or "overloaded" in low:
        return "overload", "модель перевантажена (503)", 30
    return "other", f"{name}: {text[:80]}", 30


class AIAdvisor:
    def __init__(self):
        self.api_key = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GEMINI_KEY") or "").strip() or None
        self.openrouter_key = (os.environ.get("OPENROUTER_API_KEY") or "").strip() or None
        self.openrouter_model = (os.environ.get("OPENROUTER_MODEL") or "").strip()
        self.rate = RateLimiter(int(os.environ.get("AI_MAX_CALLS_PER_MIN", "8")))
        self.timeout = int(os.environ.get("AI_TIMEOUT", "25"))
        self._cooldown = {}
        self.last_status = "ще не викликався"
        self._client = None
        self._chat_lock = threading.Lock()
        self._chat_histories = {}

        if self.api_key:
            if HAS_NEW_GENAI:
                self._client = google_genai.Client(api_key=self.api_key)
            elif HAS_LEGACY_GENAI:
                legacy_genai.configure(api_key=self.api_key)

    def get_available_models(self) -> list:
        if not self.api_key:
            return PREFERRED_MODELS[:1]
        cached = getattr(self, "_models_cache", None)
        if cached and time.time() - cached[0] < 3600:
            return cached[1]
        env_list = [m.strip() for m in os.environ.get("AI_MODELS", "").split(",") if m.strip()]
        wanted = env_list or PREFERRED_MODELS
        try:
            avail = []
            if HAS_NEW_GENAI and self._client is not None:
                for m in self._client.models.list():
                    name = (getattr(m, "name", "") or "").replace("models/", "")
                    actions = getattr(m, "supported_actions", None) or []
                    if name and (not actions or "generateContent" in actions):
                        avail.append(name)
            elif HAS_LEGACY_GENAI:
                for m in legacy_genai.list_models():
                    if "generateContent" in m.supported_generation_methods:
                        avail.append(m.name.replace("models/", ""))
            chosen = [m for m in wanted if m in avail]
            if not chosen and avail:
                chosen = [
                    m for m in sorted(avail)
                    if m.startswith("gemini") and ("flash" in m or "pro" in m)
                    and not any(w in m for w in SKIP_MODEL_WORDS)
                ]
                chosen.sort(key=lambda n: (0 if "3.8" in n else (1 if "flash" in n else 2), n))
            chosen = chosen[:3] or wanted
            self._models_cache = (time.time(), chosen)
            return chosen
        except Exception as e:
            logger.warning(f"⚠️ Не вдалося отримати список моделей Gemini: {e}")
            return wanted

    def _call_openrouter_fallback(self, prompt: str) -> str | None:
        if not self.openrouter_key or not self.openrouter_model:
            return None
        try:
            resp = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.openrouter_key}",
                    "Content-Type": "application/json",
                },
                json={"model": self.openrouter_model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 350},
                timeout=self.timeout,
            )
            if resp.status_code == 200:
                data = resp.json()
                txt = data["choices"][0]["message"]["content"]
                if txt:
                    self.last_status = f"OK via OpenRouter ({self.openrouter_model})"
                    return txt.strip()
        except Exception as e:
            logger.warning(f"OpenRouter fallback помилка: {e}")
        return None

    def _generate_text(self, prompt: str, max_tokens: int = 420) -> str:
        if not self.rate.try_acquire():
            self.last_status = "rate_limited_local"
            return "⚠️ Ліміт запитів ШІ на хвилину вичерпано, спробуйте пізніше."

        reasons = []
        if self.api_key and (HAS_NEW_GENAI or HAS_LEGACY_GENAI):
            for model_name in self.get_available_models():
                if self._cooldown.get(model_name, 0) > time.time():
                    reasons.append(f"{model_name}: охолодження")
                    continue
                try:
                    if HAS_NEW_GENAI and self._client is not None:
                        cfg_kwargs = {"max_output_tokens": max_tokens}
                        if hasattr(genai_types, "ThinkingConfig") and model_name.startswith("gemini-3"):
                            cfg_kwargs["thinking_config"] = genai_types.ThinkingConfig(thinking_level="LOW")
                        response = self._client.models.generate_content(
                            model=model_name,
                            contents=prompt,
                            config=genai_types.GenerateContentConfig(**cfg_kwargs),
                        )
                    else:
                        model = legacy_genai.GenerativeModel(model_name)
                        response = model.generate_content(prompt, request_options={"timeout": self.timeout})

                    text = getattr(response, "text", None)
                    if text:
                        self.last_status = f"OK ({model_name})"
                        return text.strip()
                except Exception as e:
                    code, human, cool = classify_error(e)
                    self._cooldown[model_name] = time.time() + cool
                    reasons.append(f"{model_name}: {human}")
                    self.last_status = f"err:{code}:{model_name}"

        or_reply = self._call_openrouter_fallback(prompt)
        if or_reply:
            return or_reply

        return "⚠️ Не вдалося отримати звіт від ШІ: " + ("; ".join(reasons[:3]) or "ШІ не налаштовано")

    def _generate_multimodal(self, prompt: str, img_bytes: bytes, mime_type: str = "image/jpeg", max_tokens: int = 520) -> str:
        if not self.api_key or not (HAS_NEW_GENAI and self._client is not None):
            return "⚠️ Аналіз скріншотів потребує активного GEMINI_API_KEY та google-genai."
        if not self.rate.try_acquire():
            self.last_status = "rate_limited_local"
            return "⚠️ Ліміт запитів ШІ на хвилину вичерпано, спробуйте за хвилину."

        reasons = []
        img_part = genai_types.Part.from_bytes(data=img_bytes, mime_type=mime_type)
        for model_name in self.get_available_models():
            if self._cooldown.get(model_name, 0) > time.time():
                reasons.append(f"{model_name}: охолодження")
                continue
            try:
                cfg_kwargs = {"max_output_tokens": max_tokens}
                if hasattr(genai_types, "ThinkingConfig") and model_name.startswith("gemini-3"):
                    cfg_kwargs["thinking_config"] = genai_types.ThinkingConfig(thinking_level="LOW")
                response = self._client.models.generate_content(
                    model=model_name,
                    contents=[prompt, img_part],
                    config=genai_types.GenerateContentConfig(**cfg_kwargs),
                )
                text = getattr(response, "text", None)
                if text:
                    self.last_status = f"OK ({model_name})"
                    return text.strip()
            except Exception as e:
                code, human, cool = classify_error(e)
                self._cooldown[model_name] = time.time() + cool
                reasons.append(f"{model_name}: {human}")
                self.last_status = f"err:{code}:{model_name}"
        return "⚠️ Не вдалося проаналізувати скріншот: " + ("; ".join(reasons[:3]) or "помилка моделі")

    def evaluate_closed_trade(self, sig_data: dict) -> str:
        if (not self.api_key and not (self.openrouter_key and self.openrouter_model)) or not sig_data:
            self.last_status = "disabled_or_no_data"
            return "ШІ вимкнено або даних недостатньо."

        pair = normalize_pair_name(sig_data.get("ticker")) or sig_data.get("ticker")
        is_jpy = "JPY" in str(pair)
        pips_raw = sig_data.get("pips")
        entry_p = sig_data.get("entry_price")
        exit_p = sig_data.get("exit_price")
        if entry_p is not None and exit_p is not None:
            mult = 1000.0 if is_jpy else 100000.0
            diff = float(exit_p) - float(entry_p)
            if str(sig_data.get("signal_type", "")).upper() == "PUT":
                diff = -diff
            pts_str = f"{diff * mult:+.1f} пунктів БО ({diff * mult / 10:+.1f} піпсів)"
        elif pips_raw is not None:
            pts_str = f"{float(pips_raw):+.1f} пунктів БО"
        else:
            pts_str = "невідомо"

        context_lines = []
        for label, key in [
            ("CHOP", "chop"),
            ("ADX", "adx"),
            ("RSI", "rsi"),
            ("Сесія", "session"),
            ("HTF 15m/60m", "htf_summary"),
            ("Рівні S/R", "sr_context"),
            ("Траєкторія під час угоди (MFE/MAE)", "price_path_summary"),
            ("Новини", "news_note"),
        ]:
            val = sig_data.get(key)
            if val is not None and str(val).strip():
                context_lines.append(f"{label}: {val}")

        ctx_block = "\n".join(context_lines) if context_lines else "Додаткові ринкові метрики (свічки/S&R/новини) не передано."

        prompt = (
            "Проведи стислий технічний розбір закритої угоди на бінарних опціонах (3–4 речення українською).\n"
            f"Пара: {pair} | Напрямок: {sig_data.get('signal_type')}\n"
            f"Вхід: {entry_p} -> Вихід: {exit_p}\n"
            f"Результат: {sig_data.get('result')} ({pts_str})\n"
            f"Експірація: {sig_data.get('expiration_mins')} хв | Внутрішній код: {sig_data.get('strategy')}\n"
            f"{ctx_block}\n\n"
            "Правила: спирайся виключно на наведені цифри. Якщо немає траєкторії свічок, S&R чи новин, прямо вкажи, яких даних бракує для висновку про таймінг чи рівень. Не вигадуй причини й не обіцяй прибутковість."
        )
        return self._generate_text(prompt)

    def evaluate_journal_batch(self, batch_summary: dict) -> str:
        if (not self.api_key and not (self.openrouter_key and self.openrouter_model)) or not batch_summary:
            return "Недостатньо даних або ШІ вимкнено."
        prompt = (
            "Проаналізуй зведену статистику журналу закритих угод бінарного бота (5–6 коротких пунктів українською).\n"
            f"Зведені дані:\n{batch_summary}\n\n"
            "Виділи: 1) найслабші пари або сесії, 2) ознаки невідповідності режиму CHOP/ADX, "
            "3) практичні рекомендації для налаштування фільтрів без перенавчання."
        )
        return self._generate_text(prompt)


    def chat_with_context(self, chat_id, user_text: str, bot_context: str = "") -> str:
        if not self.api_key and not (self.openrouter_key and self.openrouter_model):
            return "⚠️ ШІ-помічник зараз вимкнений (не задано GEMINI_API_KEY)."
        with self._chat_lock:
            hist = list(self._chat_histories.get(chat_id, []))
        hist_block = ""
        if hist:
            hist_block = "Попередній діалог:\n" + "\n".join(f"{r}: {t}" for r, t in hist[-6:]) + "\n\n"
        ctx_block = f"Поточний контекст із бота:\n{bot_context}\n\n" if bot_context else ""
        prompt = (
            "Ти — дружній, тверезий ШІ-помічник і коуч із трейдингу в Telegram-боті Racio_1bot (бінарні опціони / FX).\n"
            "Відповідай простою українською мовою без складного жаргону (4–6 коротких речень або стислих пунктів).\n"
            "Правила:\n"
            "1) Якщо користувач нервує, злиться або хоче відігратися після мінусів — працюй як анти-тілт психолог: "
            "підтримай, нагадай не подвоювати ставку (без мартінгейлу) і запропонуй коротку паузу.\n"
            "2) Спирайся лише на факти з контексту бота, не вигадуй цін або гарантованого прибутку.\n"
            "3) Якщо питання про торгові поняття (рівні, експірація, коридор, тренд) — пояснюй як для новачка.\n\n"
            f"{ctx_block}{hist_block}"
            f"Користувач пише: {user_text.strip()}"
        )
        reply = self._generate_text(prompt, max_tokens=480)
        if not reply.startswith("⚠️"):
            with self._chat_lock:
                dq = self._chat_histories.setdefault(chat_id, deque(maxlen=6))
                dq.append(("Користувач", user_text.strip()[:300]))
                dq.append(("ШІ", reply[:450]))
        return reply

    def analyze_chart_image(self, img_bytes: bytes, caption: str = "", radar_context: str = "") -> str:
        cap_block = f"Коментар користувача до скріншоту: {caption.strip()}\n" if caption and caption.strip() else ""
        rad_block = f"\nЖиві дані з Радару бота (обов'язково врахуй у висновку):\n{radar_context}\n" if radar_context else ""
        prompt = (
            "Проаналізуй скріншот графіка з телефону для торгівлі бінарними опціонами / FX.\n"
            "Відповідай українською мовою, максимально зрозуміло для новачка, структуровано й коротко:\n"
            "👉 Дія: ВГОРУ (CALL ↑) або ВНИЗ (PUT ↓) або ЧЕКАТИ (якщо входу немає)\n"
            "⏳ Орієнтовна експірація: (вкажи час залежно від таймфрейму на графіку, або «—» якщо ЧЕКАТИ)\n"
            "📌 Чому саме так: (2–3 короткі пункти: загальний тренд, форма останніх свічок, рівні підтримки/опору чи індикатори на скріні)\n"
            "⚠️ Ризики: (на що звернути увагу: вузький коридор, новини з Радару, вхід проти тренду тощо)\n\n"
            "Правила: не обіцяй 100% результату; якщо на графіку хаос або нечітка картина — чесно радь ЧЕКАТИ.\n"
            f"{cap_block}{rad_block}"
        )
        return self._generate_multimodal(prompt, img_bytes, mime_type="image/jpeg", max_tokens=540)

    def anti_tilt_coach(self, pair_name: str, streak: int, today_stats: str = "") -> str:
        if not self.api_key and not (self.openrouter_key and self.openrouter_model):
            return "Зроби невелику паузу, попий води й не намагайся одразу відігратися збільшенням суми."
        prompt = (
            f"Користувач щойно отримав {streak} мінуси поспіль по парі {pair_name}, бот поставив пару на паузу.\n"
            f"Статистика за сьогодні: {today_stats or 'немає даних'}.\n"
            "Напиши 2–3 короткі, спокійні підтримуючі речення українською: нагадай не відігруватися, не підвищувати ставку і спокійно перечекати охолодження."
        )
        res = self._generate_text(prompt, max_tokens=200)
        if res.startswith("⚠️"):
            return "Зроби паузу 15–30 хв, не подвоюй ставку та не намагайся одразу відігратися — ринок нікуди не втече."
        return res

    def explain_radar_simple(self, pair_name: str, radar_text: str) -> str:
        if not self.api_key and not (self.openrouter_key and self.openrouter_model):
            return "⚠️ ШІ зараз вимкнений (не задано GEMINI_API_KEY)."
        prompt = (
            f"Переклади дані Радару по парі {pair_name} на просту людську мову для новачка (3–4 короткі речення українською).\n"
            "Поясни: 1) що зараз робить ціна, 2) чому бот радить заходити або чекати, 3) де головний ризик.\n"
            f"Дані Радару:\n{radar_text}"
        )
        return self._generate_text(prompt, max_tokens=320)


    def build_morning_day_map(self, pair_states: dict, news_items: list, macro_label: str = "") -> dict:
        """Synthesize morning AI day map and return {'summary': str, 'mute_pairs': list[str]}."""
        storm_pairs = sorted([p for p, st in (pair_states or {}).items() if str(st).upper() == "STORM"])
        flat_pairs = sorted([p for p, st in (pair_states or {}).items() if str(st).upper() == "FLAT"])
        trend_pairs = sorted([p for p, st in (pair_states or {}).items() if str(st).upper() == "TREND"])
        # Default rule-based auto-mute: STORM pairs + pairs with high-impact news in nearest text
        default_mute = list(storm_pairs)
        summary_lines = [
            f"Фон: {macro_label or 'Нейтральний'}",
            f"• Флет ({len(flat_pairs)}): {', '.join(flat_pairs[:6]) or '—'} — підходять CLASSIC_FLAT_1M, VALUE_CH",
            f"• Тренд ({len(trend_pairs)}): {', '.join(trend_pairs[:6]) or '—'} — підходять CLASSIC_TREND_5M, EMA_RIB_5M",
            f"• Шторм / авто-пауза ({len(default_mute)}): {', '.join(default_mute) or 'немає'}",
        ]
        fallback = {"summary": "\n".join(summary_lines), "mute_pairs": default_mute}
        if not self.api_key and not (self.openrouter_key and self.openrouter_model):
            return fallback
        try:
            prompt = (
                "Склади дуже коротку ранкову карту дня для FX-трейдера українською (до 5 коротких рядків, без води).\n"
                f"Макрофон: {macro_label or 'Нейтральний'}\n"
                f"Флет: {', '.join(flat_pairs) or 'немає'}\n"
                f"Тренд: {', '.join(trend_pairs) or 'немає'}\n"
                f"Шторм (авто-вимкнено): {', '.join(storm_pairs) or 'немає'}\n"
                f"Важливі новини: {'; '.join(str(x) for x in (news_items or [])[:5]) or 'немає'}\n"
                "Скажи, де краще шукати флет, де тренд, а які пари сьогодні краще пропустити."
            )
            res = self._generate_text(prompt, max_tokens=260)
            if res and not res.startswith("⚠️"):
                return {"summary": res.strip(), "mute_pairs": default_mute}
        except Exception:
            pass
        return fallback

    def explain_signal_brief(self, pair_name: str, strategy: str, direction: str, context_text: str = "") -> str:
        """1-2 crisp sentences explaining signal context in plain Ukrainian."""
        if not self.api_key and not (self.openrouter_key and self.openrouter_model):
            return ""
        try:
            prompt = (
                f"Поясни сигнал {pair_name} {direction} ({strategy}) у 1–2 короткі речення українською для трейдера.\n"
                f"Контекст: {context_text}\n"
                "Без обіцянок, лише суть: що зійшлося і на що звернути увагу."
            )
            res = self._generate_text(prompt, max_tokens=140)
            if res and not res.startswith("⚠️"):
                return res.strip()
        except Exception:
            pass
        return ""

    def audit_journal_cycle(self, cycle_stats: dict, bot_vs_manual: dict | None = None) -> str:
        """Return 3 concise actionable takeaways from the current ramp cycle & journal."""
        if not self.api_key and not (self.openrouter_key and self.openrouter_model):
            return "⚠️ ШІ вимкнений (не задано GEMINI_API_KEY)."
        bvm = bot_vs_manual or {}
        b_info = bvm.get("bot") or {}
        m_info = bvm.get("manual") or {}
        prompt = (
            "Зроби короткий жорсткий аудит циклу розгону українською — рівно 3 пункти по 1–2 речення, без води.\n"
            f"Цикл: угод={cycle_stats.get('total')}, WR={cycle_stats.get('wr')}%, PnL={cycle_stats.get('net_pnl')}, "
            f"PF={cycle_stats.get('pf')}, макс. серія мінусів={cycle_stats.get('max_loss_streak')}, "
            f"найкращий день={cycle_stats.get('best_day')}, найгірший день={cycle_stats.get('worst_day')}.\n"
            f"За сигналами бота: {b_info.get('total', 0)} уг., WR={b_info.get('wr', 0)}%, PnL={b_info.get('pnl', 0)}.\n"
            f"Вручну: {m_info.get('total', 0)} уг., WR={m_info.get('wr', 0)}%, PnL={m_info.get('pnl', 0)}."
        )
        return self._generate_text(prompt, max_tokens=300)

    def analyze_upcoming_news(
        self,
        event_title: str,
        currency: str,
        forecast: str = "",
        previous: str = "",
        mins_left: int = 10,
        headlines: list[str] | None = None,
        macro_label: str = "",
        pair_contexts: list[str] | None = None,
    ) -> str:
        """Deep pre-news AI analysis & 2-scenario forecast ~10 min before high-impact release."""
        hl_txt = "; ".join(str(x) for x in (headlines or [])[:8]) or "немає свіжих RSS-заголовків"
        pc_txt = "\n".join(str(x) for x in (pair_contexts or [])[:8]) or "немає даних по парах"
        if not self.api_key and not (self.openrouter_key and self.openrouter_model):
            return (
                f"Очікування: прогноз={forecast or '—'}, попереднє={previous or '—'}.\n"
                f"Макрофон: {macro_label or 'Нейтральний'}.\n"
                "Сценарій А (вище прогнозу): підвищений імпульс у бік валюти новини.\n"
                "Сценарій Б (нижче прогнозу): дзеркальний відкіт / тиск на валюту.\n"
                "Порада: уникайте входів за 10–15 хв до та після релізу через шпильки та розширення спредів."
            )
        prompt = (
            f"Ти FX-аналітик. До важливої новини ~{int(round(mins_left))} хв. "
            "Дай чіткий структурований аналіз українською (до 10 коротких рядків, без води):\n"
            f"Новина: {event_title} ({currency})\n"
            f"Прогноз: {forecast or '—'} | Попереднє: {previous or '—'}\n"
            f"Макрофон (DXY/Gold/S&P500): {macro_label or 'Нейтральний'}\n"
            f"Свіжі заголовки: {hl_txt}\n"
            f"Стан зачеплених пар:\n{pc_txt}\n"
            "Обов'язково вкажи:\n"
            "1) Суть і настрій ринку прямо зараз;\n"
            "2) Сценарій А (якщо факт > прогнозу) — куди підуть зачеплені пари;\n"
            "3) Сценарій Б (якщо факт < прогнозу) — дзеркальний рух;\n"
            "4) Практичну пораду для бінарних опціонів (які пари пропустити або скільки перечекати).\n"
            "СУВОРЕ ПРАВИЛО: якщо Прогноз або Попереднє вказані як «—», КАТЕГОРИЧНО заборонено вигадувати чи згадувати будь-які вигадані цифри; прямо напиши, що значення не опубліковане в календарі."
        )
        res = self._generate_text(prompt, max_tokens=420)
        return res.strip() if res else ""


ai_advisor_instance = AIAdvisor()
