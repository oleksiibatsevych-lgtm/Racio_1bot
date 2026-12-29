## V28.6 (2026-12-30)
- **Варіант C** у `live_v26_whitelist.json`: база (`стрік ≤ 6`) + `стрік 7–8` при `OOS ≥ 55%`, `OOS_N ≥ 30` та `ALL ≥ 54.05%` (**214** комбо, ALL `54.71%`, OOS `55.72%`).
- **Легкий потоковий бектест `XPR_*`** у `pipeline_backtest.py` (`_simulate_xpr_from_c5` по `5m` `close` для 21 пари, ~6 МБ RAM).
- **Послаблені пороги** для малоугодних стратегій (без `CP_CUP_HANDLE_15M`):
  - `reversion_engine.py`: `REV_RSI14` (`25/75`), `REV_BB3` (`RSI 35/65`), `REV_RSI7` (`20/80`).
  - `strategy_engine.py`: `CORE_PB_*` (`adx≥20`, `chop≤52`, `rsi7 50`), `CORE_MR_*` (`chop≥48`, `adx≤25`, `htf_rsi 30..70`, `bb 2.0σ`), `CRSI_*` (`15/85`), `KC_RSI_5M` (`l/h` прокол + `rsi14 32/68`), `STARC_*` (`1.8*ATR`, `rsi14 40/60`), `OSC_CONS_*` (`rsi7/stoch 30/70`).
  - `strategies_patterns_v3.py`: `INN_KALMAN_*` (`|z_k|≥1.5`, `rsi7 38/62`).
  - `channels_patterns.py`: `CP_CH_FLAT_*` (`|slope|<0.08`, `rsi 38/62`).
- Фікси `bot.py`: `_FakeUpdate.effective_message` + `callback_query=None` (кнопки `sys|*`), короткі підписи кнопок, авто-скидання `_RT_SETTINGS_CACHE` на `database.set_bot_setting`.

## V28.5 (2026-12-29)
- Повністю видалено 6 дослідницьких стратегій V28.4 (`strategies_v28_4_research.py`), які дали `0` проходжень на OOS-бектесті `365д` і створювали >411 тис. зайвих угод (реєстр `170 → 164`).
- Виправлено `PREFERRED_MODELS` у `ai_advisor.py` (прибрано неіснуючі `gemini-3.8/3.6/3.5`, замінено на `gemini-2.5-flash`, `gemini-2.5-flash-lite`, `gemini-2.0-flash`).
- Додано TTL-кеш `20 с` для `_get_runtime_settings()` (зменшує навантаження на PostgreSQL/Neon) та константи TTL `60 с` для кешів метаданих.
- У `Налаштування → Система і скидання` додано inline-кнопки для всіх команд: **🩺 Діагностика (`/health`)**, **🎯 Калібрування (`/calib`)**, **📤 Експорт CSV (`/export`)**, **🤖 AI Day Map (`/v20`)**; додано аліас `/diag`.
- Оновлено `README.md` (`164` стратегії) та додано пояснювальний коментар для `ADMIN_IDS` у `.env.example`.

## V28.4 (2026-12-28)
- Додано 6 нових строго каузальних стратегій у `strategies_v28_4_research.py` (реєстр 164 → 170, усі вимкнені за замовчуванням до OOS-бектесту):
  - `V2_PATTERN_SCORE_5M`, `V2_ATR_BREAK_5M`, `V2_VSA_ANOMALY_3M`, `V2_FRACTAL_DIM_5M`, `V2_HARMONIC_PRZ_15M`, `V2_FUZZY_MA_RSI_5M`.
- Оновлено `live_v26_whitelist.json` та `strategies_config.json` за результатами бектесту V28.3 (`365д`, `Dukascopy`, `WF ON`, `MTF ON`):
  - Фільтр: `Approved=YES`, `OOS_Total>=20`, `OOS_WR>=50.0%`, `MaxLossStreak<=6` (355 комбо) → дедуплікація за `(Pair, family)` зі збереженням найсильнішої стратегії в кожному принципі на пару (**204 комбо**, 21 пара, 77 активних, `ALL 54.19%`, `OOS 54.69%`, ~204 сирих входів/день).
  - Згенеровано 130 `confluence_weights` (`1.04..1.48`) і 141 `high_streak_combos`.
- Безпечні фікси в `v20_features.py` та `telegram_views.py` (`break_even_pct() = 50.0` не змінювався):
  - `Л5`: `threading.Lock` навколо `_SENT_NEWS_KEYS` (без `clear()` до завантаження БД).
  - `Л6`: розширено вікно `news-alert` до `5–30` хв.
  - `Л8`: `classify_pair_regime` мінімум `60` барів + повертає `UNKNOWN` замість `FLAT`.
  - `С13`: дедуплікація за `family` у `compute_signal_confidence()` при переданих `call_families`/`put_families`.
  - Дрібні захисти: `С1` (`cand.get`), `С3` (`ch_info.get`), `С4` (`pnl or 0`), `С5` (`big_digits` rounding), `С6` (`progress_bar(None)`), `С9` (RSS currency filter), `С21` (`load_ai_day_map` кеш на день).
- У `bot.py` прибрано захардкоджений підпис `154 стратегії` на кнопці бектесту (`len(STRATEGIES_META)`) і оновлено маркер авто-застосування whitelist на `live_v28_4_applied`.

# Changelog

## v28.3
- Виправлено `pipeline_backtest.py`: `bt_db_rows` тепер зберігає `max_loss_streak`, `oos_wins` та `oos_total` із `sel["pair_rows"]`, тож `high_streak_combos` і OOS-зважені ваги `confluence_weights` оновлюються коректно після кожного бектесту.
- Додано 3 індекси БД у `database.py` для `signals`: `(chat_id, created_at)`, `(status)`, `(ticker, strategy, status)`.
- Крок 1 модуляризації `bot.py`: винесено `SETTINGS_PRESETS`, `detect_preset()` і `compute_backtest_metadata()` у `bot_presets.py`.

## v28.2
- Статистика: прибрано довгий список «По стратегіях» — лишився загальний блок і Топ-5 / Низ-5 пар.
- Сигнал + графік об'єднані в одне повідомлення (фото з підписом картки, коли текст ≤950 символів).
- Результат угоди записується тихо прямо в картку сигналу (`edit_message_caption` / `edit_message_text`) без окремого reply-сповіщення.
- Назву пари в картці сигналу обгорнуто в `<code>...</code>` для копіювання в 1 дотик усередині Telegram.
- Пауза після серії невдач стала повністю ручною: бот надсилає статистику пари та кнопки «Поставити паузу» / «Залишити ON» (стан зберігається в `bot_settings`).

## v28.1
- Виправлено `ADR_STRETCH_5M` у лайві: додано кешоване завантаження денної історії `1d` (`1mo`, TTL `6г`) через `_get_daily_adr10()` із передачею у `df.attrs['adr10']`.
- Виправлено врахування неділі у `_daily_frame()`: недільні UTC-свічки об'єднуються з понеділком, тож `PDH/PDL` у понеділок бере повний день п'ятниці, а `ADR` не занижується.
- Виправлено `LONDON_FIX_5M`: імпульс тепер рахується строго до попередньої свічки (`c[i-1] - c[i-4]`, поріг `≥1.5×ATR`), а поточна виступає розворотною.
- Уточнено назву `POST_NEWS_SPIKE_5M`: явно зазначено, що це проксі-відкат після спайку `≥3×ATR`, а не календар новин.
- Видалено невикористовувану `lift_auto_disabled()` з `database.py`.

## v28
- Виправлено порядок у `bot.py`: `best_exp_min` / `FIX` / `DYN` підставляються перед `signal_gate.try_reserve()` (ліміт валютної експозиції враховує реальний час експірації).
- Додано 6 каузальних стратегій часу й рівнів (`strategies_v28_time_levels.py`, реєстр `158 → 164`, усі вимкнені за замовчуванням до бектесту).

## v27.4
- Виправлено: live і радар ігнорували експірацію, підібрану бектестом (`best_exp_min`).
- Авто-вимкнення: 48% (одноразово знімає блокування з WR ≥ 48%).
- Галочки стратегій зберігаються в БД і переживають передеплой.
- Whitelist і результат бектесту записуються однією транзакцією.

## v25
- Сліпий відбір сегментів (train-only критерії), позначка «оптимістично» для `oos57`.
- `BT_SPREAD_PIPS`: штраф входу в бектесті.
- Калібрування впевненості (`/calib`), збереження `confidence` та `exit_source` у `signals`.
- Виправлено порожнє зіставлення «Бот vs Вручну».
- Пул з'єднань БД; логування замість мовчазних винятків; синхронізація `.env.example`; тести й `tools/causality_check.py`.
