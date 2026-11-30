# Racio_1bot (Python)

Telegram-бот для бінарних опціонів на 21 forex-парі: 157+ стратегій, S/R-радар, quality gate, бектест/Lab, AI-розбір угод.

## Запуск

```bash
pip install -r requirements.txt
cp .env.example .env   # заповніть TELEGRAM_TOKEN, DATABASE_URL, ADMIN_IDS
python bot.py
```

Python 3.11+ (див. `runtime.txt`), БД — PostgreSQL.

## Що нового у v6.1

| Функція | Файл | Керування (.env) |
|---|---|---|
| Конфлюенс із лімітом на «родину» стратегій + режимне зважування (тренд/рейндж) | `strategy_engine.py` | `CONFLUENCE_FAMILY_CAP`, `CONFLUENCE_REGIME_WEIGHTING` |
| Живий S/R-фільтр (вето біля рівня, примітка-буст) | `sr_levels.py`, `bot.py` | `SR_LIVE_FILTER_ENABLED`, `SR_VETO_ATR`, `SR_BOOST_ATR` |
| Anti-Tilt (пауза автосканa після серії збитків; ручний скан не блокується) | `quality_gate.py`, `bot.py` | `ANTI_TILT_MAX_STREAK`, `ANTI_TILT_PAUSE_MIN` |
| Meta-ML (логістична регресія на live-угодах, вмикається сама лише якщо OOS краще за baseline) | `meta_filter.py`, `bot.py` | `META_FILTER_*` |
| Purged walk-forward (OOS@60% / OOS@75% з ембарго) у звітах бектесту | `backtest.py` | `WF_EMBARGO_MIN` |
| Команда `/health` | `bot.py` | — |

Усе вимикається через `.env`; нових залежностей немає.

## Тести

```bash
python -m unittest test_v6_filters
```
