# -*- coding: utf-8 -*-
import logging
import os
import threading
import time
import psycopg2
from psycopg2.extras import RealDictCursor

from config import (
    AUTO_DISABLE_MIN_BT_GLOBAL,
    AUTO_DISABLE_MIN_BT_PAIR,
    AUTO_DISABLE_MIN_LIVE_GLOBAL,
    AUTO_DISABLE_MIN_LIVE_PAIR,
    AUTO_DISABLE_WR_THRESHOLD,
    DATABASE_URL,
    _sanitize_database_url,
    normalize_pair_name,
)

logger = logging.getLogger(__name__)

_STATUS_LOCK = threading.Lock()
_STATUS_CACHE = {}
_BULK_CACHE_TS = 0.0
_STATUS_TTL_SEC = 60

_SETTINGS_LOCK = threading.Lock()
_BOT_SETTINGS_CACHE = {}
_BOT_SETTINGS_TS = 0.0
_MUTE_MEM = {}


def clear_in_memory_caches():
    global _BULK_CACHE_TS, _BOT_SETTINGS_TS
    with _STATUS_LOCK:
        _STATUS_CACHE.clear()
        _BULK_CACHE_TS = 0.0
    with _SETTINGS_LOCK:
        _BOT_SETTINGS_CACHE.clear()
        _MUTE_MEM.clear()
        _BOT_SETTINGS_TS = 0.0


_POOL = None
_POOL_LOCK = threading.Lock()
DB_POOL_MAX = int(os.environ.get("DB_POOL_MAX", "8"))


class _PooledConn:
    """Обгортка: .close() повертає з'єднання в пул (решта викликів — як у psycopg2)."""

    def __init__(self, pool, conn):
        object.__setattr__(self, "_pool", pool)
        object.__setattr__(self, "_conn", conn)
        object.__setattr__(self, "_released", False)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_conn"), name)

    def __setattr__(self, name, value):
        setattr(object.__getattribute__(self, "_conn"), name, value)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        conn = object.__getattribute__(self, "_conn")
        try:
            conn.commit() if exc_type is None else conn.rollback()
        except Exception:
            pass
        return False

    def close(self):
        if object.__getattribute__(self, "_released"):
            return
        object.__setattr__(self, "_released", True)
        pool, conn = object.__getattribute__(self, "_pool"), object.__getattribute__(self, "_conn")
        try:
            if conn.closed:
                pool.putconn(conn, close=True)
                return
            try:
                conn.rollback()  # скидаємо незавершену транзакцію перед поверненням у пул
            except Exception:
                pool.putconn(conn, close=True)
                return
            pool.putconn(conn)
        except Exception:
            pass


def _get_pool():
    global _POOL
    if _POOL is None:
        with _POOL_LOCK:
            if _POOL is None:
                from psycopg2.pool import ThreadedConnectionPool
                _POOL = ThreadedConnectionPool(1, max(2, DB_POOL_MAX), _sanitize_database_url(DATABASE_URL))
    return _POOL


def get_connection():
    """Пул з'єднань (серверні Postgres на кшталт Neon рвуть неактивні сесії — тому перевіряємо живість)."""
    if not DATABASE_URL:
        raise ValueError("DATABASE_URL не вказано у змінних оточення!")
    if os.environ.get("DB_POOL_DISABLED", "").lower() in ("1", "true", "yes"):
        return psycopg2.connect(_sanitize_database_url(DATABASE_URL))
    pool = _get_pool()
    for _ in range(3):
        try:
            conn = pool.getconn()
        except Exception:  # пул вичерпано — тимчасове пряме з'єднання, щоб не блокувати потоки
            break
        try:
            if conn.closed:
                raise psycopg2.OperationalError("closed")
            with conn.cursor() as cur:
                cur.execute("SELECT 1;")
            conn.rollback()
            return _PooledConn(pool, conn)
        except Exception:
            try:
                pool.putconn(conn, close=True)
            except Exception:
                pass
    return psycopg2.connect(_sanitize_database_url(DATABASE_URL))


def init_db():
    conn = None
    try:
        conn = get_connection()
        with conn.cursor() as cursor:
            cursor.execute("CREATE TABLE IF NOT EXISTS users (user_id BIGINT PRIMARY KEY, username VARCHAR(255), auto_scan BOOLEAN DEFAULT FALSE, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP);")
            cursor.execute("ALTER TABLE users ADD COLUMN IF NOT EXISTS auto_scan BOOLEAN DEFAULT FALSE;")
            cursor.execute("ALTER TABLE signals ADD COLUMN IF NOT EXISTS confidence INT;")
            cursor.execute("ALTER TABLE signals ADD COLUMN IF NOT EXISTS exit_source VARCHAR(20);")
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS signals (
                    id SERIAL PRIMARY KEY, chat_id BIGINT, message_id BIGINT, ticker VARCHAR(50),
                    signal_type VARCHAR(10), entry_price NUMERIC, primary_tf VARCHAR(10), score INT,
                    expiration_mins INT, timestamp_str VARCHAR(50), status VARCHAR(20) DEFAULT 'PENDING',
                    result VARCHAR(10), exit_price NUMERIC, pips DOUBLE PRECISION, message_text TEXT,
                    rsi NUMERIC, adx NUMERIC, bb_width NUMERIC, session_code INT, hour INT,
                    divergence VARCHAR(50), dist_pivot NUMERIC, volatility_ratio NUMERIC,
                    wick_ratio NUMERIC, ema_dist NUMERIC, strategy VARCHAR(50), ai_review TEXT,
                    expires_at TIMESTAMP, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)
            cursor.execute("ALTER TABLE signals ADD COLUMN IF NOT EXISTS strategy VARCHAR(50);")
            cursor.execute("ALTER TABLE signals ADD COLUMN IF NOT EXISTS ai_review TEXT;")
            cursor.execute("ALTER TABLE signals ADD COLUMN IF NOT EXISTS expires_at TIMESTAMP;")
            cursor.execute("ALTER TABLE signals ADD COLUMN IF NOT EXISTS preset_name VARCHAR(32);")
            cursor.execute("ALTER TABLE signals ADD COLUMN IF NOT EXISTS exp_mode VARCHAR(16);")
            cursor.execute("ALTER TABLE signals ALTER COLUMN pips TYPE DOUBLE PRECISION USING pips::double precision;")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_signals_chat_created ON signals (chat_id, created_at);")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_signals_status ON signals (status);")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_signals_ticker_strategy_status ON signals (ticker, strategy, status);")
            cursor.execute("CREATE TABLE IF NOT EXISTS pair_strategy_settings (pair_name VARCHAR(50), strategy_key VARCHAR(50), is_active BOOLEAN DEFAULT TRUE, PRIMARY KEY (pair_name, strategy_key));")
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS strategy_auto_status (
                    scope_type VARCHAR(10) NOT NULL, pair_name VARCHAR(50) NOT NULL, strategy_key VARCHAR(50) NOT NULL,
                    is_auto_disabled BOOLEAN DEFAULT FALSE, source VARCHAR(20), wins INT DEFAULT 0, total INT DEFAULT 0,
                    win_rate NUMERIC DEFAULT 0, reason TEXT, reset_after_signal_id BIGINT DEFAULT 0,
                    manual_override BOOLEAN DEFAULT FALSE, updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (scope_type, pair_name, strategy_key)
                );
            """)
            cursor.execute("CREATE TABLE IF NOT EXISTS backtest_results (pair_name VARCHAR(50) NOT NULL, strategy_key VARCHAR(50) NOT NULL, wins INT NOT NULL DEFAULT 0, total INT NOT NULL DEFAULT 0, win_rate NUMERIC NOT NULL DEFAULT 0, updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP, PRIMARY KEY (pair_name, strategy_key));")
            cursor.execute("CREATE TABLE IF NOT EXISTS bot_settings (setting_key VARCHAR(64) PRIMARY KEY, setting_value TEXT NOT NULL, updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP);")
            cursor.execute("CREATE TABLE IF NOT EXISTS filtered_logs (id SERIAL PRIMARY KEY, chat_id BIGINT, log_text TEXT, timestamp REAL);")
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS shadow_signals (
                    id SERIAL PRIMARY KEY,
                    ts_open DOUBLE PRECISION NOT NULL,
                    ts_close DOUBLE PRECISION NOT NULL,
                    pair_name VARCHAR(32) NOT NULL,
                    ticker VARCHAR(64),
                    strategy_key VARCHAR(64) NOT NULL,
                    direction VARCHAR(8) NOT NULL,
                    entry_price DOUBLE PRECISION NOT NULL,
                    exit_price DOUBLE PRECISION,
                    exp_min INT NOT NULL,
                    reason VARCHAR(40) NOT NULL,
                    status VARCHAR(16) NOT NULL DEFAULT 'OPEN',
                    result VARCHAR(16)
                );
            """)
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_shadow_status_close ON shadow_signals (status, ts_close);")
            cursor.execute("CREATE TABLE IF NOT EXISTS system_prompts (prompt_key VARCHAR(100) PRIMARY KEY, prompt_text TEXT);")
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS journal_trades (
                    trade_uuid VARCHAR(100) PRIMARY KEY,
                    user_id BIGINT NOT NULL,
                    direction VARCHAR(16),
                    expiry VARCHAR(24),
                    expiry_sec INT DEFAULT 0,
                    asset VARCHAR(64),
                    is_otc BOOLEAN DEFAULT FALSE,
                    open_time TIMESTAMP,
                    close_time TIMESTAMP,
                    open_price DOUBLE PRECISION,
                    close_price DOUBLE PRECISION,
                    stake DOUBLE PRECISION DEFAULT 0,
                    profit DOUBLE PRECISION DEFAULT 0,
                    currency VARCHAR(16) DEFAULT '$',
                    session_id VARCHAR(64),
                    imported_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS journal_settings (
                    user_id BIGINT PRIMARY KEY,
                    deposit_start DOUBLE PRECISION DEFAULT 0,
                    deposit_currency VARCHAR(16) DEFAULT '$',
                    goal_amount DOUBLE PRECISION DEFAULT 0,
                    goal_pct DOUBLE PRECISION DEFAULT 0,
                    reminder_enabled BOOLEAN DEFAULT TRUE,
                    reminder_hour INT DEFAULT 21,
                    reminder_minute INT DEFAULT 0,
                    last_reminder_date VARCHAR(16),
                    cycle_started_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS journal_adjustments (
                    id SERIAL PRIMARY KEY,
                    user_id BIGINT NOT NULL,
                    adj_type VARCHAR(24) NOT NULL,
                    amount DOUBLE PRECISION DEFAULT 0,
                    note TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)
            cursor.execute("ALTER TABLE journal_settings ADD COLUMN IF NOT EXISTS ramp_plan_json TEXT;")
            cursor.execute("UPDATE signals SET status = 'PENDING' WHERE status = 'PROCESSING';")
        conn.commit()
    except Exception as e:
        logger.error(f"⚠️ Помилка ініціалізації БД: {e}")
        if conn is not None:
            try:
                conn.rollback()
            except Exception:
                pass
    finally:
        if conn is not None:
            conn.close()


def register_user(user_id, username=None):
    conn = None
    try:
        conn = get_connection()
        with conn.cursor() as cursor:
            cursor.execute("INSERT INTO users (user_id, username) VALUES (%s, %s) ON CONFLICT (user_id) DO UPDATE SET username = COALESCE(EXCLUDED.username, users.username);", (user_id, username))
        conn.commit()
    except Exception as e:
        logger.error(f"⚠️ Помилка реєстрації користувача: {e}")
    finally:
        if conn is not None:
            conn.close()


def set_user_autoscan(user_id, enabled: bool):
    conn = None
    try:
        conn = get_connection()
        with conn.cursor() as cursor:
            cursor.execute("INSERT INTO users (user_id, auto_scan) VALUES (%s, %s) ON CONFLICT (user_id) DO UPDATE SET auto_scan = EXCLUDED.auto_scan;", (user_id, bool(enabled)))
        conn.commit()
    except Exception as e:
        logger.error(f"⚠️ Помилка збереження автоскану: {e}")
    finally:
        if conn is not None:
            conn.close()


def get_autoscan_chats() -> set[int]:
    conn = None
    try:
        conn = get_connection()
        with conn.cursor() as cursor:
            cursor.execute("SELECT user_id FROM users WHERE auto_scan = TRUE;")
            return {int(r[0]) for r in cursor.fetchall()}
    except Exception:
        return set()
    finally:
        if conn is not None:
            conn.close()


def get_all_bot_settings() -> dict[str, str]:
    global _BOT_SETTINGS_TS
    now = time.time()
    with _SETTINGS_LOCK:
        if now - _BOT_SETTINGS_TS < 60:
            return dict(_BOT_SETTINGS_CACHE)
        conn = None
        try:
            conn = get_connection()
            with conn.cursor() as cursor:
                cursor.execute("SELECT setting_key, setting_value FROM bot_settings;")
                rows = cursor.fetchall()
            _BOT_SETTINGS_CACHE.clear()
            for k, v in rows:
                _BOT_SETTINGS_CACHE[str(k)] = str(v)
            _BOT_SETTINGS_TS = time.time()
        except Exception:
            _BOT_SETTINGS_TS = time.time()
        finally:
            if conn is not None:
                conn.close()
        return dict(_BOT_SETTINGS_CACHE)


def get_bot_setting(key: str, default=None):
    return get_all_bot_settings().get(key, default)


def set_bot_setting(key: str, value):
    global _BOT_SETTINGS_TS
    val_str = str(value)
    with _SETTINGS_LOCK:
        _BOT_SETTINGS_CACHE[str(key)] = val_str
        _BOT_SETTINGS_TS = time.time()
    conn = None
    try:
        conn = get_connection()
        with conn.cursor() as cursor:
            cursor.execute(
                "INSERT INTO bot_settings (setting_key, setting_value, updated_at) VALUES (%s, %s, CURRENT_TIMESTAMP) "
                "ON CONFLICT (setting_key) DO UPDATE SET setting_value = EXCLUDED.setting_value, updated_at = CURRENT_TIMESTAMP;",
                (str(key), val_str),
            )
        conn.commit()
    except Exception as e:
        logger.warning(f"⚠️ Не вдалося зберегти налаштування {key}: {e}")
    finally:
        if conn is not None:
            conn.close()


def mute_strategy_until(strategy_key: str, duration_sec: int = 3600) -> float:
    until_ts = time.time() + max(60, int(duration_sec))
    with _SETTINGS_LOCK:
        _MUTE_MEM[strategy_key] = until_ts
    set_bot_setting(f"mute:{strategy_key}", f"{until_ts:.0f}")
    return until_ts


def is_strategy_muted(strategy_key: str, now_ts: float | None = None) -> tuple[bool, int]:
    now = now_ts if now_ts is not None else time.time()
    with _SETTINGS_LOCK:
        until = _MUTE_MEM.get(strategy_key, 0.0)
    if not until:
        raw = get_bot_setting(f"mute:{strategy_key}")
        if raw:
            try:
                until = float(raw)
                with _SETTINGS_LOCK:
                    _MUTE_MEM[strategy_key] = until
            except ValueError:
                until = 0.0
    if until > now:
        return True, max(1, int((until - now) // 60) + 1)
    return False, 0


def save_signal(
    chat_id=None, message_id=None, ticker=None, signal_type=None, entry_price=None,
    primary_tf=None, score=None, expiration_mins=None, timestamp_str=None, expires_at=None,
    message_text=None, rsi=None, adx=None, bb_width=None, session_code=None, hour=None,
    divergence=None, dist_pivot=None, volatility_ratio=None, wick_ratio=None, ema_dist=None,
    strategy="QUANTUM_MATRIX", status="PENDING", **kwargs,
):
    conn = None
    try:
        conn = get_connection()
        with conn.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO signals (
                    chat_id, message_id, ticker, signal_type, entry_price, primary_tf,
                    score, expiration_mins, timestamp_str, message_text, rsi, adx, bb_width,
                    session_code, hour, divergence, dist_pivot, volatility_ratio, wick_ratio, ema_dist, strategy, status, expires_at, confidence, preset_name, exp_mode
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING id;
                """,
                (
                    chat_id, message_id, ticker, signal_type, entry_price, primary_tf,
                    score, expiration_mins, timestamp_str, message_text, rsi, adx, bb_width,
                    session_code, hour, divergence, dist_pivot, volatility_ratio, wick_ratio, ema_dist, strategy, status, expires_at,
                    kwargs.get("confidence"), kwargs.get("preset_name"), kwargs.get("exp_mode")
                ),
            )
            signal_id = cursor.fetchone()[0]
        conn.commit()
        return signal_id
    except Exception as e:
        logger.error(f"⚠️ Помилка збереження сигналу: {e}")
        return None
    finally:
        if conn is not None:
            conn.close()


def get_signal_by_id(signal_id):
    conn = None
    try:
        conn = get_connection()
        with conn.cursor(cursor_factory=RealDictCursor) as cursor:
            cursor.execute("SELECT * FROM signals WHERE id = %s;", (signal_id,))
            return cursor.fetchone()
    except Exception:
        return None
    finally:
        if conn is not None:
            conn.close()


def get_chat_signals(chat_id, mode="stats", since=None, until=None):
    clauses = ["chat_id = %s"]
    parameters = [chat_id]
    if mode == "active":
        clauses.append("status = 'PENDING'")
    elif mode in ("history", "stats"):
        clauses.append("status IN ('CLOSED', 'VOID')")
    else:
        raise ValueError("Unknown signal view")
    if since is not None:
        clauses.append("created_at >= %s")
        parameters.append(since)
    if until is not None:
        clauses.append("created_at < %s")
        parameters.append(until)
    query = "SELECT * FROM signals WHERE " + " AND ".join(clauses) + " ORDER BY created_at DESC, id DESC"
    if mode == "history":
        query = query.replace(" ORDER BY", " AND (status = 'VOID' OR result IN ('WIN', 'LOSS', 'NEUTRAL')) ORDER BY")
        query += " LIMIT 15"
    conn = get_connection()
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cursor:
            cursor.execute(query, parameters)
            return cursor.fetchall()
    finally:
        conn.close()


def has_open_reversion_signal(ticker, strategy):
    conn = get_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute(
                "SELECT EXISTS (SELECT 1 FROM signals WHERE ticker = %s AND strategy = %s AND status IN ('PENDING', 'PROCESSING'));",
                (ticker, strategy),
            )
            return bool(cursor.fetchone()[0])
    finally:
        conn.close()


def get_pending_signals():
    conn = None
    try:
        conn = get_connection()
        with conn.cursor(cursor_factory=RealDictCursor) as cursor:
            cursor.execute("SELECT * FROM signals WHERE status = 'PENDING' ORDER BY created_at ASC;")
            return cursor.fetchall()
    except Exception:
        return []
    finally:
        if conn is not None:
            conn.close()


def update_signal_result(signal_id, result, exit_price, pips=0.0, status="CLOSED", exit_source=None):
    conn = None
    try:
        conn = get_connection()
        with conn.cursor() as cursor:
            cursor.execute("UPDATE signals SET status = %s, result = %s, exit_price = %s, pips = %s, exit_source = %s WHERE id = %s;", (status, result, exit_price, float(pips or 0.0), exit_source, signal_id))
        conn.commit()
    except Exception as e:
        logger.error(f"⚠️ Помилка оновлення результату: {e}")
    finally:
        if conn is not None:
            conn.close()


def get_resolved_for_calibration(limit: int = 5000) -> list[dict]:
    """Закриті WIN/LOSS із записаним індексом впевненості (для калібрування)."""
    conn = None
    try:
        conn = get_connection()
        with conn.cursor(cursor_factory=RealDictCursor) as cursor:
            cursor.execute(
                "SELECT confidence, result, exit_source FROM signals WHERE status = 'CLOSED' AND result IN ('WIN','LOSS') AND confidence IS NOT NULL ORDER BY id DESC LIMIT %s;",
                (int(limit),),
            )
            return cursor.fetchall()
    except Exception as e:
        logger.warning(f"get_resolved_for_calibration: {e}")
        return []
    finally:
        if conn is not None:
            conn.close()


def get_exit_source_stats() -> list[dict]:
    """Скільки закритих угод розраховано за яким джерелом ціни виходу (різнорідні джерела = систематичне зміщення)."""
    conn = None
    try:
        conn = get_connection()
        with conn.cursor(cursor_factory=RealDictCursor) as cursor:
            cursor.execute(
                "SELECT COALESCE(exit_source,'unknown') AS src, COUNT(*) AS n, COUNT(*) FILTER (WHERE result='WIN') AS wins, COUNT(*) FILTER (WHERE result='LOSS') AS losses FROM signals WHERE status='CLOSED' AND result IN ('WIN','LOSS') GROUP BY 1 ORDER BY n DESC;"
            )
            return cursor.fetchall()
    except Exception as e:
        logger.warning(f"get_exit_source_stats: {e}")
        return []
    finally:
        if conn is not None:
            conn.close()


def save_signal_ai_review(signal_id, review_text):
    conn = None
    try:
        conn = get_connection()
        with conn.cursor() as cursor:
            cursor.execute("UPDATE signals SET ai_review = %s WHERE id = %s;", (review_text, signal_id))
        conn.commit()
    except Exception:
        pass
    finally:
        if conn is not None:
            conn.close()


def get_detailed_pair_strategy_stats(ticker_filter=None, strategy_filter=None):
    conn = None
    try:
        conn = get_connection()
        with conn.cursor(cursor_factory=RealDictCursor) as cursor:
            query = """
                SELECT ticker, COALESCE(strategy, 'QUANTUM_MATRIX') as strategy,
                       COUNT(*) as total, COUNT(*) FILTER (WHERE result = 'WIN') as wins,
                       COUNT(*) FILTER (WHERE result = 'LOSS') as losses
                FROM signals WHERE result IN ('WIN', 'LOSS') AND status != 'VOID'
            """
            params = []
            if ticker_filter:
                query += " AND ticker = %s"
                params.append(ticker_filter)
            if strategy_filter:
                query += " AND strategy = %s"
                params.append(strategy_filter)
            query += " GROUP BY ticker, strategy ORDER BY ticker ASC, wins DESC;"
            cursor.execute(query, tuple(params))
            return cursor.fetchall()
    except Exception:
        return []
    finally:
        if conn is not None:
            conn.close()


EXPORT_COLUMNS = [
    "id", "timestamp_str", "ticker", "signal_type", "strategy", "primary_tf", "expiration_mins", "score",
    "entry_price", "exit_price", "pips", "result", "rsi", "adx", "bb_width", "session_code", "hour",
    "divergence", "dist_pivot", "volatility_ratio", "wick_ratio", "ema_dist",
]


def export_resolved_signals():
    conn = get_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute("SELECT " + ", ".join(EXPORT_COLUMNS) + " FROM signals WHERE result IN ('WIN', 'LOSS', 'NEUTRAL') ORDER BY id ASC;")
            return EXPORT_COLUMNS, cursor.fetchall()
    finally:
        conn.close()


def get_segment_stats():
    conn = None
    try:
        conn = get_connection()
        with conn.cursor(cursor_factory=RealDictCursor) as cursor:
            cursor.execute("""
                SELECT ticker, COALESCE(primary_tf, '5m') AS tf, COALESCE(strategy, 'QUANTUM_MATRIX') AS strategy,
                       COUNT(*) AS total, COUNT(*) FILTER (WHERE result = 'WIN') AS wins
                FROM signals WHERE result IN ('WIN', 'LOSS') AND status != 'VOID'
                GROUP BY ticker, COALESCE(primary_tf, '5m'), COALESCE(strategy, 'QUANTUM_MATRIX');
            """)
            return cursor.fetchall()
    except Exception:
        return []
    finally:
        if conn is not None:
            conn.close()


def claim_signal(signal_id) -> bool:
    conn = None
    try:
        conn = get_connection()
        with conn.cursor() as cursor:
            cursor.execute("UPDATE signals SET status = 'PROCESSING' WHERE id = %s AND status = 'PENDING' RETURNING id;", (signal_id,))
            got = cursor.fetchone() is not None
        conn.commit()
        return got
    except Exception:
        return False
    finally:
        if conn is not None:
            conn.close()


def release_signal(signal_id):
    conn = None
    try:
        conn = get_connection()
        with conn.cursor() as cursor:
            cursor.execute("UPDATE signals SET status = 'PENDING' WHERE id = %s AND status = 'PROCESSING';", (signal_id,))
        conn.commit()
    except Exception:
        pass
    finally:
        if conn is not None:
            conn.close()


def _refresh_pair_strategy_cache():
    global _BULK_CACHE_TS
    now = time.time()
    with _STATUS_LOCK:
        if now - _BULK_CACHE_TS < _STATUS_TTL_SEC:
            return
        conn = None
        try:
            conn = get_connection()
            with conn.cursor() as cursor:
                cursor.execute("SELECT pair_name, strategy_key, is_active FROM pair_strategy_settings;")
                rows = cursor.fetchall()
            _STATUS_CACHE.clear()
            for pair_name, strategy_key, is_active in rows:
                _STATUS_CACHE[(pair_name, strategy_key)] = bool(is_active)
            _BULK_CACHE_TS = time.time()
        except Exception:
            _BULK_CACHE_TS = time.time()
        finally:
            if conn is not None:
                conn.close()


def get_pair_strategy_status(pair_name: str, strategy_key: str) -> bool:
    _refresh_pair_strategy_cache()
    with _STATUS_LOCK:
        return _STATUS_CACHE.get((pair_name, strategy_key), True)


def set_pair_strategy_status(pair_name: str, strategy_key: str, is_active: bool):
    conn = None
    try:
        conn = get_connection()
        with conn.cursor() as cursor:
            cursor.execute("INSERT INTO pair_strategy_settings (pair_name, strategy_key, is_active) VALUES (%s, %s, %s) ON CONFLICT (pair_name, strategy_key) DO UPDATE SET is_active = EXCLUDED.is_active;", (pair_name, strategy_key, is_active))
        conn.commit()
        with _STATUS_LOCK:
            _STATUS_CACHE[(pair_name, strategy_key)] = bool(is_active)
    except Exception:
        pass
    finally:
        if conn is not None:
            conn.close()


def set_pair_bulk_strategy_status(pair_name: str, strategy_keys: list[str], is_active: bool):
    if not strategy_keys:
        return
    conn = None
    try:
        conn = get_connection()
        with conn.cursor() as cursor:
            for key in strategy_keys:
                cursor.execute("INSERT INTO pair_strategy_settings (pair_name, strategy_key, is_active) VALUES (%s, %s, %s) ON CONFLICT (pair_name, strategy_key) DO UPDATE SET is_active = EXCLUDED.is_active;", (pair_name, key, bool(is_active)))
        conn.commit()
        with _STATUS_LOCK:
            for key in strategy_keys:
                _STATUS_CACHE[(pair_name, key)] = bool(is_active)
    except Exception:
        pass
    finally:
        if conn is not None:
            conn.close()


def apply_pair_strategy_statuses(rows: list[tuple[str, str, bool]]) -> bool:
    """Записує всі статуси пара×стратегія однією транзакцією. False — нічого не записано."""
    if not rows:
        return True
    conn = None
    try:
        conn = get_connection()
        with conn.cursor() as cursor:
            cursor.executemany("INSERT INTO pair_strategy_settings (pair_name, strategy_key, is_active) VALUES (%s, %s, %s) ON CONFLICT (pair_name, strategy_key) DO UPDATE SET is_active = EXCLUDED.is_active;", rows)
        conn.commit()
        with _STATUS_LOCK:
            for pair_name, key, active in rows:
                _STATUS_CACHE[(pair_name, key)] = bool(active)
        return True
    except Exception as e:
        logger.warning(f"⚠️ Не вдалося записати статуси стратегій: {e}")
        return False
    finally:
        if conn is not None:
            conn.close()


def migrate_auto_disable_threshold(threshold: float, approved_pairs: set[tuple[str, str]] | None = None) -> list[tuple[str, str, str]] | None:
    """Атомарно в одній транзакції знімає авто-вимкнення з WR >= threshold та вмикає відповідні pair_strategy_settings."""
    conn = None
    try:
        conn = get_connection()
        with conn.cursor() as cursor:
            cursor.execute(
                "DELETE FROM strategy_auto_status WHERE is_auto_disabled = TRUE AND manual_override = FALSE AND win_rate >= %s "
                "RETURNING scope_type, pair_name, strategy_key;",
                (float(threshold) - 1e-9,),
            )
            lifted = [(str(r[0]), str(r[1]), str(r[2])) for r in cursor.fetchall()]
            pair_rows = [
                (pair, key, True)
                for scope, pair, key in lifted
                if scope == "PAIR" and (not approved_pairs or (pair, key) in approved_pairs)
            ]
            if pair_rows:
                cursor.executemany(
                    "INSERT INTO pair_strategy_settings (pair_name, strategy_key, is_active) VALUES (%s, %s, %s) "
                    "ON CONFLICT (pair_name, strategy_key) DO UPDATE SET is_active = EXCLUDED.is_active;",
                    pair_rows,
                )
        conn.commit()
        if pair_rows:
            with _STATUS_LOCK:
                for pair, key, active in pair_rows:
                    _STATUS_CACHE[(pair, key)] = bool(active)
        return lifted
    except Exception as e:
        if conn is not None:
            try:
                conn.rollback()
            except Exception:
                pass
        logger.warning(f"⚠️ Не вдалося атомарно зняти старі авто-вимкнення: {e}")
        return None
    finally:
        if conn is not None:
            conn.close()



def upsert_backtest_results(rows: list[dict], replace_all: bool = False):
    if not rows and not replace_all:
        return
    conn = None
    try:
        conn = get_connection()
        with conn.cursor() as cursor:
            if replace_all:
                cursor.execute("DELETE FROM backtest_results;")
            for r in (rows or []):
                pair = normalize_pair_name(r["pair"])
                wins, total = int(r["wins"]), int(r["total"])
                wr = float(wins / total) if total > 0 else 0.0
                cursor.execute(
                    "INSERT INTO backtest_results (pair_name, strategy_key, wins, total, win_rate, updated_at) VALUES (%s, %s, %s, %s, %s, CURRENT_TIMESTAMP) "
                    "ON CONFLICT (pair_name, strategy_key) DO UPDATE SET wins = EXCLUDED.wins, total = EXCLUDED.total, win_rate = EXCLUDED.win_rate, updated_at = CURRENT_TIMESTAMP;",
                    (pair, r["strategy"], wins, total, wr),
                )
        conn.commit()
    except Exception as e:
        logger.error(f"⚠️ Помилка збереження бектесту: {e}")
    finally:
        if conn is not None:
            conn.close()


def get_backtest_results(pair_filter: str | None = None, strategy_filter: str | None = None) -> list[dict]:
    conn = None
    try:
        conn = get_connection()
        with conn.cursor(cursor_factory=RealDictCursor) as cursor:
            clauses, params = [], []
            if pair_filter:
                clauses.append("pair_name = %s")
                params.append(normalize_pair_name(pair_filter))
            if strategy_filter:
                clauses.append("strategy_key = %s")
                params.append(strategy_filter)
            where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
            cursor.execute(f"SELECT * FROM backtest_results{where} ORDER BY pair_name ASC, win_rate DESC, total DESC;", tuple(params))
            return cursor.fetchall()
    except Exception:
        return []
    finally:
        if conn is not None:
            conn.close()


def get_strategy_winrate_summary(pair_filter: str | None = None) -> dict[str, dict]:
    norm_pair = normalize_pair_name(pair_filter) if pair_filter else None
    agg = {}
    for r in get_detailed_pair_strategy_stats() or []:
        if norm_pair and normalize_pair_name(r.get("ticker")) != norm_pair:
            continue
        sk = r.get("strategy")
        if not sk:
            continue
        d = agg.setdefault(sk, {"live_w": 0, "live_t": 0, "bt_w": 0, "bt_t": 0})
        d["live_w"] += int(r.get("wins") or 0)
        d["live_t"] += int(r.get("total") or 0)

    for r in get_backtest_results(pair_filter=norm_pair) or []:
        sk = r.get("strategy_key")
        if not sk:
            continue
        d = agg.setdefault(sk, {"live_w": 0, "live_t": 0, "bt_w": 0, "bt_t": 0})
        d["bt_w"] += int(r.get("wins") or 0)
        d["bt_t"] += int(r.get("total") or 0)

    out = {}
    for sk, d in agg.items():
        if d["live_t"] >= 5:
            wr, tot, src = (d["live_w"] / d["live_t"]) * 100.0, d["live_t"], "LIVE"
        elif d["bt_t"] > 0:
            wr, tot, src = (d["bt_w"] / d["bt_t"]) * 100.0, d["bt_t"], "BT"
        elif d["live_t"] > 0:
            wr, tot, src = (d["live_w"] / d["live_t"]) * 100.0, d["live_t"], "LIVE"
        else:
            wr, tot, src = None, 0, ""
        out[sk] = {**d, "wr": wr, "total": tot, "source": src}
    return out


def delete_strategies_data(strategy_keys: list[str] | set[str]) -> bool:
    keys = [str(k) for k in (strategy_keys or []) if k]
    if not keys:
        return True
    conn = None
    try:
        conn = get_connection()
        with conn.cursor() as cursor:
            cursor.execute("DELETE FROM backtest_results WHERE strategy_key = ANY(%s);", (keys,))
            cursor.execute("DELETE FROM strategy_auto_status WHERE strategy_key = ANY(%s);", (keys,))
            cursor.execute("DELETE FROM pair_strategy_settings WHERE strategy_key = ANY(%s);", (keys,))
        conn.commit()
        clear_in_memory_caches()
        return True
    except Exception as e:
        logger.error(f"⚠️ Помилка видалення записів стратегій із БД: {e}")
        return False
    finally:
        if conn is not None:
            conn.close()


def get_auto_disabled_items() -> list[dict]:
    conn = None
    try:
        conn = get_connection()
        with conn.cursor(cursor_factory=RealDictCursor) as cursor:
            cursor.execute("SELECT scope_type, pair_name, strategy_key, is_auto_disabled, source, wins, total, win_rate, reason, reset_after_signal_id, manual_override, updated_at FROM strategy_auto_status WHERE is_auto_disabled = TRUE ORDER BY scope_type ASC, pair_name ASC, win_rate ASC;")
            return cursor.fetchall()
    except Exception:
        return []
    finally:
        if conn is not None:
            conn.close()


def get_auto_disabled_map() -> dict[tuple[str, str, str], dict]:
    return {(r["scope_type"], r["pair_name"], r["strategy_key"]): r for r in get_auto_disabled_items()}


def _get_auto_status_record(cursor, scope_type: str, pair_name: str, strategy_key: str) -> dict | None:
    cursor.execute("SELECT scope_type, pair_name, strategy_key, is_auto_disabled, source, wins, total, win_rate, reset_after_signal_id, manual_override FROM strategy_auto_status WHERE scope_type = %s AND pair_name = %s AND strategy_key = %s;", (scope_type, pair_name, strategy_key))
    row = cursor.fetchone()
    if not row:
        return None
    if isinstance(row, dict):
        return row
    cols = ("scope_type", "pair_name", "strategy_key", "is_auto_disabled", "source", "wins", "total", "win_rate", "reset_after_signal_id", "manual_override")
    return dict(zip(cols, row))


def mark_strategy_manual_enable(scope_type: str, pair_name: str, strategy_key: str):
    norm_pair = "*" if scope_type == "GLOBAL" else normalize_pair_name(pair_name)
    conn = None
    try:
        conn = get_connection()
        with conn.cursor() as cursor:
            cursor.execute("SELECT COALESCE(MAX(id), 0) FROM signals;")
            max_row = cursor.fetchone()
            max_sig_id = int(max_row[0]) if max_row and max_row[0] is not None else 0
            cursor.execute(
                "INSERT INTO strategy_auto_status (scope_type, pair_name, strategy_key, is_auto_disabled, source, wins, total, win_rate, reason, reset_after_signal_id, manual_override, updated_at) "
                "VALUES (%s, %s, %s, FALSE, 'MANUAL', 0, 0, 0, 'Ввімкнено вручну', %s, TRUE, CURRENT_TIMESTAMP) "
                "ON CONFLICT (scope_type, pair_name, strategy_key) DO UPDATE SET is_auto_disabled = FALSE, manual_override = TRUE, "
                "reset_after_signal_id = GREATEST(strategy_auto_status.reset_after_signal_id, EXCLUDED.reset_after_signal_id), reason = 'Ввімкнено вручну', updated_at = CURRENT_TIMESTAMP;",
                (scope_type, norm_pair, strategy_key, max_sig_id),
            )
            if scope_type == "PAIR":
                cursor.execute("INSERT INTO pair_strategy_settings (pair_name, strategy_key, is_active) VALUES (%s, %s, TRUE) ON CONFLICT (pair_name, strategy_key) DO UPDATE SET is_active = TRUE;", (norm_pair, strategy_key))
        conn.commit()
        if scope_type == "PAIR":
            with _STATUS_LOCK:
                _STATUS_CACHE[(norm_pair, strategy_key)] = True
    except Exception:
        pass
    finally:
        if conn is not None:
            conn.close()


def evaluate_and_apply_auto_disable(source: str = "LIVE", pair_filter: str | None = None, strategy_filter: str | None = None, threshold: float = AUTO_DISABLE_WR_THRESHOLD, min_pair: int | None = None, min_global: int | None = None) -> dict[str, list[dict]]:
    src = source.upper()
    req_pair = min_pair if min_pair is not None else (AUTO_DISABLE_MIN_BT_PAIR if src == "BACKTEST" else AUTO_DISABLE_MIN_LIVE_PAIR)
    req_global = min_global if min_global is not None else (AUTO_DISABLE_MIN_BT_GLOBAL if src == "BACKTEST" else AUTO_DISABLE_MIN_LIVE_GLOBAL)
    events = {"disabled_global": [], "disabled_pair": []}
    norm_filter = normalize_pair_name(pair_filter) if pair_filter else None
    conn = None
    try:
        conn = get_connection()
        cursor = conn.cursor(cursor_factory=RealDictCursor)
        if src == "BACKTEST":
            cursor.execute("SELECT pair_name, strategy_key, wins, total FROM backtest_results;")
            pair_agg, global_agg = {}, {}
            for r in cursor.fetchall():
                p, s, w, t = normalize_pair_name(r["pair_name"]), r["strategy_key"], int(r["wins"]), int(r["total"])
                pair_agg[(p, s)] = [w, t]
                g = global_agg.setdefault(s, [0, 0])
                g[0] += w
                g[1] += t
            for (p, s), (w, t) in pair_agg.items():
                if (norm_filter and p != norm_filter) or (strategy_filter and s != strategy_filter) or t < req_pair or (w / t) >= threshold:
                    continue
                rec = _get_auto_status_record(cursor, "PAIR", p, s)
                if rec and (rec.get("manual_override") or rec.get("is_auto_disabled")):
                    continue
                wr = w / t
                cursor.execute(
                    "INSERT INTO strategy_auto_status (scope_type, pair_name, strategy_key, is_auto_disabled, source, wins, total, win_rate, reason, manual_override, updated_at) "
                    "VALUES ('PAIR', %s, %s, TRUE, 'BACKTEST', %s, %s, %s, %s, FALSE, CURRENT_TIMESTAMP) ON CONFLICT (scope_type, pair_name, strategy_key) DO UPDATE "
                    "SET is_auto_disabled = TRUE, source = 'BACKTEST', wins = EXCLUDED.wins, total = EXCLUDED.total, win_rate = EXCLUDED.win_rate, reason = EXCLUDED.reason, manual_override = FALSE, updated_at = CURRENT_TIMESTAMP;",
                    (p, s, w, t, wr, f"Бектест {wr * 100:.1f}% ({w}/{t}) < {threshold * 100:.0f}%"),
                )
                cursor.execute("INSERT INTO pair_strategy_settings (pair_name, strategy_key, is_active) VALUES (%s, %s, FALSE) ON CONFLICT (pair_name, strategy_key) DO UPDATE SET is_active = FALSE;", (p, s))
                with _STATUS_LOCK:
                    _STATUS_CACHE[(p, s)] = False
                events["disabled_pair"].append({"pair": p, "strategy": s, "wins": w, "total": t, "wr": wr, "source": "BACKTEST"})
            if not norm_filter:
                for s, (w, t) in global_agg.items():
                    if (strategy_filter and s != strategy_filter) or t < req_global or (w / t) >= threshold:
                        continue
                    rec = _get_auto_status_record(cursor, "GLOBAL", "*", s)
                    if rec and (rec.get("manual_override") or rec.get("is_auto_disabled")):
                        continue
                    wr = w / t
                    cursor.execute(
                        "INSERT INTO strategy_auto_status (scope_type, pair_name, strategy_key, is_auto_disabled, source, wins, total, win_rate, reason, manual_override, updated_at) "
                        "VALUES ('GLOBAL', '*', %s, TRUE, 'BACKTEST', %s, %s, %s, %s, FALSE, CURRENT_TIMESTAMP) ON CONFLICT (scope_type, pair_name, strategy_key) DO UPDATE "
                        "SET is_auto_disabled = TRUE, source = 'BACKTEST', wins = EXCLUDED.wins, total = EXCLUDED.total, win_rate = EXCLUDED.win_rate, reason = EXCLUDED.reason, manual_override = FALSE, updated_at = CURRENT_TIMESTAMP;",
                        (s, w, t, wr, f"Бектест {wr * 100:.1f}% ({w}/{t}) < {threshold * 100:.0f}%"),
                    )
                    events["disabled_global"].append({"strategy": s, "wins": w, "total": t, "wr": wr, "source": "BACKTEST"})
        else:
            cursor.execute("SELECT id, ticker, COALESCE(strategy, 'QUANTUM_MATRIX') AS strategy, result FROM signals WHERE status = 'CLOSED' AND result IN ('WIN', 'LOSS') ORDER BY id ASC;")
            sig_rows = cursor.fetchall()
            for p, s in {(normalize_pair_name(r["ticker"]), r["strategy"]) for r in sig_rows}:
                if (norm_filter and p != norm_filter) or (strategy_filter and s != strategy_filter):
                    continue
                rec = _get_auto_status_record(cursor, "PAIR", p, s)
                if rec and rec.get("is_auto_disabled"):
                    continue
                reset_id = int(rec["reset_after_signal_id"]) if rec and rec.get("reset_after_signal_id") else 0
                sub = [r for r in sig_rows if normalize_pair_name(r["ticker"]) == p and r["strategy"] == s and int(r["id"]) > reset_id]
                if len(sub) < req_pair:
                    continue
                w = sum(1 for r in sub if r["result"] == "WIN")
                wr = w / len(sub)
                if wr < threshold:
                    cursor.execute(
                        "INSERT INTO strategy_auto_status (scope_type, pair_name, strategy_key, is_auto_disabled, source, wins, total, win_rate, reason, reset_after_signal_id, manual_override, updated_at) "
                        "VALUES ('PAIR', %s, %s, TRUE, 'LIVE', %s, %s, %s, %s, %s, FALSE, CURRENT_TIMESTAMP) ON CONFLICT (scope_type, pair_name, strategy_key) DO UPDATE "
                        "SET is_auto_disabled = TRUE, source = 'LIVE', wins = EXCLUDED.wins, total = EXCLUDED.total, win_rate = EXCLUDED.win_rate, reason = EXCLUDED.reason, manual_override = FALSE, updated_at = CURRENT_TIMESTAMP;",
                        (p, s, w, len(sub), wr, f"Живі угоди {wr * 100:.1f}% ({w}/{len(sub)}) < {threshold * 100:.0f}%", reset_id),
                    )
                    cursor.execute("INSERT INTO pair_strategy_settings (pair_name, strategy_key, is_active) VALUES (%s, %s, FALSE) ON CONFLICT (pair_name, strategy_key) DO UPDATE SET is_active = FALSE;", (p, s))
                    with _STATUS_LOCK:
                        _STATUS_CACHE[(p, s)] = False
                    events["disabled_pair"].append({"pair": p, "strategy": s, "wins": w, "total": len(sub), "wr": wr, "source": "LIVE"})
            for s in {r["strategy"] for r in sig_rows}:
                if strategy_filter and s != strategy_filter:
                    continue
                rec = _get_auto_status_record(cursor, "GLOBAL", "*", s)
                if rec and rec.get("is_auto_disabled"):
                    continue
                reset_id = int(rec["reset_after_signal_id"]) if rec and rec.get("reset_after_signal_id") else 0
                sub = [r for r in sig_rows if r["strategy"] == s and int(r["id"]) > reset_id]
                if len(sub) < req_global:
                    continue
                w = sum(1 for r in sub if r["result"] == "WIN")
                wr = w / len(sub)
                if wr < threshold:
                    cursor.execute(
                        "INSERT INTO strategy_auto_status (scope_type, pair_name, strategy_key, is_auto_disabled, source, wins, total, win_rate, reason, reset_after_signal_id, manual_override, updated_at) "
                        "VALUES ('GLOBAL', '*', %s, TRUE, 'LIVE', %s, %s, %s, %s, %s, FALSE, CURRENT_TIMESTAMP) ON CONFLICT (scope_type, pair_name, strategy_key) DO UPDATE "
                        "SET is_auto_disabled = TRUE, source = 'LIVE', wins = EXCLUDED.wins, total = EXCLUDED.total, win_rate = EXCLUDED.win_rate, reason = EXCLUDED.reason, manual_override = FALSE, updated_at = CURRENT_TIMESTAMP;",
                        (s, w, len(sub), wr, f"Живі угоди {wr * 100:.1f}% ({w}/{len(sub)}) < {threshold * 100:.0f}%", reset_id),
                    )
                    events["disabled_global"].append({"strategy": s, "wins": w, "total": len(sub), "wr": wr, "source": "LIVE"})
        conn.commit()
        cursor.close()
    except Exception as e:
        logger.error(f"⚠️ Помилка evaluate_and_apply_auto_disable: {e}")
    finally:
        if conn is not None:
            conn.close()
    return events


def get_recent_closed_signals(limit: int = 12) -> list[dict]:
    """Останні закриті угоди (WIN/LOSS/NEUTRAL), найновіші першими — для Anti-Tilt."""
    conn = None
    try:
        conn = get_connection()
        with conn.cursor(cursor_factory=RealDictCursor) as cursor:
            cursor.execute(
                "SELECT id, ticker, signal_type, entry_price, exit_price, exit_source, expiration_mins, primary_tf, strategy, result, created_at FROM signals "
                "WHERE result IN ('WIN', 'LOSS', 'NEUTRAL') AND status != 'VOID' ORDER BY id DESC LIMIT %s;",
                (int(limit),),
            )
            return cursor.fetchall()
    except Exception:
        return []
    finally:
        if conn is not None:
            conn.close()


def get_closed_signals_for_ml(limit: int = 5000) -> list[dict]:
    """Закриті WIN/LOSS угоди у хронологічному порядку (старі першими) — навчальна вибірка Meta-ML."""
    conn = None
    try:
        conn = get_connection()
        with conn.cursor(cursor_factory=RealDictCursor) as cursor:
            cursor.execute(
                "SELECT * FROM ("
                "SELECT id, rsi, adx, volatility_ratio, score, hour, expiration_mins, primary_tf, signal_type, divergence, result "
                "FROM signals WHERE result IN ('WIN', 'LOSS') AND status != 'VOID' ORDER BY id DESC LIMIT %s"
                ") t ORDER BY id ASC;",
                (int(limit),),
            )
            return cursor.fetchall()
    except Exception:
        return []
    finally:
        if conn is not None:
            conn.close()


def get_strategy_time_stats():
    conn = None
    try:
        conn = get_connection()
        with conn.cursor(cursor_factory=RealDictCursor) as cursor:
            cursor.execute("SELECT COALESCE(strategy, 'MATRIX') as strategy, EXTRACT(HOUR FROM created_at) as trade_hour, COUNT(*) as total, COUNT(*) FILTER (WHERE result = 'WIN') as wins, COUNT(*) FILTER (WHERE result = 'LOSS') as losses FROM signals WHERE result IN ('WIN', 'LOSS') AND status != 'VOID' GROUP BY strategy, trade_hour ORDER BY strategy, trade_hour;")
            hours = cursor.fetchall()
            cursor.execute("SELECT COALESCE(strategy, 'MATRIX') as strategy, EXTRACT(DOW FROM created_at) as trade_dow, COUNT(*) as total, COUNT(*) FILTER (WHERE result = 'WIN') as wins, COUNT(*) FILTER (WHERE result = 'LOSS') as losses FROM signals WHERE result IN ('WIN', 'LOSS') AND status != 'VOID' GROUP BY strategy, trade_dow ORDER BY strategy, trade_dow;")
            dow = cursor.fetchall()
        return {"hours": hours, "dow": dow}
    except Exception:
        return {"hours": [], "dow": []}
    finally:
        if conn is not None:
            conn.close()


def save_filtered_log(chat_id, log_text):
    conn = None
    try:
        conn = get_connection()
        with conn.cursor() as cursor:
            cursor.execute("INSERT INTO filtered_logs (chat_id, log_text, timestamp) VALUES (%s, %s, %s)", (chat_id, log_text, time.time()))
        conn.commit()
    except Exception:
        pass
    finally:
        if conn is not None:
            conn.close()


def get_system_logs(chat_id, minutes=120):
    conn = None
    try:
        conn = get_connection()
        with conn.cursor() as cursor:
            cursor.execute("SELECT log_text FROM filtered_logs WHERE chat_id = %s AND timestamp > %s ORDER BY timestamp DESC LIMIT 20", (chat_id, time.time() - (minutes * 60)))
            return [row[0] for row in cursor.fetchall()]
    except Exception:
        return []
    finally:
        if conn is not None:
            conn.close()


def clear_filtered_logs(chat_id):
    conn = None
    try:
        conn = get_connection()
        with conn.cursor() as cursor:
            cursor.execute("DELETE FROM filtered_logs WHERE chat_id = %s", (chat_id,))
        conn.commit()
    except Exception:
        pass
    finally:
        if conn is not None:
            conn.close()


def clear_all_stats():
    conn = None
    try:
        conn = get_connection()
        with conn.cursor() as cursor:
            cursor.execute("TRUNCATE TABLE signals, filtered_logs, backtest_results, strategy_auto_status RESTART IDENTITY;")
        conn.commit()
        clear_in_memory_caches()
        return True
    except Exception:
        return False
    finally:
        if conn is not None:
            conn.close()


# ==============================================================================
# TRADING JOURNAL (Щоденник трейдера)
# ==============================================================================

def upsert_journal_trades(user_id: int, trades: list[dict], session_id: str) -> tuple[list[dict], int]:
    """Insert trades deduplicated by trade_uuid. Returns (newly_inserted_trades, duplicate_count)."""
    if not trades:
        return [], 0
    conn = None
    inserted = []
    dupes = 0
    try:
        conn = get_connection()
        with conn.cursor() as cursor:
            for t in trades:
                cursor.execute(
                    """
                    INSERT INTO journal_trades (
                        trade_uuid, user_id, direction, expiry, expiry_sec, asset, is_otc,
                        open_time, close_time, open_price, close_price, stake, profit, currency, session_id
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (trade_uuid) DO NOTHING
                    RETURNING trade_uuid;
                    """,
                    (
                        t["trade_uuid"], user_id, t["direction"], t["expiry"], int(t["expiry_sec"]),
                        t["asset"], bool(t["is_otc"]), t["open_time"], t["close_time"],
                        t["open_price"], t["close_price"], float(t["stake"]), float(t["profit"]),
                        t["currency"], session_id,
                    ),
                )
                row = cursor.fetchone()
                if row:
                    inserted.append(t)
                else:
                    dupes += 1
        conn.commit()
        return inserted, dupes
    except Exception as e:
        logger.error(f"⚠️ Помилка upsert_journal_trades: {e}")
        if conn is not None:
            try:
                conn.rollback()
            except Exception:
                pass
        return [], 0
    finally:
        if conn is not None:
            conn.close()


def get_journal_trades(user_id: int, since_dt=None) -> list[dict]:
    conn = None
    try:
        conn = get_connection()
        with conn.cursor(cursor_factory=RealDictCursor) as cursor:
            if since_dt is not None:
                cursor.execute(
                    "SELECT * FROM journal_trades WHERE user_id = %s AND open_time >= %s ORDER BY open_time ASC;",
                    (user_id, since_dt),
                )
            else:
                cursor.execute(
                    "SELECT * FROM journal_trades WHERE user_id = %s ORDER BY open_time ASC;",
                    (user_id,),
                )
            return [dict(r) for r in cursor.fetchall()]
    except Exception as e:
        logger.error(f"⚠️ Помилка get_journal_trades: {e}")
        return []
    finally:
        if conn is not None:
            conn.close()


def get_journal_settings(user_id: int) -> dict:
    conn = None
    default = {
        "user_id": user_id,
        "deposit_start": 0.0,
        "deposit_currency": "$",
        "goal_amount": 0.0,
        "goal_pct": 0.0,
        "reminder_enabled": True,
        "reminder_hour": 21,
        "reminder_minute": 0,
        "last_reminder_date": None,
        "cycle_started_at": None,
    }
    try:
        conn = get_connection()
        with conn.cursor(cursor_factory=RealDictCursor) as cursor:
            cursor.execute("SELECT * FROM journal_settings WHERE user_id = %s;", (user_id,))
            row = cursor.fetchone()
            if row:
                return dict(row)
        return default
    except Exception as e:
        logger.error(f"⚠️ Помилка get_journal_settings: {e}")
        return default
    finally:
        if conn is not None:
            conn.close()


def save_journal_settings(user_id: int, **kwargs) -> bool:
    conn = None
    try:
        cur = get_journal_settings(user_id)
        cur.update(kwargs)
        conn = get_connection()
        with conn.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO journal_settings (
                    user_id, deposit_start, deposit_currency, goal_amount, goal_pct,
                    reminder_enabled, reminder_hour, reminder_minute, last_reminder_date,
                    cycle_started_at, updated_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, COALESCE(%s, CURRENT_TIMESTAMP), CURRENT_TIMESTAMP)
                ON CONFLICT (user_id) DO UPDATE SET
                    deposit_start = EXCLUDED.deposit_start,
                    deposit_currency = EXCLUDED.deposit_currency,
                    goal_amount = EXCLUDED.goal_amount,
                    goal_pct = EXCLUDED.goal_pct,
                    reminder_enabled = EXCLUDED.reminder_enabled,
                    reminder_hour = EXCLUDED.reminder_hour,
                    reminder_minute = EXCLUDED.reminder_minute,
                    last_reminder_date = EXCLUDED.last_reminder_date,
                    cycle_started_at = COALESCE(EXCLUDED.cycle_started_at, journal_settings.cycle_started_at),
                    updated_at = CURRENT_TIMESTAMP;
                """,
                (
                    user_id,
                    float(cur.get("deposit_start") or 0.0),
                    str(cur.get("deposit_currency") or "$"),
                    float(cur.get("goal_amount") or 0.0),
                    float(cur.get("goal_pct") or 0.0),
                    bool(cur.get("reminder_enabled", True)),
                    int(cur.get("reminder_hour", 21)),
                    int(cur.get("reminder_minute", 0)),
                    cur.get("last_reminder_date"),
                    cur.get("cycle_started_at"),
                ),
            )
        conn.commit()
        return True
    except Exception as e:
        logger.error(f"⚠️ Помилка save_journal_settings: {e}")
        return False
    finally:
        if conn is not None:
            conn.close()


def add_journal_adjustment(user_id: int, adj_type: str, amount: float, note: str = "") -> bool:
    conn = None
    try:
        conn = get_connection()
        with conn.cursor() as cursor:
            cursor.execute(
                "INSERT INTO journal_adjustments (user_id, adj_type, amount, note) VALUES (%s, %s, %s, %s);",
                (user_id, adj_type, float(amount), note),
            )
        conn.commit()
        return True
    except Exception as e:
        logger.error(f"⚠️ Помилка add_journal_adjustment: {e}")
        return False
    finally:
        if conn is not None:
            conn.close()


def get_journal_adjustments(user_id: int, since_dt=None) -> list[dict]:
    conn = None
    try:
        conn = get_connection()
        with conn.cursor(cursor_factory=RealDictCursor) as cursor:
            if since_dt is not None:
                cursor.execute(
                    "SELECT * FROM journal_adjustments WHERE user_id = %s AND created_at >= %s ORDER BY created_at ASC;",
                    (user_id, since_dt),
                )
            else:
                cursor.execute(
                    "SELECT * FROM journal_adjustments WHERE user_id = %s ORDER BY created_at ASC;",
                    (user_id,),
                )
            return [dict(r) for r in cursor.fetchall()]
    except Exception as e:
        logger.error(f"⚠️ Помилка get_journal_adjustments: {e}")
        return []
    finally:
        if conn is not None:
            conn.close()


def get_journal_reminder_users() -> list[dict]:
    conn = None
    try:
        conn = get_connection()
        with conn.cursor(cursor_factory=RealDictCursor) as cursor:
            cursor.execute("SELECT * FROM journal_settings WHERE reminder_enabled = TRUE;")
            return [dict(r) for r in cursor.fetchall()]
    except Exception:
        return []
    finally:
        if conn is not None:
            conn.close()


def save_ramp_plan(user_id: int, plan_dict: dict | None) -> bool:
    import json
    conn = None
    try:
        raw = json.dumps(plan_dict, ensure_ascii=False) if plan_dict is not None else None
        conn = get_connection()
        with conn.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO journal_settings (user_id, ramp_plan_json, updated_at)
                VALUES (%s, %s, CURRENT_TIMESTAMP)
                ON CONFLICT (user_id) DO UPDATE SET
                    ramp_plan_json = EXCLUDED.ramp_plan_json,
                    updated_at = CURRENT_TIMESTAMP;
                """,
                (user_id, raw),
            )
        conn.commit()
        return True
    except Exception as e:
        logger.error(f"⚠️ Помилка save_ramp_plan: {e}")
        return False
    finally:
        if conn is not None:
            conn.close()


def get_ramp_plan(user_id: int) -> dict | None:
    import json
    conn = None
    try:
        conn = get_connection()
        with conn.cursor() as cursor:
            cursor.execute("SELECT ramp_plan_json FROM journal_settings WHERE user_id = %s;", (user_id,))
            row = cursor.fetchone()
            if row and row[0]:
                return json.loads(row[0])
        return None
    except Exception as e:
        logger.error(f"⚠️ Помилка get_ramp_plan: {e}")
        return None
    finally:
        if conn is not None:
            conn.close()


def get_ramp_plans(user_id: int) -> list[dict]:
    """Return list of parallel ramp plans (auto-migrates legacy single ramp_plan_json as slot 1)."""
    import json
    raw = get_bot_setting(f"ramp_plans_v2_{user_id}")
    if raw:
        try:
            items = json.loads(raw)
            if isinstance(items, list):
                return [p for p in items if isinstance(p, dict)]
        except Exception:
            pass
    legacy = get_ramp_plan(user_id)
    if isinstance(legacy, dict) and legacy:
        legacy.setdefault("slot_id", 1)
        return [legacy]
    return []


def save_ramp_plans(user_id: int, plans: list[dict]) -> bool:
    import json
    clean = [p for p in (plans or []) if isinstance(p, dict)]
    ok = set_bot_setting(f"ramp_plans_v2_{user_id}", json.dumps(clean, ensure_ascii=False))
    # Keep legacy slot synced to first plan for backward compatibility
    save_ramp_plan(user_id, clean[0] if clean else None)
    return ok


def delete_ramp_plan(user_id: int, slot_id: int) -> bool:
    plans = [p for p in get_ramp_plans(user_id) if int(p.get("slot_id") or 1) != int(slot_id)]
    return save_ramp_plans(user_id, plans)


def get_dual_deposits(user_id: int) -> dict[str, float]:
    """Return {'USD': float, 'UAH': float} for separate parallel deposits."""
    import json
    raw = get_bot_setting(f"dual_deposits_v1_{user_id}")
    if raw:
        try:
            d = json.loads(raw)
            if isinstance(d, dict):
                return {"USD": float(d.get("USD") or 0.0), "UAH": float(d.get("UAH") or 0.0)}
        except Exception:
            pass
    legacy_usd = 0.0
    try:
        js = get_journal_settings(user_id) or {}
        legacy_usd = float(js.get("deposit_start") or 0.0)
    except Exception:
        pass
    return {"USD": legacy_usd, "UAH": 0.0}


def save_dual_deposit(user_id: int, currency: str, amount: float) -> dict[str, float]:
    """Save separate USD or UAH deposit (keeps legacy journal_settings.deposit_start synced for USD)."""
    import json
    cur = "UAH" if str(currency).upper() == "UAH" else "USD"
    deps = get_dual_deposits(user_id)
    deps[cur] = round(max(0.0, float(amount)), 2)
    set_bot_setting(f"dual_deposits_v1_{user_id}", json.dumps(deps, ensure_ascii=False))
    if cur == "USD":
        save_journal_settings(user_id, deposit_start=deps["USD"])
    return deps


def get_preset_stats(chat_id=None) -> dict:
    """Статистика закритих сигналів за профілями (conservative/balanced/active/custom) та FIX vs DYN."""
    out = {"presets": {}, "exp_modes": {}}
    conn = None
    try:
        conn = get_connection()
        with conn.cursor() as cursor:
            if chat_id is not None:
                cursor.execute(
                    """
                    SELECT COALESCE(NULLIF(preset_name, ''), 'legacy'),
                           COALESCE(NULLIF(exp_mode, ''), 'UNKNOWN'),
                           result,
                           COALESCE(pips, 0)
                    FROM signals
                    WHERE chat_id = %s AND status = 'CLOSED' AND result IN ('WIN', 'LOSS', 'NEUTRAL')
                    ORDER BY created_at ASC, id ASC
                    """,
                    (chat_id,),
                )
            else:
                cursor.execute(
                    """
                    SELECT COALESCE(NULLIF(preset_name, ''), 'legacy'),
                           COALESCE(NULLIF(exp_mode, ''), 'UNKNOWN'),
                           result,
                           COALESCE(pips, 0)
                    FROM signals
                    WHERE status = 'CLOSED' AND result IN ('WIN', 'LOSS', 'NEUTRAL')
                    ORDER BY created_at ASC, id ASC
                    """
                )
            rows = cursor.fetchall()

        def _upd(bucket: dict, key: str, res: str, pips_val: float):
            b = bucket.setdefault(key, {"wins": 0, "losses": 0, "neutral": 0, "micro_loss": 0, "cur_ls": 0, "max_ls": 0})
            if res == "WIN":
                b["wins"] += 1
                b["cur_ls"] = 0
            elif res == "LOSS":
                b["losses"] += 1
                b["cur_ls"] += 1
                if b["cur_ls"] > b["max_ls"]:
                    b["max_ls"] = b["cur_ls"]
                if abs(float(pips_val or 0.0)) <= 2.0:
                    b["micro_loss"] += 1
            else:
                b["neutral"] += 1

        for pname, emode, res, pips_val in rows:
            _upd(out["presets"], str(pname), str(res), float(pips_val or 0.0))
            _upd(out["exp_modes"], str(emode), str(res), float(pips_val or 0.0))
        return out
    except Exception as e:
        logger.error(f"⚠️ Помилка get_preset_stats: {e}")
        return out
    finally:
        if conn is not None:
            conn.close()


# =========================================================
# V28.7.1: Легкий тіньовий режим (Shadow Mode)
# =========================================================
def add_shadow_signal(pair_name: str, ticker: str, strategy_key: str, direction: str, entry_price: float, exp_min: int, reason: str, ts_open: float | None = None) -> bool:
    conn = None
    try:
        t0 = float(ts_open if ts_open is not None else time.time())
        em = max(1, int(exp_min or 5))
        t1 = t0 + em * 60.0
        conn = get_connection()
        with conn.cursor() as cursor:
            cursor.execute(
                """INSERT INTO shadow_signals
                   (ts_open, ts_close, pair_name, ticker, strategy_key, direction, entry_price, exp_min, reason, status)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, 'OPEN')""",
                (t0, t1, str(pair_name), str(ticker or ""), str(strategy_key), str(direction), float(entry_price), em, str(reason)[:40]),
            )
        conn.commit()
        return True
    except Exception as e:
        logger.debug("add_shadow_signal skipped: %s", e)
        return False
    finally:
        if conn is not None:
            conn.close()


def close_due_shadow_signals(get_price_at_fn, now_ts: float | None = None, retention_days: int = 21) -> int:
    conn = None
    closed = 0
    try:
        now_f = float(now_ts if now_ts is not None else time.time())
        conn = get_connection()
        with conn.cursor(cursor_factory=RealDictCursor) as cursor:
            cursor.execute(
                """SELECT id, ts_close, pair_name, ticker, direction, entry_price
                   FROM shadow_signals
                   WHERE status = 'OPEN' AND ts_close <= %s
                   ORDER BY ts_close ASC
                   LIMIT 50""",
                (now_f,),
            )
            due = cursor.fetchall() or []
            for r in due:
                tkr = str(r.get("ticker") or r.get("pair_name") or "").strip()
                t_close = float(r["ts_close"])
                exit_p = get_price_at_fn(tkr, t_close) if get_price_at_fn else None
                if exit_p is None:
                    if now_f - t_close > 180.0:
                        cursor.execute("UPDATE shadow_signals SET status='EXPIRED', result='NO_PRICE' WHERE id=%s", (r["id"],))
                        closed += 1
                    continue
                ep = float(r["entry_price"])
                xp = float(exit_p)
                if xp == ep:
                    res = "DRAW"
                elif r["direction"] == "CALL":
                    res = "WIN" if xp > ep else "LOSS"
                else:
                    res = "WIN" if xp < ep else "LOSS"
                cursor.execute(
                    "UPDATE shadow_signals SET status='CLOSED', exit_price=%s, result=%s WHERE id=%s",
                    (xp, res, r["id"]),
                )
                closed += 1
            cutoff = now_f - max(7, int(retention_days)) * 86400.0
            cursor.execute("DELETE FROM shadow_signals WHERE ts_open < %s", (cutoff,))
        conn.commit()
        return closed
    except Exception as e:
        logger.debug("close_due_shadow_signals skipped: %s", e)
        return closed
    finally:
        if conn is not None:
            conn.close()


def get_shadow_summary(days: int = 14) -> list[dict]:
    conn = None
    try:
        since = time.time() - max(1, int(days)) * 86400.0
        conn = get_connection()
        with conn.cursor(cursor_factory=RealDictCursor) as cursor:
            cursor.execute(
                """SELECT reason,
                          COUNT(*) FILTER (WHERE status='CLOSED' AND result='WIN') AS wins,
                          COUNT(*) FILTER (WHERE status='CLOSED' AND result='LOSS') AS losses,
                          COUNT(*) FILTER (WHERE status='OPEN') AS open_cnt
                   FROM shadow_signals
                   WHERE ts_open >= %s
                   GROUP BY reason
                   ORDER BY (COUNT(*) FILTER (WHERE status='CLOSED' AND result IN ('WIN','LOSS'))) DESC, open_cnt DESC""",
                (since,),
            )
            return [dict(x) for x in (cursor.fetchall() or [])]
    except Exception as e:
        logger.debug("get_shadow_summary skipped: %s", e)
        return []
    finally:
        if conn is not None:
            conn.close()
