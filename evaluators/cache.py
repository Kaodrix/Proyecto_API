"""Caché persistente en SQLite para no pagar dos veces por la misma consulta o evaluación.

Guarda tanto las respuestas de las IAs como los veredictos de los jueces usando
una clave SHA-256 determinista. No requiere instalar dependencias adicionales.
"""
import hashlib
import json
import sqlite3
from pathlib import Path

CACHE_DIR = Path("cache")
CACHE_DB = CACHE_DIR / "api_cache.db"


def _connect() -> sqlite3.Connection:
    """Abre (o crea) la base de datos SQLite en modo WAL para soportar concurrencia."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(CACHE_DB, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS ai_cache (
            cache_key TEXT PRIMARY KEY,
            payload TEXT NOT NULL,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS judge_cache (
            cache_key TEXT PRIMARY KEY,
            payload TEXT NOT NULL,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    conn.commit()
    return conn


_CONN = _connect()


def make_cache_key(*parts) -> str:
    """Genera un hash SHA-256 estable a partir de los parámetros de la llamada."""
    raw = json.dumps(parts, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def get_cached(table: str, key: str) -> dict | None:
    """Recupera un registro guardado en la tabla indicada, o None si no existe."""
    if table not in ("ai_cache", "judge_cache"):
        return None
    cur = _CONN.execute(f"SELECT payload FROM {table} WHERE cache_key = ?", (key,))
    row = cur.fetchone()
    if not row:
        return None
    try:
        return json.loads(row[0])
    except Exception:
        return None


def set_cached(table: str, key: str, payload: dict) -> None:
    """Inserta o actualiza un resultado serializado en JSON dentro de la caché."""
    if table not in ("ai_cache", "judge_cache"):
        return
    _CONN.execute(
        f"INSERT OR REPLACE INTO {table} (cache_key, payload) VALUES (?, ?)",
        (key, json.dumps(payload, ensure_ascii=False)),
    )
    _CONN.commit()


def clear_cache(table: str | None = None) -> dict:
    """Vacía una tabla específica o toda la caché y devuelve cuántas filas se borraron."""
    tables = [table] if table in ("ai_cache", "judge_cache") else ["ai_cache", "judge_cache"]
    removed = {}
    for tbl in tables:
        cur = _CONN.execute(f"DELETE FROM {tbl}")
        removed[tbl] = cur.rowcount
    _CONN.commit()
    return removed


def get_cache_stats() -> dict:
    """Devuelve el conteo actual de respuestas de IA y veredictos cacheados."""
    ai_count = _CONN.execute("SELECT COUNT(*) FROM ai_cache").fetchone()[0]
    judge_count = _CONN.execute("SELECT COUNT(*) FROM judge_cache").fetchone()[0]
    return {"ai_cache": ai_count, "judge_cache": judge_count}
