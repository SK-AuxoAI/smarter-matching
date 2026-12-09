from __future__ import annotations

import struct
import threading
from typing import Any

try:
    import pyodbc
except ModuleNotFoundError:  # pragma: no cover - local test fallback
    pyodbc = None
from azure.identity import DefaultAzureCredential

from app.config import Settings


SQL_COPT_SS_ACCESS_TOKEN = 1256
_SCOPE = "https://database.windows.net/.default"
_credential = None
_credential_lock = threading.Lock()


def build_connection_string(settings: Settings) -> str:
    return (
        f"Driver={{{settings.sql_driver}}};"
        f"Server=tcp:{settings.sql_server},1433;"
        f"Database={settings.sql_database};"
        f"Encrypt={settings.sql_encrypt};"
        f"TrustServerCertificate={settings.sql_trust_server_certificate};"
        f"Connection Timeout={settings.sql_connection_timeout_seconds};"
    )


def get_access_token_bytes() -> bytes:
    global _credential
    if _credential is None:
        with _credential_lock:
            if _credential is None:
                _credential = DefaultAzureCredential()
    token = _credential.get_token(_SCOPE).token.encode("utf-16-le")
    return struct.pack("<I", len(token)) + token


def connect(settings: Settings):
    if pyodbc is None:
        raise ModuleNotFoundError("pyodbc is required for database connections.")
    pyodbc.pooling = True
    connection = pyodbc.connect(
        build_connection_string(settings),
        attrs_before={SQL_COPT_SS_ACCESS_TOKEN: get_access_token_bytes()},
    )
    connection.timeout = settings.sql_query_timeout_seconds
    return connection


def fetch_dataframe(connection, sql: str, params: list[Any] | tuple[Any, ...] | None = None):
    import pandas as pd

    return pd.read_sql(sql, connection, params=params)


def executemany(connection, sql: str, rows: list[tuple[Any, ...]], *, fast: bool = False) -> None:
    if not rows:
        return
    cursor = connection.cursor()
    if not fast:
        cursor.fast_executemany = False
        cursor.executemany(sql, rows)
        connection.commit()
        return

    # SHAP rows have bounded identifiers and fixed feature names. Use the
    # SQL Server ODBC bulk path, but keep a rollback-and-safe-fallback path for
    # drivers that still infer an undersized string buffer.
    try:
        cursor.fast_executemany = True
        cursor.executemany(sql, rows)
        connection.commit()
    except Exception:
        connection.rollback()
        cursor = connection.cursor()
        cursor.fast_executemany = False
        cursor.executemany(sql, rows)
        connection.commit()
