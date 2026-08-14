"""DuckDB / parquet plumbing.

DuckDB is the offline engine: it reads parquet directly, so there is no load
step and no cluster.  Every offline query in this project goes through here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from core.config import DATA_DIR, get_settings

RAW_TRANSACTIONS = "raw/transactions.parquet"
FEATURES_TABLE = "features/features.parquet"
DECISION_LOG = "decisions/decisions.parquet"


def data_path(relative: str) -> Path:
    root = get_settings().data_path or DATA_DIR
    return Path(root) / relative


def connect(memory_limit: str = "6GB", threads: int | None = None) -> duckdb.DuckDBPyConnection:
    """In-process DuckDB tuned to stay inside a 16GB box."""
    connection = duckdb.connect(database=":memory:")
    connection.execute(f"SET memory_limit='{memory_limit}'")
    connection.execute("SET preserve_insertion_order=false")
    if threads is not None:
        connection.execute(f"SET threads={threads}")
    return connection


def write_parquet(frame: pd.DataFrame, relative_or_path: str | Path) -> Path:
    path = Path(relative_or_path)
    if not path.is_absolute():
        path = data_path(str(relative_or_path))
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False, compression="zstd")
    return path


def read_parquet(relative_or_path: str | Path, columns: list[str] | None = None) -> pd.DataFrame:
    path = Path(relative_or_path)
    if not path.is_absolute():
        path = data_path(str(relative_or_path))
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found - run `make data` (or `python -m data.generate_history`) first"
        )
    return pd.read_parquet(path, columns=columns)


def register_transactions(
    connection: duckdb.DuckDBPyConnection,
    source: str | Path | pd.DataFrame,
    view: str = "txns",
) -> None:
    """Expose the transaction table to SQL as ``view``."""
    if isinstance(source, pd.DataFrame):
        connection.register(f"_{view}_df", source)
        connection.execute(f"CREATE OR REPLACE VIEW {view} AS SELECT * FROM _{view}_df")
        return
    path = Path(source)
    if not path.is_absolute():
        path = data_path(str(source))
    connection.execute(
        f"CREATE OR REPLACE VIEW {view} AS SELECT * FROM read_parquet('{path.as_posix()}')"
    )


def query(connection: duckdb.DuckDBPyConnection, sql: str, **params: Any) -> pd.DataFrame:
    if params:
        return connection.execute(sql, params).df()
    return connection.execute(sql).df()
