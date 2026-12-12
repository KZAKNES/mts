"""Загрузка подготовленных данных (data/processed, создаются notebooks/00_data/01_prepare и mts.features.sessions)."""
from __future__ import annotations

import pandas as pd

from mts.config import PROCESSED


def _read(name: str, columns=None) -> pd.DataFrame:
    path = PROCESSED / name
    if not path.exists():
        raise FileNotFoundError(f"{path} не найден — запустите notebooks/00_data/01_prepare.ipynb и python -m mts.features.sessions (см. README)")
    return pd.read_parquet(path, columns=columns)


def load_sessions(columns=None) -> pd.DataFrame:
    """Сессии: session_id, user_id, tower_id (-1 = без координат), lat, lon, start, finish, duration_s, has_tower, ..."""
    return _read("sessions.parquet", columns)


def load_records(columns=None) -> pd.DataFrame:
    """Очищенные исходные записи (до склейки в сессии)."""
    return _read("records.parquet", columns)


def load_towers() -> pd.DataFrame:
    """Справочник вышек: tower_id, lat, lon."""
    return _read("towers.parquet")


def load_features(columns=None) -> pd.DataFrame:
    """Point-in-time признаки сессий (mts.features.sessions), по одной строке на session_id."""
    return _read("features.parquet", columns)
