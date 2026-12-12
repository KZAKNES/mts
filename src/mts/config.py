"""Общие пути, периоды и календарь проекта. Все пути считаются от корня репозитория, а не от cwd."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"            # исходные xlsx
PROCESSED = ROOT / "data" / "processed"     # sessions / records / towers / features .parquet
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"

SEED = 42

# Разбиение только по времени: train < TRAIN_END <= valid < VALID_END <= test
DATA_START = pd.Timestamp("2014-06-01")
TRAIN_END = pd.Timestamp("2014-10-01")
VALID_END = pd.Timestamp("2014-11-01")

# Календарь: праздники КНР и день сбоя сбора данных (см. notebooks/00_data/02_eda)
CN_HOLIDAYS = pd.to_datetime(["2014-06-02", "2014-09-08"] + [f"2014-10-0{d}" for d in range(1, 8)])
OUTAGE_DAYS = pd.to_datetime(["2014-10-12"])


def task_dirs(task: str) -> tuple[Path, Path]:
    """Папки отчётов и моделей задачи (создаются при первом обращении), например task_dirs("t1_session")."""
    rep, mod = REPORTS / task, MODELS / task
    rep.mkdir(parents=True, exist_ok=True)
    mod.mkdir(parents=True, exist_ok=True)
    return rep, mod
