"""Задача 3: признаки пользователей для кластеризации."""
from __future__ import annotations

import numpy as np
import pandas as pd

from mts.config import OUTAGE_DAYS
from mts.geo import haversine_m

# Признаки, которые идут в кластеризацию
FEATURES = [
    "n_sessions", "median_duration_min", "n_towers", "home_share", "radius_km",
    "mean_move_km", "night_share", "evening_share", "weekend_share",
]
# Скошенные признаки: перед масштабированием берём log1p
LOG_FEATURES = ["n_sessions", "median_duration_min", "n_towers", "radius_km", "mean_move_km"]


def build_user_features(sessions: pd.DataFrame, max_gap_min: float = 120) -> pd.DataFrame:
    """Одна строка на пользователя (колонка user_id + FEATURES).

    sessions — результат mts.io.load_sessions(). Сессии без координат (tower_id = -1)
    и день сбоя сбора данных (OUTAGE_DAYS) не используются.
    Перемещение считается только между соседними сессиями с паузой не больше max_gap_min минут.
    """
    s = sessions[sessions["tower_id"] >= 0]
    s = s[~s["start"].dt.normalize().isin(OUTAGE_DAYS) & (s["duration_s"] > 0)]
    s = s.sort_values(["user_id", "start"]).reset_index(drop=True)
    g = s.groupby("user_id", sort=False)

    # Расстояние до предыдущей сессии пользователя (км), только при небольшой паузе
    gap_min = (s["start"] - g["finish"].shift(1)).dt.total_seconds() / 60
    move_km = haversine_m(s["lat"], s["lon"], g["lat"].shift(1), g["lon"].shift(1)) / 1000
    s["move_km"] = pd.Series(move_km, index=s.index).where(gap_min.between(0, max_gap_min))

    hour = s["start"].dt.hour
    s["duration_min"] = s["duration_s"] / 60
    s["is_night"] = (hour < 6).astype(int)
    s["is_evening"] = (hour >= 18).astype(int)
    s["is_weekend"] = (s["start"].dt.dayofweek >= 5).astype(int)

    users = s.groupby("user_id").agg(
        n_sessions=("duration_min", "count"),
        median_duration_min=("duration_min", "median"),
        n_towers=("tower_id", "nunique"),
        mean_move_km=("move_km", "mean"),
        night_share=("is_night", "mean"),
        evening_share=("is_evening", "mean"),
        weekend_share=("is_weekend", "mean"),
    )
    users["mean_move_km"] = users["mean_move_km"].fillna(0)

    # Доля времени на самой частой вышке
    on_tower = s.groupby(["user_id", "tower_id"])["duration_s"].sum()
    users["home_share"] = (on_tower / on_tower.groupby(level=0).transform("sum")).groupby(level=0).max()

    # Радиус перемещений: разброс сессий вокруг «центра» пользователя (центр и разброс взвешены по времени)
    w, uid = s["duration_s"], s["user_id"]
    total = w.groupby(uid).sum()
    c_lat = (w * s["lat"]).groupby(uid).sum() / total
    c_lon = (w * s["lon"]).groupby(uid).sum() / total
    d_m = haversine_m(s["lat"], s["lon"], uid.map(c_lat), uid.map(c_lon))
    users["radius_km"] = np.sqrt((w * d_m**2).groupby(uid).sum() / total) / 1000

    return users.reset_index()[["user_id"] + FEATURES]
