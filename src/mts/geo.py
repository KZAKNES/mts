"""Геометрия."""
from __future__ import annotations

import numpy as np

EARTH_R = 6_371_000.0


def haversine_m(lat1, lon1, lat2, lon2):
    """Расстояние по сфере в метрах (векторизовано)."""
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(x, dtype="float64")) for x in (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_R * np.arcsin(np.sqrt(a))
