"""Point-in-time счётчики: по событиям (key, t) для запроса (key, t_q) видно только события с t < t_q (строго).

Используется для признаков и baseline без утечек (см. mts.t1_session.next_tower).
Время — целые секунды от T0 (tsec), ключ — целое int64 (key собирает составной ключ).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

T0 = pd.Timestamp("2014-05-01")
NT = 3072                      # множитель составного ключа, > max tower_id (3041)
SHIFT = np.int64(1 << 26)      # секунды от T0 помещаются в 26 бит (~2 года)


def tsec(x: pd.Series) -> np.ndarray:
    return ((x - T0) // pd.Timedelta(seconds=1)).to_numpy("int64")


def key(*parts) -> np.ndarray:
    """Составной ключ из (uid, tower, tower, small) — каждый следующий множитель по NT."""
    k = np.asarray(parts[0], dtype=np.int64)
    for p in parts[1:]:
        k = k * NT + np.asarray(p, dtype=np.int64)
    return k


class PIT:
    """События (key, t[, w, val]). Для запросов (key, t) — по событиям с тем же key и t_e < t (строго):
    число, сумма весов, время и значение последнего события."""

    def __init__(self, k, t, w=None, val=None):
        k, t = np.asarray(k, np.int64), np.asarray(t, np.int64)
        self.uk, dense = np.unique(k, return_inverse=True)
        comp = dense.astype(np.int64) * SHIFT + t
        o = np.argsort(comp, kind="stable")
        self.comp, self.t = comp[o], t[o]
        self.cw = None if w is None else np.concatenate([[0.0], np.cumsum(np.asarray(w, float)[o])])
        self.val = None if val is None else np.asarray(val)[o]

    def _range(self, k, t):
        k, t = np.asarray(k, np.int64), np.asarray(t, np.int64)
        pos = np.searchsorted(self.uk, k).clip(max=len(self.uk) - 1)
        found = self.uk[pos] == k
        base = pos.astype(np.int64) * SHIFT
        lo = np.searchsorted(self.comp, base, "left")
        hi = np.searchsorted(self.comp, base + t, "left")
        hi = np.where(found, hi, lo)
        return lo, hi

    def count(self, k, t):
        lo, hi = self._range(k, t)
        return (hi - lo).astype(np.float32)

    def wsum(self, k, t):
        lo, hi = self._range(k, t)
        return (self.cw[hi] - self.cw[lo]).astype(np.float32)

    def last_t(self, k, t):
        lo, hi = self._range(k, t)
        return np.where(hi > lo, self.t[np.maximum(hi - 1, 0)], -1)

    def last_val(self, k, t, default=-1):
        lo, hi = self._range(k, t)
        return np.where(hi > lo, self.val[np.maximum(hi - 1, 0)], default)


def leader_events(k, t, v):
    """События смены лидера «самое частое v для ключа k» (running mode). Возвращает (k, t, v)."""
    o = np.argsort(t, kind="stable")
    df = pd.DataFrame({"k": np.asarray(k)[o], "v": np.asarray(v)[o], "t": np.asarray(t)[o]})
    c = df.groupby(["k", "v"], sort=False).cumcount() + 1
    prev_max = c.groupby(df.k, sort=False).cummax().groupby(df.k, sort=False).shift().fillna(0)
    lead = (c > prev_max).to_numpy()
    return df.k.to_numpy()[lead], df.t.to_numpy()[lead], df.v.to_numpy()[lead]
