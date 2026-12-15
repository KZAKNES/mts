"""Модель оценки загруженности вышки: признаки, обучение, метрики, уровни загрузки.

Постановка: по данным до конца часа t-1 оценить загрузку вышки conc[t] (среднее число одновременных пользователей в час t).
Индекс загрузки = прогноз / ёмкость вышки; ёмкость = P90 загрузки вышки на train (не меньше CAP_MIN).
Разбиение по времени: train июнь-сентябрь, valid октябрь, test ноябрь. Все признаки строго по прошлому, статистики вышек только по train.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import (average_precision_score, f1_score, mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score)
from .panel import N_HOURS, T0

SEED = 42
H_VAL = 122 * 24                  # 1 октября 00:00
H_TEST = 153 * 24                 # 1 ноября 00:00
WARMUP = 336                      # часов на прогрев лагов (максимальный лаг)
CAP_MIN = 1.0
LEVELS = ["low", "medium", "high", "overload"]
EDGES = [0.5, 0.8, 1.0]           # границы индекса загрузки между уровнями
HOLIDAY = ("2014-10-01", "2014-10-08")   # национальный праздник КНР
OUTAGE_DAY = 133                  # 12 октября: почти нет сессий (сбой сбора данных)
HGB_PARAMS = dict(learning_rate=0.06, max_iter=400, max_leaf_nodes=63, min_samples_leaf=100,
                  l2_regularization=1.0, early_stopping=False, random_state=SEED)
BASELINES = {"прошлый час (lag1)": "lag1", "тот же час неделю назад (lag168)": "lag168",
             "среднее за 24 ч (rm24)": "rm24", "среднее вышка×день×час (train)": "how_mean"}


def load_panel(proc_dir, top: int = 600):
    """Плотная панель top самых загруженных (по train) вышек x все часы. Вышки выбираются только по train."""
    proc = Path(proc_dir)
    P = pd.read_csv(proc / "hourly_load.csv.gz")
    towers = pd.read_csv(proc / "towers.csv")
    sel = P[P.h < H_VAL].groupby("tid").conc.sum().sort_values(ascending=False).index[:top].values
    idx = pd.MultiIndex.from_product([sel, np.arange(N_HOURS)], names=["tid", "h"])
    D = (P[P.tid.isin(sel)].set_index(["tid", "h"]).reindex(idx).fillna(0).reset_index()
         .sort_values(["tid", "h"]).reset_index(drop=True))
    return D, towers, P


def add_features(D: pd.DataFrame, towers: pd.DataFrame):
    """Лаги, скользящие, календарь, статистики вышки по train. Возвращает (D, список признаков, статистики вышек)."""
    D = D.copy(); g = D.groupby("tid")
    for k in [1, 2, 3, 6, 12, 24, 48, 168, 336]:
        D[f"lag{k}"] = g.conc.shift(k)
    D["users_lag1"] = g.users.shift(1); D["nsess_lag1"] = g.nsess.shift(1)
    sg = g.conc.shift(1).groupby(D.tid)
    for w in [3, 6, 24, 168]:
        D[f"rm{w}"] = sg.transform(lambda x, w=w: x.rolling(w, min_periods=1).mean())
    D["rstd24"] = sg.transform(lambda x: x.rolling(24, min_periods=2).std())
    D["rmax24"] = sg.transform(lambda x: x.rolling(24, min_periods=1).max())
    D["trend"] = D.lag1 - D.lag2
    ts = T0 + pd.to_timedelta(D.h, unit="h")
    D["hour"] = ts.dt.hour.values; D["dow"] = ts.dt.dayofweek.values; D["weekend"] = (D.dow >= 5).astype(int)
    D["hs"] = np.sin(2 * np.pi * D.hour / 24); D["hc"] = np.cos(2 * np.pi * D.hour / 24)
    D["holiday"] = ((ts >= HOLIDAY[0]) & (ts < HOLIDAY[1])).values.astype(int)
    D["outage"] = ((D.h // 24) == OUTAGE_DAY).astype(int)
    tr = D.h < H_VAL                                           # статистики вышек - только train
    st = D[tr].groupby("tid").conc.agg(t_mean="mean", t_std="std", t_p90=lambda x: x.quantile(.9),
                                       t_p95=lambda x: x.quantile(.95), t_max="max")
    st["t_busy"] = D[tr & (D.conc > 0)].groupby("tid").size() / D[tr].groupby("tid").size()
    how = D[tr].groupby(["tid", "dow", "hour"]).conc.mean().rename("how_mean")
    D = D.merge(st, left_on="tid", right_index=True).merge(how, left_on=["tid", "dow", "hour"], right_index=True, how="left")
    D = D.merge(towers.set_index("tid")[["lat", "lon"]], left_on="tid", right_index=True).sort_values(["tid", "h"]).reset_index(drop=True)
    feats = [c for c in D.columns if c not in ("tid", "h", "conc", "users", "nsess")]
    return D, feats, st


def split(D: pd.DataFrame):
    m = D.h >= WARMUP
    return D[m & (D.h < H_VAL)], D[(D.h >= H_VAL) & (D.h < H_TEST)], D[D.h >= H_TEST]


def fit(trn: pd.DataFrame, feats: list[str]) -> HistGradientBoostingRegressor:
    """Обучение на log1p(conc): целевая сильно скошена, большинство вышко-часов - малая нагрузка."""
    return HistGradientBoostingRegressor(**HGB_PARAMS).fit(trn[feats], np.log1p(trn.conc))


def predict(mdl, d: pd.DataFrame, feats: list[str]) -> np.ndarray:
    return np.expm1(mdl.predict(d[feats])).clip(0)


def regression_metrics(y, p) -> dict:
    return {"MAE": float(mean_absolute_error(y, p)), "RMSE": float(mean_squared_error(y, p) ** .5), "R2": float(r2_score(y, p))}


def capacity(d: pd.DataFrame) -> np.ndarray:
    return np.maximum(d.t_p90.values, CAP_MIN)


def level(idx) -> np.ndarray:
    return np.digitize(idx, EDGES)


def overload_metrics(d: pd.DataFrame, score: np.ndarray, thr: float = 1.0) -> dict:
    """Перегрузка = факт > ёмкости вышки. score - индекс загрузки (прогноз/ёмкость)."""
    y = d.conc.values > capacity(d)
    return {"base_rate": float(y.mean()), "PR_AUC": float(average_precision_score(y, score)),
            "precision": float(precision_score(y, score > thr, zero_division=0)),
            "recall": float(recall_score(y, score > thr)), "F1": float(f1_score(y, score > thr)), "thr": float(thr)}


def best_threshold(d: pd.DataFrame, score: np.ndarray, grid=np.arange(0.4, 1.31, 0.05)) -> tuple[float, pd.DataFrame]:
    """Порог индекса на valid по максимуму F1. Возвращает (порог, таблица)."""
    tab = pd.DataFrame([overload_metrics(d, score, t) for t in grid])
    return float(tab.loc[tab.F1.idxmax(), "thr"]), tab
