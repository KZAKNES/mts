"""Подготовка почасовой панели загрузки вышек из сырых xlsx.

Загрузка вышки в час (conc) = пользователь-часы за час = среднее число одновременно подключённых пользователей.
Логика очистки совпадает с notebooks/00_data/01_prepare.ipynb: дубликаты, finish < start, склейка записей
одного пользователя на одной вышке при зазоре <= MERGE_GAP_S (параллельные соединения, 3-часовая нарезка, стыки файлов).
xlsx читается потоково из XML: это в разы быстрее pd.read_excel и не требует python-calamine.
"""
from __future__ import annotations
import glob, re, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

MERGE_GAP_S = 60
T0 = pd.Timestamp("2014-06-01")          # начало панели (включительно)
T1 = pd.Timestamp("2014-12-01")          # конец панели (исключая)
N_HOURS = int((T1 - T0).total_seconds() // 3600)
_ROW = re.compile(rb"<row [^>]*>(.*?)</row>", re.S)
_CELL = re.compile(rb'<c r="([A-G])\d+"[^>]*><v>([^<]*)</v>')


def read_xlsx(path) -> pd.DataFrame:
    """Колонки файла: A месяц, B день, C start, D end (серийные даты Excel), E lat, F lon, G user (индекс shared string)."""
    z = zipfile.ZipFile(path)
    rows, buf = [], b""
    with z.open("xl/worksheets/sheet1.xml") as fh:
        while True:
            chunk = fh.read(1 << 24)
            if not chunk:
                break
            buf += chunk
            k = buf.rfind(b"</row>")
            if k < 0:
                continue
            seg, buf = buf[: k + 6], buf[k + 6:]
            for m in _ROW.finditer(seg):
                d = dict(_CELL.findall(m.group(1)))
                if b"C" in d and b"D" in d and b"G" in d and float(d[b"C"]) > 1000:   # >1000: пропуск строки-заголовка
                    rows.append((float(d[b"C"]), float(d[b"D"]), float(d.get(b"E", b"nan")),
                                 float(d.get(b"F", b"nan")), int(d[b"G"])))
    strings = re.findall(rb"<t[^>]*>([^<]*)</t>", z.read("xl/sharedStrings.xml"))
    a = np.array(rows, dtype="float64")
    return pd.DataFrame({"s": a[:, 0], "e": a[:, 1], "lat": a[:, 2], "lon": a[:, 3],
                         "user": [strings[i].decode() for i in a[:, 4].astype(int)]})


def load_records(raw_dir) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Читает все data_*.xlsx, чистит. Возвращает (записи, журнал очистки)."""
    files = sorted(glob.glob(str(Path(raw_dir) / "data_*.xlsx")))
    if len(files) != 12:
        raise FileNotFoundError(f"ожидалось 12 файлов data_*.xlsx в {raw_dir}, найдено {len(files)}")
    df = pd.concat([read_xlsx(p) for p in files], ignore_index=True)
    base = pd.Timestamp("1899-12-30")
    df["start"] = (base + pd.to_timedelta(df.s, unit="D")).dt.round("s")
    df["finish"] = (base + pd.to_timedelta(df.e, unit="D")).dt.round("s")
    log = [("исходные записи", len(df))]
    df = df[df.finish >= df.start]; log.append(("finish < start", len(df)))
    df = df.drop_duplicates(["user", "start", "finish", "lat", "lon"]); log.append(("точные дубликаты", len(df)))
    log = pd.DataFrame(log, columns=["шаг", "осталось"])
    log["удалено"] = -log.осталось.diff().fillna(0).astype(int)
    return df.drop(columns=["s", "e"]), log


def make_sessions(df: pd.DataFrame):
    """Записи с координатами -> сессии (user x tower, склейка при зазоре <= MERGE_GAP_S). Возвращает (сессии, справочник вышек)."""
    d = df.dropna(subset=["lat", "lon"]).copy()
    towers = d[["lat", "lon"]].drop_duplicates().sort_values(["lat", "lon"]).reset_index(drop=True)
    towers["tid"] = np.arange(len(towers))
    d = d.merge(towers, on=["lat", "lon"])
    d["us"] = d.start.astype("int64") // 10**9
    d["ue"] = d.finish.astype("int64") // 10**9
    d = d.sort_values(["user", "tid", "us", "ue"]).reset_index(drop=True)
    key = d.user.astype("category").cat.codes.astype("int64") * 10000 + d.tid
    prev = d.groupby(key, sort=False).ue.cummax().groupby(key, sort=False).shift()
    d["sq"] = (prev.isna() | (d.us > prev + MERGE_GAP_S)).cumsum()
    S = (d.groupby("sq").agg(tid=("tid", "first"), user=("user", "first"), s=("us", "min"), e=("ue", "max"))
          .reset_index(drop=True))
    return S, towers


def hourly_panel(S: pd.DataFrame) -> pd.DataFrame:
    """Разрезает сессии по часам: conc (пользователь-часы), users (уникальных), nsess (сессий). Только непустые вышко-часы."""
    t0, t1 = int(T0.value // 10**9), int(T1.value // 10**9)
    S = S[(S.e > t0) & (S.s < t1)].copy()
    S["s"] = S.s.clip(lower=t0); S["e"] = S.e.clip(upper=t1)
    h0 = (S.s - t0) // 3600
    h1 = np.maximum((S.e - 1 - t0) // 3600, h0)
    cnt = (h1 - h0 + 1).values
    idx = np.repeat(np.arange(len(S)), cnt)
    hh = h0.values[idx] + (np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt))
    a = np.maximum(S.s.values[idx], t0 + hh * 3600)
    b = np.minimum(S.e.values[idx], t0 + (hh + 1) * 3600)
    E = pd.DataFrame({"tid": S.tid.values[idx], "h": hh, "sec": np.clip(b - a, 0, 3600), "user": S.user.values[idx]})
    E = E[E.sec > 0]
    g = E.groupby(["tid", "h"])
    return pd.DataFrame({"conc": g.sec.sum() / 3600, "users": g.user.nunique(), "nsess": g.size()}).reset_index()


def build(raw_dir, out_dir):
    """Полный шаг подготовки. Пишет hourly_load.csv.gz, towers.csv, hourly_load_log.csv в out_dir."""
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    df, log = load_records(raw_dir)
    S, towers = make_sessions(df)
    P = hourly_panel(S)
    P.to_csv(out / "hourly_load.csv.gz", index=False); towers.to_csv(out / "towers.csv", index=False); log.to_csv(out / "hourly_load_log.csv", index=False)
    stats = {"records_clean": len(df), "no_coords_share": float(df.lat.isna().mean()), "sessions": len(S), "towers": len(towers), "tower_hours": len(P)}
    return P, towers, log, stats


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", default="data/raw"); ap.add_argument("--out", default="data/processed")
    a = ap.parse_args(); print(build(a.raw, a.out)[3])
