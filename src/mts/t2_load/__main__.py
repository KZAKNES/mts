"""Запуск без ноутбуков: python -m mts.t2_load --raw data/raw --proc data/processed --out reports/t2_load"""
import argparse, json
from pathlib import Path
from . import panel, model as M

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--raw", default="data/raw"); ap.add_argument("--proc", default="data/processed")
ap.add_argument("--out", default="reports/t2_load"); ap.add_argument("--top", type=int, default=600)
a = ap.parse_args()
if not (Path(a.proc) / "hourly_load.csv.gz").exists():
    print(panel.build(a.raw, a.proc)[3])
D, towers, _ = M.load_panel(a.proc, a.top); D, feats, _ = M.add_features(D, towers)
trn, val, tst = M.split(D); mdl = M.fit(trn, feats)
res = {}
for nm, d in [("valid", val), ("test", tst)]:
    p = M.predict(mdl, d, feats); res[nm] = {"model": M.regression_metrics(d.conc, p), "lag1": M.regression_metrics(d.conc, d.lag1.fillna(0))}
Path(a.out).mkdir(parents=True, exist_ok=True); json.dump(res, open(Path(a.out) / "metrics_cli.json", "w"), indent=2); print(json.dumps(res, indent=1))
