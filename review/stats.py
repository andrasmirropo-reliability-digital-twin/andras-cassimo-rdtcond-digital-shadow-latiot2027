import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from _paths import *; os.chdir(ROOT)
import numpy as np, pandas as pd, drv
d = drv.load()
st = drv.ba.mascara_estavel(d.assign(ligado=d.ligado)).to_numpy()
t = d.host_time
res = {}
for name in ["v2_new","v1_new","raw_new","raw_old","v1_old","v2_old"]:
    f = f"{OUT_}out_{name}.csv.gz"
    if not os.path.exists(f): continue
    o = pd.read_csv(f)
    o = d[["t_s","host_time"]].merge(o, on="t_s", how="left")
    e = o[st]
    b12 = e.groupby((e.t_s//(12*3600)).astype(int)).hr.median()
    m10 = e.groupby(e.host_time.dt.floor("10min")).hr.mean()
    res[name] = {"n": int(e.hr.notna().sum()), "hr_mediana": float(e.hr.median()), "hr_p05": float(e.hr.quantile(.05)), "hr_p95": float(e.hr.quantile(.95)),
                 "faixa_10min": [float(m10.min()), float(m10.max())], "blocos12h": [round(float(x),2) for x in b12.values],
                 "tj_mediana": float(e.tj.median()), "nis_mediana": float(e.nis.median()), "lam_mediana": float(e.lam.median())}
print(json.dumps(res, indent=1))
json.dump(res, open(OUT_+"stats_variants.json","w"), indent=1)
