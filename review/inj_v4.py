import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from _paths import *; os.chdir(ROOT)
import numpy as np, pandas as pd, drv
ba = drv.ba
d = drv.load(); st = ba.mascara_estavel(d).to_numpy(); e = d[st].dropna(subset=["iout_a","iout_cal_v1_a","tamb_c"]).reset_index(drop=True)
T = e.tamb_c.to_numpy(); ratio0 = (e.iout_cal_v1_a / e.iout_a).to_numpy()
sl = np.polyfit(T, ratio0, 1); resid = ratio0 - np.polyval(sl, T)            # ruído e estrutura não ligada à temperatura
ids = (np.arange(len(e))//(3600*3)).astype(int); blocos = [np.flatnonzero(ids == k) for k in np.unique(ids)]
rng = np.random.default_rng(7)
def ic(r):
    reps = []
    for _ in range(400):
        idx = np.concatenate([blocos[k] for k in rng.integers(0, len(blocos), len(blocos))]); reps.append(np.polyfit(T[idx], r[idx], 1)[0])
    return np.percentile(reps, [2.5, 97.5]), np.polyfit(T, r, 1)[0]
out = {"deriva_real": None, "faixa_T_C": float(T.max()-T.min()), "injecoes": {}}
(lo, hi), s = ic(ratio0); out["deriva_real"] = {"inclinacao_por_C": float(s), "ic95": [float(lo), float(hi)], "razao_media": float(ratio0.mean())}
for nome, g in [("0 (sem falha)", 0.0), ("20 ppm/°C (limite da ficha)", 20e-6), ("0,02 %/°C", 2e-4), ("0,05 %/°C", 5e-4), ("0,1 %/°C", 1e-3), ("0,5 %/°C", 5e-3)]:
    r = 1.0 + resid + g * (T - T.mean())
    (lo, hi), s = ic(r)
    out["injecoes"][nome] = {"inclinacao_por_C": float(s), "ic95": [float(lo), float(hi)], "detectada": bool(lo > 0 or hi < 0), "efeito_na_faixa_%": float(100 * g * (T.max() - T.min()))}
json.dump(out, open(OUT_+"inject_v4.json", "w"), indent=1, ensure_ascii=False); print(json.dumps(out, indent=1, ensure_ascii=False))
