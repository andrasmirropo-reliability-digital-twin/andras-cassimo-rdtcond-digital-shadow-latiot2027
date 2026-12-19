import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from _paths import *; os.chdir(ROOT)
import numpy as np, pandas as pd, yaml, drv
ba, mg = drv.ba, drv.mg
d = drv.load()
tw0 = yaml.safe_load(open("twin/config_gemeo.yaml", encoding="utf-8"))
sig0 = {k: v for k, v in tw0["motor"]["sigma_padrao"].items() if k in ("vin_v","iin_a","vout_v","iout_a","tcase_c","tamb_c")} if "sigma_padrao" in tw0["motor"] else None
print("sigma_padrao no motor:", sig0)
x = drv.inputs(d, "v2").iloc[:60000]
def go(q, s):
    ba.CFG["ekf"]["q_param"] = q
    sg = None if s == 1 and sig0 is None else {k: v * s for k, v in sig0.items()} if sig0 else None
    m, _ = ba.motor(1.0, sigma=sg); m.reset("E10_LONG_R01")
    nis = []; t_on = None
    for r in x.itertuples():
        u = {c: getattr(r, c) for c in ba.CH}; u["tcase_diode_c"] = float("nan")
        o = m.processar(float(r.t_s), u, r.phase)
        if o is None or not o.get("ligado"): continue
        if t_on is None: t_on = r.t_s
        if r.t_s >= t_on + 900: nis.append(o.get("nis", np.nan))
    n = np.array(nis, float); n = n[np.isfinite(n)]
    return float(np.median(n)), float(n.mean()), len(n)
out = {}
for nome, q, s in [("base Q=1e-6, sigma x1", 1e-6, 1), ("Q x100", 1e-4, 1), ("Q /100", 1e-8, 1), ("sigma x0.1 (R /100)", 1e-6, 0.1), ("sigma x0.3 (R /11)", 1e-6, 0.3), ("sigma x3", 1e-6, 3)]:
    out[nome] = go(q, s); print(nome, out[nome], flush=True)
json.dump(out, open(OUT_+"sens_nis.json", "w"), indent=1)
