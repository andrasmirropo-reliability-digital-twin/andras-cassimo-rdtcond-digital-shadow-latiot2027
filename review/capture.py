import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from _paths import *; os.chdir(ROOT)
import numpy as np, pandas as pd, drv
ba = drv.ba
d = drv.load(); x = drv.inputs(d, "v2")
m, _ = ba.motor(1.0); m.reset("E10_LONG_R01")
keys = ["tj_est_c","tj_sd","rds_on_est_ohm","rds_sd","dcr_est_ohm","dcr_sd","esr_est_ohm","esr_sd","tjd_est_c","tamb_h","vin_h","vout_h","iout_h","hr","lambda_sys_h"]
rows = []
for r in x.itertuples():
    u = {c: getattr(r, c) for c in ba.CH}; u["tcase_diode_c"] = float("nan")
    for c in ("vl_mv","ripple_vpp_v"): u[c] = getattr(r, c, float("nan"))
    o = m.processar(float(r.t_s), u, r.phase)
    if o is None: continue
    rows.append([r.t_s, o.get("ligado")] + [o.get(k, np.nan) for k in keys])
c = pd.DataFrame(rows, columns=["t_s","ligado"]+keys)
c["lam_ref"] = m.lam_ref
c.to_pickle(OUT_+"capture_v2.pkl"); print("ok", len(c), m.lam_ref)
