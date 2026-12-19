import sys, time, json, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from _paths import *; os.chdir(ROOT)
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(ROOT/"scripts"))
import importlib.util
spec = importlib.util.spec_from_file_location("ba", str(ROOT/"scripts/16_bench_analysis.py"))
ba = importlib.util.module_from_spec(spec); spec.loader.exec_module(ba)
mg = ba.mg
ROOT = ba.ROOT
GRID_OLD = GRID_OLD
KIN, KOUT = ba.CFG["calibracao"]["k_iin"], ba.CFG["calibracao"]["k_iout"]

def load():
    d = pd.read_csv(ROOT/"data/experimental/processed/E10v2_run01_1hz.csv.gz", low_memory=False)
    d["host_time"] = pd.to_datetime(d.host_time)
    return d

def inputs(d, cur):
    x = d[["host_time","t_s","vin_v","iin_a","vout_v","iout_a","tcase_c","tamb_c","vl_mv","phase","tamb_c"]].loc[:, ~pd.Index(["host_time","t_s","vin_v","iin_a","vout_v","iout_a","tcase_c","tamb_c","vl_mv","phase","tamb_c"]).duplicated()].copy()
    if cur == "v1":
        x["iin_a"], x["iout_a"] = d.iin_cal_v1_a, d.iout_cal_v1_a
    elif cur == "raw":
        x["iin_a"], x["iout_a"] = d.iin_cal_v1_a / KIN, d.iout_cal_v1_a / KOUT
    return x

def run(d, cur, grid_old, ic=False, n=None):
    x = inputs(d, cur)
    if n: x = x.iloc[:n]
    cache0 = mg.rdt.CACHE
    if grid_old: mg.rdt.CACHE = GRID_OLD
    try:
        m, _ = ba.motor(ba.CFG["ekf"]["dt_s"]); m.reset("E10_LONG_R01")
        passo = ba.CFG["ekf"]["hr_ic95_passo_s"]; prox = 0.0; rows = []
        for r in x.itertuples():
            u = {c: getattr(r, c) for c in ba.CH}; u["tcase_diode_c"] = float("nan")
            for c in ("vl_mv","ripple_vpp_v"): u[c] = getattr(r, c, float("nan"))
            o = m.processar(float(r.t_s), u, r.phase)
            if o is None: continue
            lo = hi = float("nan")
            if ic and o.get("ligado") and r.t_s >= prox:
                lo, hi = m.hr_ic95(o); prox = r.t_s + passo
            rows.append((r.t_s, o.get("ligado"), o.get("tj_est_c"), o.get("hr"), o.get("nis"), o.get("lambda_sys_h"), o.get("tcase_est_c"), lo, hi))
    finally:
        mg.rdt.CACHE = cache0
    return pd.DataFrame(rows, columns=["t_s","ligado","tj","hr","nis","lam","tcase_est","hr_lo","hr_hi"])
if __name__ == "__main__":
    d = load(); print(len(d), ba.CFG["ekf"])
    t=time.time(); o = run(d, "v2", False, ic=False, n=20000); print("20000 passos sem IC:", time.time()-t, "s")
    t=time.time(); o = run(d, "v2", False, ic=True, n=20000); print("20000 passos com IC:", time.time()-t, "s")
