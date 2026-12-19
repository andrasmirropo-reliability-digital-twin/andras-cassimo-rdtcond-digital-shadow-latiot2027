import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from _paths import *; os.chdir(ROOT)
import numpy as np, pandas as pd, drv
ba, rdt = drv.ba, drv.mg.rdt
d = drv.load(); st = ba.mascara_estavel(d).to_numpy()
c = pd.read_pickle(OUT_+"capture_v2.pkl")
d2 = d[["t_s","tamb_c","host_time"]].merge(c, on="t_s", how="left")
d2["st"] = st
e = d2[d2.st & np.isfinite(d2.hr)].reset_index(drop=True)
lam_ref = float(e.lam_ref.iloc[0]); print("lam_ref FIT", lam_ref*1e9, "n estavel", len(e))
# --- ID13: componentes recalculados pelo modelo (inclui o diodo)
lam, comp = rdt.hazard(e.tj_est_c.to_numpy(), e.tjd_est_c.to_numpy(), e.tamb_h.to_numpy(), e.vin_h.to_numpy(), e.vout_h.to_numpy(), e.iout_h.to_numpy(),
                       e.rds_on_est_ohm.to_numpy(), e.dcr_est_ohm.to_numpy(), e.esr_est_ohm.to_numpy())
rec = e.lambda_sys_h.to_numpy()
print("soma dos componentes vs lambda registrado: max rel", float(np.nanmax(np.abs(lam/rec-1))), "mediana", float(np.nanmedian(lam/rec-1)))
sh = {k: v/lam for k, v in comp.items()}
b10 = (e.t_s // 600).astype(int)
shares = {k: float(pd.Series(v).groupby(b10).median().median()) for k, v in sh.items()}
print("participações (mediana das medianas de 10 min):", shares, "soma", sum(shares.values()))
shares_g = {k: float(np.median(v)) for k, v in sh.items()}; print("participações (mediana global):", shares_g)
# resíduo do diodo como no artigo
res_diodo = (rec - (comp["mosfet"] + comp["inductor"] + comp["capacitor"])) / rec
print("diodo como resto registrado: mediana", float(np.nanmedian(res_diodo)), "diodo pelo modelo:", float(np.median(sh["diode"])))
# --- ID06: ΔHR pareado por incerteza do modelo (cold = <=Q25 Tamb, warm = >=Q75)
q25, q75 = e.tamb_c.quantile(.25), e.tamb_c.quantile(.75)
fr = (e.tamb_c <= q25).to_numpy(); qu = (e.tamb_c >= q75).to_numpy()
rng = np.random.default_rng(20261219)
def sub(mask, k):
    idx = np.flatnonzero(mask); return idx[::max(len(idx)//k, 1)][:k]
K = 3000; fi, qi = sub(fr, K), sub(qu, K)
cols = ["tj_est_c","tj_sd","rds_on_est_ohm","rds_sd","dcr_est_ohm","dcr_sd","esr_est_ohm","esr_sd","tjd_est_c","tamb_h","vin_h","vout_h","iout_h"]
A = {k: e[k].to_numpy(float) for k in cols}
def hr_draw(idx, z):
    tj = A["tj_est_c"][idx] + z[0]*A["tj_sd"][idx]
    rds = np.maximum(A["rds_on_est_ohm"][idx] + z[1]*A["rds_sd"][idx], 1e-3)
    dcr = np.maximum(A["dcr_est_ohm"][idx] + z[2]*A["dcr_sd"][idx], 1e-3)
    esr = np.maximum(A["esr_est_ohm"][idx] + z[3]*A["esr_sd"][idx], 1e-3)
    l, _ = rdt.hazard(tj, A["tjd_est_c"][idx], A["tamb_h"][idx], A["vin_h"][idx], A["vout_h"][idx], A["iout_h"][idx], rds, dcr, esr)
    return np.median(l)/lam_ref
nom = lambda idx: hr_draw(idx, np.zeros(4))
d_nom = nom(qi) - nom(fi); print("ΔHR nominal", d_nom, nom(fi), nom(qi))
B = 1500; res = {}
for nome, rho in (("compartilhado (rho=1)", 1.0), ("independente (rho=0)", 0.0), ("rho=0,5", 0.5)):
    dd = []; mw = []; mc = []
    for _ in range(B):
        zc = rng.standard_normal(4)
        zw = rho*zc + np.sqrt(1-rho**2)*rng.standard_normal(4)
        hc, hw = hr_draw(fi, zc), hr_draw(qi, zw); dd.append(hw-hc); mw.append(hw); mc.append(hc)
    dd = np.array(dd); res[nome] = {"dHR_mediana": float(np.median(dd)), "ic95": [float(np.percentile(dd,2.5)), float(np.percentile(dd,97.5))], "frac_dHR_positivo": float(np.mean(dd>0)),
                                      "HR_frio_ic95": [float(np.percentile(mc,2.5)), float(np.percentile(mc,97.5))], "HR_quente_ic95": [float(np.percentile(mw,2.5)), float(np.percentile(mw,97.5))]}
    print(nome, res[nome])
json.dump({"lam_ref_FIT": lam_ref*1e9, "shares_10min": shares, "shares_global": shares_g, "dHR_nominal": float(d_nom), "pareado": res,
           "Q25": float(q25), "Q75": float(q75), "n_frio_amostra": int(len(fi)), "n_quente_amostra": int(len(qi))}, open(OUT_+"paired.json","w"), indent=1)
