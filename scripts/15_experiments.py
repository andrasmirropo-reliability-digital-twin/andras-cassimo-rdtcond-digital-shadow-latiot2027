#!/usr/bin/env python3
"""E08 — Experimentos S2–S6 do RDT-Cond sobre os cenários sintéticos (Roteiro, Seções 11–15).

  s2  inferência de estados com a telemetria de referência (splits validation e test)
  s3  telemetria completa × reduzida × ampliada (mesmos cenários de test)
  s4  qualidade da aquisição, um fator por vez (taxa, bits, dropout, ruído, viés) — test
  s5  sensibilidade de hazard e R_H aos estressores (elasticidades, Eq. 19–20)
  s6  robustez: cenários external, ruído maior, sem recalibração
  obs  posto da matriz de observabilidade do EKF (v8): ponto fixo e pontos de operação empilhados
  s5aud auditoria do S5 (v8, 20/11/2026): decomposição do HR do caso referência e sensibilidade aos pesos de λ0,i
Ajustes (Q do EKF) feitos apenas em development (`tune`). Test é usado só na avaliação.

  figs figuras da dissertação (E06, S3, S5, S6 e cadeia causal) a partir dos logs/dados já gerados
Uso: python scripts/15_experiments.py tune|s2|s3|s4|s5|s5aud|obs|s6|figs|all
"""
from __future__ import annotations
import importlib.util, json, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m
rdt = _load("rdt", "14_rdt_cond.py")
rm = rdt.rm

SEED = 20260714
BURN_S = 60
STATES = {"tj_c": ("tj_est_c", "tj_sd"), "tcase_c": ("tcase_est_c", "tcase_sd"),
          "rds_on_ohm": ("rds_on_est_ohm", "rds_sd"), "dcr_ohm": ("dcr_est_ohm", "dcr_sd"),
          "esr_ohm": ("esr_est_ohm", "esr_sd")}
PRIOR_SD = {"rds_on_ohm": 0.05, "dcr_ohm": 0.15 / 0.258 * rdt.DCR0, "esr_ohm": 0.10}   # igual ao P inicial do EKF (scripts/14)
LOGS = Path("results/logs"); TABLES = Path("results/tables"); FIGS = Path("results/figures")
CHANNELS = ["vin_v", "iin_a", "vout_v", "iout_a", "tcase_c", "tamb_c"]


def classify(m: dict, state: str) -> str:
    """Regra fixada antes da execução (registrada em metadata/E08_decisions.csv)."""
    if state not in PRIOR_SD:
        return "estimável" if m["coverage95"] >= 0.90 else "mal condicionado"
    shrink = m["sd_final_mean"] / PRIOR_SD[state]
    if shrink >= 0.90:
        return "não identificável"
    if m["coverage95"] < 0.80:
        return "mal condicionado"
    if m["nrmse_final"] < 0.30 and m["coverage95"] >= 0.90:
        return "estimável"
    return "condicionado à excitação"


def acquire(gt: pd.DataFrame, noise=0.005, bias_sd=0.0, bits=12, dropout=0.0, rate_hz=1.0, seed=SEED,
            channels=CHANNELS) -> pd.DataFrame:
    """Modelo de medição do roteiro (Eqs. 8–9) aplicado ao ground truth: viés, ruído, quantização, ausência.
    A taxa é reduzida por subamostragem do ground truth de 1 Hz (taxas > 1 Hz exigem regeneração; ver S4)."""
    rng = np.random.default_rng(seed)
    step = max(int(round(1 / rate_hz)), 1)
    df = gt[gt.timestamp_s.astype(int) % step == 0].copy() if rate_hz < 1 else gt.copy()
    for c in ("ripple_vpp_v",):                      # grandezas só do ground truth: não vazam para a telemetria
        if c not in channels and c in df:
            df[c] = np.nan
    if "vl_v" in channels:                           # canal ampliado ⟨V_L⟩ = DCR(T)·⟨I_L⟩; no gerador E06 o indutor está a T_amb
        df["vl_v"] = df.dcr_ohm * (1 + rdt.ALPHA_CU * (df.tamb_c - 25.0)) * df.iout_a
    for c in list(dict.fromkeys(CHANNELS + list(channels))):
        if c not in channels:
            df[c] = np.nan; continue
        x = df[c].to_numpy(float)
        span = max(np.nanmax(x) - np.nanmin(x), abs(np.nanmean(x)))
        b = {s: rng.normal(0, bias_sd * noise * span) for s in df.scenario_id.unique()} if bias_sd > 0 else None
        if b is not None:
            x = x + df.scenario_id.map(b).to_numpy()
        x = x + rng.normal(0, noise * span, len(x))
        lo, hi = np.nanmin(x), np.nanmax(x); lv = 2 ** bits - 1
        x = lo + np.round((x - lo) / (hi - lo) * lv) / lv * (hi - lo)
        x[rng.random(len(x)) < dropout] = np.nan
        df[c] = x
    return df


def run_estimator(tel: pd.DataFrame, sig: dict, th: dict, grid: dict, q_param: float, dt: float, **kw):
    est = rdt.Estimator(th, grid, q_param=q_param, **kw)
    return pd.concat([est.run(g, sig, dt) for _, g in tel.groupby("scenario_id", sort=False)], ignore_index=True)


def evaluate(est: pd.DataFrame, gt: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    m = est.merge(gt, on=["scenario_id", "timestamp_s"], suffixes=("", "_gt"))
    m = m[m.timestamp_s >= BURN_S]
    res = {}
    for s, (ce, cs) in STATES.items():
        e = m[ce] - m[s]; inside = (e.abs() <= 1.96 * m[cs])
        last = m.groupby("scenario_id").tail(1)
        el = last[ce] - last[s]
        rng_truth = gt[s].max() - gt[s].min()
        res[s] = {"mae": float(e.abs().mean()), "rmse": float(np.sqrt((e ** 2).mean())), "bias": float(e.mean()),
                  "nrmse": float(np.sqrt((e ** 2).mean()) / rng_truth) if rng_truth > 0 else None,
                  "rmse_final": float(np.sqrt((el ** 2).mean())),
                  "nrmse_final": float(np.sqrt((el ** 2).mean()) / rng_truth) if rng_truth > 0 else None,
                  "coverage95": float(inside.mean()), "ic95_width_mean": float((2 * 1.96 * m[cs]).mean()),
                  "sd_final_mean": float(last[cs].mean())}
        res[s]["classe"] = classify(res[s], s)
    # hazard: verdade × estimativa
    lam_ref = rdt.lam_ref()
    lt, _ = rdt.hazard(m.tj_c_gt if "tj_c_gt" in m else m.tj_c, m.tj_diode_c, m.tamb_c_gt if "tamb_c_gt" in m else m.tamb_c,
                       m.vin_v_gt if "vin_v_gt" in m else m.vin_v, m.vout_v_gt if "vout_v_gt" in m else m.vout_v,
                       m.iout_a_gt if "iout_a_gt" in m else m.iout_a, m.rds_on_ohm, m.dcr_ohm, m.esr_ohm)
    tjd_est = m.tamb_c + m.pd_est_w * rm.THERMAL["diode"]["rth_ja"]
    le, _ = rdt.hazard(m.tj_est_c, tjd_est, m.tamb_c, m.vin_v, m.vout_v, m.iout_a,
                       m.rds_on_est_ohm, m.dcr_est_ohm, m.esr_est_ohm)
    hr_t, hr_e = lt / lam_ref, le / lam_ref
    rh_t, rh_e = np.exp(-lt * rdt.H_HOURS), np.exp(-le * rdt.H_HOURS)
    res["HR"] = {"mae": float(np.abs(hr_e - hr_t).mean()), "rmse": float(np.sqrt(((hr_e - hr_t) ** 2).mean())),
                 "bias": float((hr_e - hr_t).mean()), "mae_rel": float((np.abs(hr_e - hr_t) / hr_t).mean())}
    res["R_H"] = {"mae": float(np.abs(rh_e - rh_t).mean()), "rmse": float(np.sqrt(((rh_e - rh_t) ** 2).mean())),
                  "bias": float((rh_e - rh_t).mean())}
    m = m.assign(hr_true=hr_t, hr_est=hr_e, rh_true=rh_t, rh_est=rh_e)
    return res, m


def hr_interval_coverage(m: pd.DataFrame, n=300, seed=SEED) -> dict:
    """Cobertura do IC95 de HR no instante final de cada cenário (amostragem dos estados gaussianos)."""
    rng = np.random.default_rng(seed); lam_ref = rdt.lam_ref(); hits, widths = [], []
    for _, r in m.groupby("scenario_id").tail(1).iterrows():
        tj = r.tj_est_c + rng.normal(0, r.tj_sd, n)
        rds = np.maximum(r.rds_on_est_ohm + rng.normal(0, r.rds_sd, n), 1e-3)
        dcr = np.maximum(r.dcr_est_ohm + rng.normal(0, r.dcr_sd, n), 1e-3)
        esr = np.maximum(r.esr_est_ohm + rng.normal(0, r.esr_sd, n), 1e-3)
        tjd = r.tamb_c + r.pd_est_w * rm.THERMAL["diode"]["rth_ja"]
        lam, _ = rdt.hazard(tj, tjd, r.tamb_c, r.vin_v, r.vout_v, r.iout_a, rds, dcr, esr)
        lo, hi = np.percentile(lam / lam_ref, [2.5, 97.5])
        hits.append(lo <= r.hr_true <= hi); widths.append(hi - lo)
    return {"coverage95_final": float(np.mean(hits)), "ic95_width_mean": float(np.mean(widths)), "n": len(hits)}


def ctx():
    th = rdt.load_th(); grid = rdt.build_grid(th)
    cfg = yaml.safe_load(Path("config/experiment_template.yaml").read_text(encoding="utf-8"))
    return th, grid, cfg


def gt_split(split):
    return pd.read_csv(f"data/synthetic/E06_ground_truth_{split}.csv.gz")


def tuned_q() -> float:
    p = LOGS / "E08_tuning.json"
    return json.loads(p.read_text())["q_param_escolhido"] if p.exists() else 1e-8


def cmd_tune():
    """Q dos parâmetros escolhida em development (24 cenários, 8 por perfil) pela cobertura do IC95 de
    RDS(on) mais próxima de 95 % e menor RMSE de Tj."""
    th, grid, cfg = ctx(); gt = gt_split("development")
    ids = gt.groupby("profile_type").scenario_id.unique().apply(lambda a: list(a[:8])).sum()
    gt = gt[gt.scenario_id.isin(ids)]
    tel = acquire(gt, seed=SEED + 100); sig = rdt.sensor_sigma(tel, 0.005, 12)
    out = {}
    for q in (1e-9, 1e-8, 1e-7, 1e-6):
        r, _ = evaluate(run_estimator(tel, sig, th, grid, q, 1.0), gt)
        out[str(q)] = {k: {kk: r[k][kk] for kk in ("rmse", "coverage95")} for k in ("tj_c", "rds_on_ohm", "dcr_ohm")}
        print(q, out[str(q)])
    best = min(out, key=lambda q: abs(out[q]["rds_on_ohm"]["coverage95"] - 0.95) + out[q]["tj_c"]["rmse"])
    (LOGS / "E08_tuning.json").write_text(json.dumps({"split": "development", "n_cenarios": len(ids),
                                                       "candidatos": out, "q_param_escolhido": float(best)},
                                                      indent=2, ensure_ascii=False), encoding="utf-8")
    print("q escolhido", best)


def cmd_s2():
    th, grid, cfg = ctx(); q = tuned_q(); rep = {"q_param": q, "burn_in_s": BURN_S}
    keep = {}
    for split in ("validation", "test"):
        gt = gt_split(split)
        tel = pd.read_csv(f"data/synthetic/E06_telemetry_ref_{split}.csv.gz")
        sig = rdt.sensor_sigma(tel, 0.005, 12)
        est = run_estimator(tel, sig, th, grid, q, 1.0)
        res, m = evaluate(est, gt)
        res["HR_ic95_final"] = hr_interval_coverage(m)
        res["por_perfil"] = {p: {s: evaluate(est[est.scenario_id.isin(g.scenario_id.unique())], g)[0][s]["rmse"]
                                 for s in ("tj_c", "rds_on_ohm", "dcr_ohm", "esr_ohm")}
                             for p, g in gt.groupby("profile_type")}
        res["sanidade"] = {"P_simetrica_positiva": bool(est.p_symmetric_pd.all()),
                           "sem_nan_inf": bool(np.isfinite(est[["tcase_est_c", "rds_on_est_ohm", "dcr_est_ohm",
                                                                "esr_est_ohm"]].to_numpy()).all()),
                           "resistencias_positivas": bool((est[["rds_on_est_ohm", "dcr_est_ohm", "esr_est_ohm"]] > 0).all().all()),
                           "R_H_em_0_1": bool(((m.rh_est >= 0) & (m.rh_est <= 1)).all()),
                           "hazard_nao_negativo": bool((m.hr_est >= 0).all()),
                           "tj_nao_inferior_tamb": float((m.tj_est_c < m.tamb_c - 0.5).mean())}
        rep[split] = res; keep[split] = m
        est.to_csv(f"data/synthetic/E08_S2_estimates_{split}.csv.gz", index=False, float_format="%.6g")
        print(split, {s: (round(res[s]["rmse"], 4), round(res[s]["coverage95"], 3), res[s]["classe"]) for s in STATES})
    (LOGS / "E08_S2.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    fig_s2(keep["test"])


def fig_s2(m):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    ids = m.groupby("profile_type").scenario_id.first().tolist()
    fig, ax = plt.subplots(len(ids), 4, figsize=(12, 2.4 * len(ids)), squeeze=False)
    for i, sid in enumerate(ids):
        g = m[m.scenario_id == sid]
        for j, (s, lab) in enumerate([("tj_c", "T$_J$ [°C]"), ("rds_on_ohm", "R$_{DS(on)}$ [Ω]"),
                                      ("dcr_ohm", "DCR [Ω]"), ("esr_ohm", "ESR [Ω]")]):
            ce, cs = STATES[s]; a = ax[i][j]
            a.plot(g.timestamp_s, g[s], "k", lw=1.2, label="ground truth")
            a.plot(g.timestamp_s, g[ce], color="#4c72b0", lw=1, label="EKF")
            a.fill_between(g.timestamp_s, g[ce] - 1.96 * g[cs], g[ce] + 1.96 * g[cs], color="#4c72b0", alpha=0.2,
                           label="IC95")
            a.set_title(f"{sid} ({g.profile_type.iloc[0]}) — {lab}", fontsize=8); a.grid(alpha=0.3)
            a.tick_params(labelsize=7)
    ax[0][0].legend(fontsize=7); [a.set_xlabel("t [s]", fontsize=8) for a in ax[-1]]
    fig.tight_layout(); fig.savefig(FIGS / "E08_S2_states.png", dpi=170)


def summarize(res):
    return {s: {k: res[s][k] for k in ("rmse", "bias", "coverage95", "ic95_width_mean", "classe")} for s in STATES} | \
        {"HR": res["HR"], "R_H": res["R_H"]}


def run_config(gt, th, grid, q, acq: dict, dt=1.0):
    tel = acquire(gt, **acq)
    sig = rdt.sensor_sigma(tel, acq.get("noise", 0.005), acq.get("bits", 12))
    est = run_estimator(tel, sig, th, grid, q, dt)
    res, m = evaluate(est, gt)
    return res, m


def metr(y, yh):
    y, yh = np.asarray(y, float), np.asarray(yh, float); e = yh - y
    rng = np.ptp(y)
    return {"n": int(len(y)), "mae": float(np.abs(e).mean()), "rmse": float(np.sqrt((e ** 2).mean())),
            "bias": float(e.mean()), "nrmse": float(np.sqrt((e ** 2).mean()) / rng) if rng > 0 else None,
            "max_abs": float(np.abs(e).max())}


S1_VARS = ["vout_v", "il_peak_a", "ripple_vpp_v", "pq_w", "pl_w", "pd_w", "loss_dissipated_w", "efficiency_corr_pct"]


def cmd_s1():
    """S1 — fidelidade do modelo reduzido: (a) pontos-âncora validation/test (E05); (b) auditoria cruzada E06
    (cenários sintéticos reexecutados no SPICE com .temp = Tj; modelo avaliado com T_dev = Tj).
    Métricas MAE, RMSE, viés, NRMSE (Roteiro 10); resíduos por Vin, Iout e Tamb."""
    th = rdt.load_th(); out = {}
    e5 = pd.read_csv("data/simulated/processed/E05_reduced_vs_spice.csv")
    for sp in ("validation", "test"):
        g = e5[e5.split == sp]
        out[f"ancoras_{sp}"] = {v: metr(g[f"{v}_spice"], g[f"{v}_model"]) for v in S1_VARS + ["tj_c"]}
    au_p = Path("data/simulated/processed/E06_audit_spice.csv")
    if au_p.exists():
        au = pd.read_csv(au_p); pts = pd.read_csv("metadata/E06_audit_points.csv").set_index("audit_id")
        rows = []
        for r in au.itertuples():
            p = pts.loc[r.scenario_id]
            x = {"vin_v": p.vin_v, "rload_ohm": p.rload_ohm, "tamb_c": p.tj_c, "rds_on_mult": p.rds_on_multiplier,
                 "esr_ohm": p.esr_ohm, "dcr_ohm": p.dcr_ohm, "l_h": p.l_h, "c_f": p.c_f}
            o = rm.operating_point(x, th, t_dev=p.tj_c)
            rows.append({"audit_id": r.scenario_id, "scenario_id": p.scenario_id, "motivo": p.motivo, "split": p.split,
                         "quality_flag": r.quality_flag, "vin_v": p.vin_v, "iout_a": r.iout_a, "tdev_c": p.tj_c,
                         **{f"{v}_spice": getattr(r, v) for v in S1_VARS}, **{f"{v}_model": o[v] for v in S1_VARS}})
        a = pd.DataFrame(rows); a.to_csv("data/simulated/processed/E08_S1_audit_comparison.csv", index=False)
        ok = a[a.quality_flag != "invalid"]
        for grp, g in (("dominio", ok[ok.split != "external"]), ("external", ok[ok.split == "external"])):
            out[f"auditoria_{grp}"] = {v: metr(g[f"{v}_spice"], g[f"{v}_model"]) for v in S1_VARS}
        out["auditoria_por_motivo_perda_total_rmse_mW"] = {
            m_: 1e3 * metr(g["loss_dissipated_w_spice"], g["loss_dissipated_w_model"])["rmse"] for m_, g in ok.groupby("motivo")}
        out["auditoria_invalidos"] = a[a.quality_flag == "invalid"].audit_id.tolist()
    (LOGS / "E08_S1.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    fig_s1(e5)
    print(json.dumps({k: {v: (round(m["rmse"], 5), round(m["bias"], 5)) for v, m in d.items()} if isinstance(d, dict) and all(isinstance(m, dict) for m in d.values()) else d for k, d in out.items()}, indent=1, ensure_ascii=False))


def fig_s1(e5):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    g = e5[e5.split.isin(["validation", "test"])].copy()
    g["iout"] = g.vin_v * 0 + g["vout_v_spice"] / (g.rload_ohm + rm.R1)
    fig, ax = plt.subplots(3, 3, figsize=(10.5, 7.5))
    for i, (v, lab, k) in enumerate([("vout_v", "resíduo V$_{out}$ [mV]", 1e3), ("pq_w", "resíduo P$_Q$ [mW]", 1e3),
                                     ("loss_dissipated_w", "resíduo perda total [mW]", 1e3)]):
        res = (g[f"{v}_model"] - g[f"{v}_spice"]) * k
        for j, (x, xl) in enumerate([(g.vin_v, "V$_{in}$ [V]"), (g.iout, "I$_{out}$ [A]"), (g.tamb_c, "T$_{amb}$ [°C]")]):
            a = ax[i][j]
            for cond, mk in (("nominal", "o"), ("degraded", "s")):
                m = g.condition == cond
                a.scatter(x[m], res[m], s=16, marker=mk, label={"nominal": "nominal", "degraded": "degradado"}[cond])
            a.axhline(0, color="k", lw=0.7); a.grid(alpha=0.3); a.set_xlabel(xl, fontsize=8); a.set_ylabel(lab, fontsize=8)
            a.tick_params(labelsize=7)
    ax[0][0].legend(fontsize=7)
    fig.suptitle("S1 — resíduos do modelo reduzido × SPICE (pontos-âncora de validação e teste)", fontsize=10)
    fig.tight_layout(); fig.savefig(FIGS / "E08_S1_residuals.png", dpi=170)


def cmd_s3():
    """Mesmos cenários de test; C_tel = Σ b_i f_i (Eq. 17); G_tel = 1 − C_red/C_ref (Eq. 18)."""
    th, grid, cfg = ctx(); q = tuned_q(); gt = gt_split("test")
    configs = {
        "referência (6 canais)": CHANNELS,
        "reduzida: sem Iin": [c for c in CHANNELS if c != "iin_a"],
        "reduzida: sem Tcase": [c for c in CHANNELS if c != "tcase_c"],
        "reduzida: sem Iin e sem Tcase": [c for c in CHANNELS if c not in ("iin_a", "tcase_c")],
        "ampliada: + ripple de Vout": CHANNELS + ["ripple_vpp_v"],
        "ampliada: + ⟨V_L⟩ (INA228 nº3)": CHANNELS + ["vl_v"],
        "ampliada: + ripple e ⟨V_L⟩": CHANNELS + ["ripple_vpp_v", "vl_v"],
    }
    out = {}; c_ref = len(CHANNELS) * 12 * 1.0
    for name, ch in configs.items():
        res, _ = run_config(gt, th, grid, q, {"channels": ch, "seed": SEED + 3})
        c_tel = len(ch) * 12 * 1.0
        out[name] = {"canais": ch, "C_tel_bit_s": c_tel, "G_tel": 1 - c_tel / c_ref, **summarize(res)}
        print(name, {s: (round(res[s]["rmse"], 4), round(res[s]["coverage95"], 3), res[s]["classe"]) for s in STATES})
    (LOGS / "E08_S3.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")


def cmd_s4():
    """Um fator por vez a partir da referência (1 Hz, 12 bits, 0,5 % de ruído, sem viés, sem ausência).
    Taxas de 10/5/2 Hz: ground truth de test regenerado a 10 Hz pelo gerador E06 (--rate 10)."""
    th, grid, cfg = ctx(); q = tuned_q(); gt = gt_split("test"); out = {}
    levels = {"bits": [16, 12, 10, 8], "dropout": [0.0, 0.05, 0.10], "noise": [0.005, 0.01, 0.02],
              "bias_sd": [0.0, 0.5, 1.0]}
    for fac, vals in levels.items():
        for v in vals:
            res, _ = run_config(gt, th, grid, q, {fac: v, "seed": SEED + 4})
            out[f"{fac}={v}"] = summarize(res)
            print(fac, v, {s: (round(res[s]["rmse"], 4), round(res[s]["coverage95"], 3)) for s in ("tj_c", "rds_on_ohm", "dcr_ohm")}, round(res["HR"]["mae_rel"], 3))
    p10 = Path("data/synthetic/E06_ground_truth_test_10hz.csv.gz")
    if p10.exists():
        g10 = pd.read_csv(p10)
        for hz in (10, 5, 2, 1):
            step = int(round(10 / hz))
            g = g10[np.isclose((g10.timestamp_s * 10).round() % step, 0)]
            res, _ = run_config(g, th, grid, q, {"seed": SEED + 4}, dt=1 / hz)
            out[f"rate={hz}Hz"] = summarize(res)
            print("rate", hz, {s: (round(res[s]["rmse"], 4), round(res[s]["coverage95"], 3)) for s in ("tj_c", "rds_on_ohm", "dcr_ohm")})
    (LOGS / "E08_S4.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")


def cmd_s5():
    """Elasticidades E_q = (q/R_H)·ΔR_H/Δq (Eq. 20, Δq = +1 %) e HR nos casos de estresse, pelo modelo
    reduzido com auto-aquecimento (ground truth) e pelo hazard da dissertação."""
    th, grid, cfg = ctx(); lam_ref = rdt.lam_ref()
    def point(vin=48.0, iout=0.18, tamb=25.0, d=0.0):
        x = {"vin_v": vin, "tamb_c": tamb, "rds_on_mult": 1 + 0.30 * d, "esr_ohm": rdt.ESR0 * (1 + d ** 1.3),
             "dcr_ohm": rdt.DCR0 * (1 + 0.40 * d ** 1.1), "l_h": rdt.L0, "c_f": 180e-6 * (1 - 0.10 * d)}
        r = 40.0 / iout
        for _ in range(6):
            o = rm.electrothermal({**x, "rload_ohm": r}, th); r = o["vout_v"] / iout - rm.R1
        o = rm.electrothermal({**x, "rload_ohm": r}, th)
        lam, comp = rdt.hazard(o["tj_c"], o["tj_diode_c"], tamb, vin, o["vout_v"], o["iout_a"],
                               rm.RDS_CARD + 0.30 * d * rm.RDS_DATASHEET, x["dcr_ohm"], x["esr_ohm"])
        return {"tj_c": o["tj_c"], "HR": float(lam / lam_ref), "R_H": float(np.exp(-lam * rdt.H_HOURS)),
                "risco_H": float(1 - np.exp(-lam * rdt.H_HOURS)),
                "contrib": {k: float(v / lam) for k, v in comp.items()}}
    cases = {"referência": {}, "corrente elevada (0,25 A)": {"iout": 0.25}, "Tamb elevada (40 °C)": {"tamb": 40.0},
             "Vin elevada (50 V)": {"vin": 50.0}, "degradação paramétrica (d = 1)": {"d": 1.0},
             "estresse combinado": {"iout": 0.25, "tamb": 40.0, "vin": 50.0, "d": 1.0}}
    out = {"lambda_sys_ref_h": lam_ref, "H_h": rdt.H_HOURS, "casos": {k: point(**v) for k, v in cases.items()}}
    base = {"vin": 48.0, "iout": 0.18, "tamb": 25.0, "d": 0.5}
    r0 = point(**base)["R_H"]; el = {}
    for q in base:
        b = dict(base); dq = 0.01 * (base[q] if base[q] != 0 else 1.0); b[q] = base[q] + dq
        el[q] = float(base[q] / r0 * (point(**b)["R_H"] - r0) / dq)
    out["elasticidades_R_H_no_ponto"] = {"ponto": base, "E_q": el}
    (LOGS / "E08_S5.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))


def cmd_s6():
    """Sem recalibrar: test (domínio) × external (fora do domínio) com a telemetria de referência,
    e ambos com ruído dobrado."""
    th, grid, cfg = ctx(); q = tuned_q(); out = {}
    for split in ("test", "external"):
        gt = gt_split(split)
        for nm, acq in (("ruído 0,5 %", {"noise": 0.005}), ("ruído 1 %", {"noise": 0.01})):
            res, m = run_config(gt, th, grid, q, {**acq, "seed": SEED + 6})
            res["HR_ic95_final"] = hr_interval_coverage(m)
            out[f"{split} | {nm}"] = summarize(res) | {"HR_ic95_final": res["HR_ic95_final"]}
            print(split, nm, {s: (round(res[s]["rmse"], 4), round(res[s]["coverage95"], 3), round(res[s]["ic95_width_mean"], 4)) for s in STATES})
    (LOGS / "E08_S6.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")


def _f(x, n=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "--"
    return f"{x:.{n}f}".replace(".", "{,}")


def _tab(cols, head, rows, label, caption, source, fit=False):
    L = [r"\begin{table}[H]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\small",
         r"\renewcommand{\arraystretch}{1.15}"] + ([r"\resizebox{\textwidth}{!}{%"] if fit else []) + [rf"\begin{{tabular}}{{{cols}}}", r"\hline",
         " & ".join(rf"\textbf{{{h}}}" for h in head) + r" \\ \hline"]
    L += [" & ".join(r) + r" \\ \hline" for r in rows]
    L += [r"\end{tabular}"] + (["}"] if fit else []) + [r"\vspace{0.3em}", rf"{{\footnotesize Fonte: {source}\par}}", r"\end{table}"]
    return "\n".join(L) + "\n"


def cmd_tables():
    """Tabelas LaTeX do Capítulo 5 a partir dos relatórios JSON (results/tables/E08_S*.tex)."""
    J = {k: json.loads((LOGS / f"E08_{k}.json").read_text(encoding="utf-8")) for k in ("S1", "S2", "S3", "S4", "S5", "S6")}
    lab = {"vout_v": ("$V_{out}$", "V", 1), "il_peak_a": ("$i_{L,pico}$", "mA", 1e3), "ripple_vpp_v": ("\\textit{ripple}", "mV", 1e3),
           "pq_w": ("$P_Q$", "mW", 1e3), "pl_w": ("$P_L$", "mW", 1e3), "pd_w": ("$P_D$", "mW", 1e3),
           "loss_dissipated_w": ("perda total", "mW", 1e3), "efficiency_corr_pct": ("$\\eta^*$", "p.p.", 1)}
    rows = []
    for v, (nm, u, k) in lab.items():
        a, b, c = J["S1"]["ancoras_test"][v], J["S1"]["auditoria_dominio"][v], J["S1"]["auditoria_external"][v]
        rows.append([f"{nm} [{u}]", _f(a["rmse"] * k, 2), _f(a["bias"] * k, 2), _f(b["rmse"] * k, 2), _f(b["bias"] * k, 2),
                     _f(b["nrmse"], 3), _f(c["rmse"] * k, 2), _f(c["bias"] * k, 2), _f(c["nrmse"], 2)])
    T = {"S1": _tab("|l|c|c|c|c|c|c|c|c|", ["Grandeza", "RMSE", "viés", "RMSE", "viés", "NRMSE", "RMSE", "viés", "NRMSE"], rows,
                    "tab:s1_fidelidade", "S1 --- fidelidade do modelo reduzido: pontos--âncora de teste (10), auditoria cruzada no domínio (38) e fora do domínio (10)",
                    "dados de simulação (DS); \\texttt{results/logs/E08\\_S1.json}. Colunas 2--3: âncoras de teste; 4--6: auditoria no domínio; 7--9: auditoria \\textit{external}.", fit=True)}
    st = {"tj_c": ("$T_J$", "°C", 1), "tcase_c": ("$T_{case}$", "°C", 1), "rds_on_ohm": ("$R_{DS(on)}$", "m$\\Omega$", 1e3),
          "dcr_ohm": ("DCR", "m$\\Omega$", 1e3), "esr_ohm": ("ESR", "m$\\Omega$", 1e3)}
    rows = []
    for v, (nm, u, k) in st.items():
        r = J["S2"]["test"][v]
        rows.append([f"{nm} [{u}]", _f(r["rmse"] * k, 2 if k == 1 else 1), _f(r["bias"] * k, 2 if k == 1 else 1),
                     _f(r["coverage95"], 3), _f(r["ic95_width_mean"] * k, 2 if k == 1 else 0), r["classe"]])
    h = J["S2"]["test"]
    rows.append(["HR", _f(h["HR"]["rmse"], 3), _f(h["HR"]["bias"], 3), _f(h["HR_ic95_final"]["coverage95_final"], 3),
                 _f(h["HR_ic95_final"]["ic95_width_mean"], 2), "saída de modelo"])
    T["S2"] = _tab("|l|c|c|c|c|l|", ["Estado", "RMSE", "viés", "cobertura IC95", "largura IC95", "classificação"], rows,
                   "tab:s2_estados", "S2 --- inferência dos estados com a telemetria de referência (48 cenários de teste)",
                   "dados sintéticos (DS, gerador E06); \\texttt{results/logs/E08\\_S2.json}. Cobertura de HR avaliada no instante final de cada cenário.")
    rows = []
    for nm, r in J["S3"].items():
        rows.append([nm.replace("ripple", "\\textit{ripple}").replace("⟨V_L⟩", "$\\langle V_L\\rangle$"), _f(r["C_tel_bit_s"], 0), _f(r["G_tel"], 2),
                     _f(r["tj_c"]["rmse"], 2), r["rds_on_ohm"]["classe"], r["dcr_ohm"]["classe"],
                     f'{r["esr_ohm"]["classe"]} ({_f(r["esr_ohm"]["rmse"] * 1e3, 1)})', _f(r["HR"]["mae_rel"], 3)])
    T["S3"] = _tab("|p{3.2cm}|c|c|c|p{1.9cm}|p{1.9cm}|p{2.4cm}|c|", ["Configuração", "$C_{tel}$ [bit/s]", "$G_{tel}$",
                   "RMSE $T_J$ [°C]", "$R_{DS(on)}$", "DCR", "ESR (RMSE m$\\Omega$)", "erro rel. HR"], rows,
                   "tab:s3_telemetria", "S3 --- telemetria de referência, reduzida e ampliada (mesmos 48 cenários de teste)",
                   "dados sintéticos (DS); \\texttt{results/logs/E08\\_S3.json}. $C_{tel}=\\sum b_i f_i$ com 12 bits e 1 Hz por canal.", fit=True)
    rows = []
    for nm, r in J["S4"].items():
        f_, v = nm.split("=")
        f_ = {"bits": "resolução [bits]", "dropout": "ausência de amostras", "noise": "ruído (fração da faixa)",
              "bias_sd": "viés [desvios-padrão]", "rate": "taxa"}[f_]
        rows.append([f_, v.replace(".", "{,}"), _f(r["tj_c"]["rmse"], 3), _f(r["tj_c"]["coverage95"], 3),
                     _f(r["rds_on_ohm"]["rmse"] * 1e3, 1), _f(r["dcr_ohm"]["rmse"] * 1e3, 1), _f(r["dcr_ohm"]["coverage95"], 3),
                     _f(r["HR"]["mae_rel"], 3)])
    T["S4"] = _tab("|l|c|c|c|c|c|c|c|", ["Fator", "nível", "RMSE $T_J$", "cob. $T_J$", "RMSE $R_{DS}$ [m$\\Omega$]",
                   "RMSE DCR [m$\\Omega$]", "cob. DCR", "erro rel. HR"], rows,
                   "tab:s4_aquisicao", "S4 --- qualidade da aquisição, um fator por vez a partir da referência (48 cenários de teste)",
                   "dados sintéticos (DS); \\texttt{results/logs/E08\\_S4.json}.", fit=True)
    rows = []
    for nm, r in J["S5"]["casos"].items():
        rows.append([nm, _f(r["tj_c"], 1), _f(r["HR"], 2), _f(r["risco_H"] * 100, 2), _f(r["R_H"], 4),
                     _f(r["contrib"]["mosfet"] * 100, 0)])
    T["S5"] = _tab("|l|c|c|c|c|c|", ["Caso", "$T_J$ [°C]", "HR", "risco em $H$ [\\%]", "$R_H$", "MOSFET em $\\lambda_{sys}$ [\\%]"], rows,
                   "tab:s5_sensibilidade", "S5 --- sensibilidade de $T_J$, HR e $R_H$ aos estressores ($H$ = 8760~h; $\\lambda_{sys,ref}$ normalizado)",
                   "modelo reduzido com auto--aquecimento e modelo de hazard da Seção~3 (saídas de modelo); \\texttt{results/logs/E08\\_S5.json}.")
    rows = []
    for nm, r in J["S6"].items():
        sp, nz = [x.strip() for x in nm.split("|")]
        rows.append([{"test": "teste (domínio)", "external": "\\textit{external}"}[sp], nz.replace("ruído ", ""),
                     _f(r["tj_c"]["rmse"], 3), _f(r["tj_c"]["coverage95"], 3), _f(r["tj_c"]["ic95_width_mean"], 2),
                     _f(r["rds_on_ohm"]["coverage95"], 3), _f(r["dcr_ohm"]["coverage95"], 3),
                     _f(r["HR"]["mae_rel"], 3), _f(r["HR_ic95_final"]["coverage95_final"], 3)])
    T["S6"] = _tab("|l|c|c|c|c|c|c|c|c|", ["Conjunto", "ruído", "RMSE $T_J$", "cob. $T_J$", "largura IC $T_J$",
                   "cob. $R_{DS}$", "cob. DCR", "erro rel. HR", "cob. HR"], rows,
                   "tab:s6_robustez", "S6 --- robustez sem recalibração: teste no domínio e cenários \\textit{external}",
                   "dados sintéticos (DS); \\texttt{results/logs/E08\\_S6.json}.", fit=True)
    for k, t in T.items():
        (TABLES / f"E08_{k}.tex").write_text(t, encoding="utf-8")
    fig_s4(J["S4"])
    print("tabelas:", list(T))


def fig_s4(d):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    facs = [("rate", "taxa [Hz]"), ("bits", "resolução [bits]"), ("dropout", "ausência"), ("noise", "ruído"), ("bias_sd", "viés [σ]")]
    fig, ax = plt.subplots(1, 5, figsize=(13, 2.9))
    for a, (f_, xl) in zip(ax, facs):
        ks = [k for k in d if k.startswith(f_ + "=")]
        xs = [k.split("=")[1].replace("Hz", "") for k in ks]
        a.plot(xs, [d[k]["tj_c"]["rmse"] for k in ks], "o-", label="RMSE T$_J$ [°C]")
        a.plot(xs, [d[k]["dcr_ohm"]["rmse"] * 10 for k in ks], "s-", label="RMSE DCR [×0,1 Ω]")
        a.plot(xs, [d[k]["HR"]["mae_rel"] for k in ks], "^-", label="erro rel. HR")
        a.set_xlabel(xl, fontsize=8); a.grid(alpha=0.3); a.tick_params(labelsize=7)
    ax[0].legend(fontsize=7)
    fig.suptitle("S4 — efeito da qualidade da aquisição (um fator por vez; 48 cenários de teste)", fontsize=10)
    fig.tight_layout(); fig.savefig(FIGS / "E08_S4_acquisition.png", dpi=170)


# ---------------------------------------------------------------- figuras da dissertação (E12)
PAL = {"truth": "#0b0b0b", "blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a", "violet": "#4a3aa7",
       "yellow": "#eda100", "grid": "#e6e6e3", "muted": "#52514e"}


def _comma(fig):
    """Separador decimal em vírgula nos eixos (padrão do texto da dissertação)."""
    from matplotlib.ticker import FuncFormatter
    def f(v, _):
        t = f"{v:.6g}"
        return t.replace(".", ",")
    for a in fig.axes:
        for ax_ in (a.xaxis, a.yaxis):
            if ax_.get_scale() == "linear" and ax_.get_major_formatter().__class__.__name__ == "ScalarFormatter":
                ax_.set_major_formatter(FuncFormatter(f))


def _style():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5,
                         "axes.labelsize": 8, "legend.fontsize": 7.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                         "axes.edgecolor": "#8a8984", "axes.linewidth": 0.6, "axes.grid": True,
                         "grid.color": PAL["grid"], "grid.linewidth": 0.6, "axes.axisbelow": True,
                         "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.4,
                         "savefig.dpi": 220, "savefig.bbox": "tight", "figure.facecolor": "white"})
    return plt


def fig_e06_profiles(plt):
    """Um cenário de teste de cada perfil de missão: carga, temperaturas e degradação imposta (DS)."""
    gt = gt_split("test")
    ids = gt.groupby("profile_type").scenario_id.first()
    nomes = {"steps": "degraus P0–P4", "cycles": "ciclos de carga", "combined": "combinado (rampa de $T_{amb}$)"}
    fig, ax = plt.subplots(3, 3, figsize=(7.2, 6.0), sharex=True)
    for i, (prof, sid) in enumerate(ids.items()):
        g = gt[gt.scenario_id == sid]; t = g.timestamp_s / 60
        a = ax[i][0]; a.plot(t, g.iout_a * 1e3, color=PAL["blue"]); a.set_ylabel("$I_{out}$ [mA]")
        a.set_title(f"{sid} — {nomes.get(prof, prof)}", loc="left")
        a = ax[i][1]
        a.plot(t, g.tamb_c, color=PAL["muted"], ls="--", label="$T_{amb}$")
        a.plot(t, g.tcase_c, color=PAL["orange"], label="$T_{case}$")
        a.plot(t, g.tj_c, color=PAL["violet"], label="$T_J$")
        a.set_ylabel("[°C]")
        a = ax[i][2]
        a.plot(t, g.rds_on_ohm / g.rds_on_ohm.iloc[0], color=PAL["blue"], label="$R_{DS(on)}$")
        a.plot(t, g.esr_ohm / g.esr_ohm.iloc[0], color=PAL["orange"], ls="-.", label="ESR")
        a.plot(t, g.dcr_ohm / g.dcr_ohm.iloc[0], color=PAL["aqua"], ls="--", label="DCR")
        a.set_ylabel("valor / valor inicial")
    ax[0][1].legend(loc="upper left", ncol=1, frameon=False); ax[0][2].legend(loc="upper left", frameon=False)
    for a in ax[-1]:
        a.set_xlabel("tempo de sessão [min]")
    _comma(fig); fig.tight_layout(); fig.savefig(FIGS / "E06_mission_profiles.png"); plt.close(fig)


def fig_e06_coverage(plt):
    """Cobertura do hipercubo latino e divisão por cenário (desenvolvimento/validação/teste/externos)."""
    sc = pd.read_csv("metadata/generated_scenarios.csv")
    try:
        eff = pd.read_csv("metadata/E06_scenarios_effective.csv")
        if "iout_max_a_effective" in eff:
            sc = sc.drop(columns=["iout_max_a"]).merge(
                eff[["scenario_id", "iout_max_a_effective"]].rename(columns={"iout_max_a_effective": "iout_max_a"}),
                on="scenario_id", how="left")
    except FileNotFoundError:
        pass
    cores = {"development": PAL["blue"], "validation": PAL["orange"], "test": PAL["aqua"], "external": PAL["muted"]}
    rot = {"development": "desenvolvimento", "validation": "validação", "test": "teste", "external": "externos"}
    mk = {"development": "o", "validation": "s", "test": "^", "external": "x"}
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.2))
    for sp in ("development", "validation", "test", "external"):
        g = sc[sc.split == sp]
        kw = dict(color=cores.get(sp, "k"), marker=mk.get(sp, "o"), s=16, linewidths=0.8,
                  label=f"{rot.get(sp, sp)} ({len(g)})")
        if mk.get(sp) != "x":
            kw["edgecolors"] = "white"
        ax[0].scatter(g.vin_v, g.iout_max_a * 1e3, **kw)
        ax[1].scatter(g.tamb_c, g[["d_mosfet", "d_capacitor", "d_inductor"]].max(axis=1), **kw)
    ax[0].set_xlabel("$V_{in}$ [V]"); ax[0].set_ylabel("nível alto de $I_{out}$ [mA]")
    ax[1].set_xlabel("$T_{amb}$ inicial [°C]"); ax[1].set_ylabel("degradação final $d$ (máx. entre mecanismos)")
    h, l = ax[0].get_legend_handles_labels()
    _comma(fig); fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(h, l, frameon=False, ncol=4, loc="lower center"); fig.savefig(FIGS / "E06_scenario_coverage.png"); plt.close(fig)


def _hr_band(m, n=200, every=10, seed=SEED):
    """IC95 de HR ao longo do tempo por amostragem dos estados gaussianos do EKF."""
    rng = np.random.default_rng(seed); lam_ref = rdt.lam_ref(); rows = []
    for r in m[m.timestamp_s % every == 0].itertuples():
        tj = r.tj_est_c + rng.normal(0, r.tj_sd, n)
        rds = np.maximum(r.rds_on_est_ohm + rng.normal(0, r.rds_sd, n), 1e-3)
        dcr = np.maximum(r.dcr_est_ohm + rng.normal(0, r.dcr_sd, n), 1e-3)
        esr = np.maximum(r.esr_est_ohm + rng.normal(0, r.esr_sd, n), 1e-3)
        tjd = r.tamb_c + r.pd_est_w * rm.THERMAL["diode"]["rth_ja"]
        lam, _ = rdt.hazard(tj, tjd, r.tamb_c, r.vin_v, r.vout_v, r.iout_a, rds, dcr, esr)
        lo, hi = np.percentile(lam / lam_ref, [2.5, 97.5]); rows.append((r.timestamp_s, lo, hi))
    return pd.DataFrame(rows, columns=["t", "lo", "hi"])


def fig_causal(plt, sid="SYN_0116"):
    """Cadeia causal num cenário de teste: degradação imposta → estado inferido → HR → R_H, verdade × EKF
    com a telemetria de referência e com o canal ampliado de ripple (mesma aquisição do S3, semente SEED+3)."""
    th, grid, cfg = ctx(); q = tuned_q(); gt = gt_split("test")
    res = {}
    for nome, ch in (("ref", CHANNELS), ("rip", CHANNELS + ["ripple_vpp_v"])):
        tel = acquire(gt, channels=ch, seed=SEED + 3)
        sig = rdt.sensor_sigma(tel, 0.005, 12)
        est = run_estimator(tel[tel.scenario_id == sid], sig, th, grid, q, 1.0)
        _, m = evaluate(est, gt[gt.scenario_id == sid]); res[nome] = m
    g = gt[gt.scenario_id == sid]; t = g.timestamp_s / 60
    fig, ax = plt.subplots(4, 1, figsize=(6.6, 7.6), sharex=True)
    a = ax[0]
    a.plot(t, g.esr_ohm / g.esr_ohm.iloc[0], color=PAL["orange"], ls="-.", label="ESR")
    a.plot(t, g.dcr_ohm / g.dcr_ohm.iloc[0], color=PAL["aqua"], ls="--", label="DCR")
    a.plot(t, g.rds_on_ohm / g.rds_on_ohm.iloc[0], color=PAL["blue"], label="$R_{DS(on)}$")
    a.set_ylabel("valor / inicial"); a.set_title("(a) degradação imposta pelo gerador (ground truth)", loc="left")
    a.legend(frameon=False, ncol=3, loc="upper left")
    a = ax[1]
    a.plot(t, g.esr_ohm * 1e3, color=PAL["truth"], label="ESR verdadeira")
    for nome, cor, ls, lab in (("ref", PAL["blue"], "-", "EKF, telemetria de referência"),
                               ("rip", PAL["orange"], "--", "EKF, referência + ripple de $V_{out}$")):
        m = res[nome]; tt = m.timestamp_s / 60
        a.plot(tt, m.esr_est_ohm * 1e3, color=cor, ls=ls, label=lab)
        a.fill_between(tt, (m.esr_est_ohm - 1.96 * m.esr_sd) * 1e3, (m.esr_est_ohm + 1.96 * m.esr_sd) * 1e3,
                       color=cor, alpha=0.13, lw=0)
    a.set_ylabel("ESR [mΩ]"); a.set_title("(b) estado inferido (faixa: IC95)", loc="left")
    a.legend(frameon=False, loc="upper left")
    a = ax[2]
    m = res["ref"]; a.plot(m.timestamp_s / 60, m.hr_true, color=PAL["truth"], label="HR verdadeiro")
    for nome, cor, ls, lab in (("ref", PAL["blue"], "-", "EKF, referência"), ("rip", PAL["orange"], "--", "EKF, + ripple (faixa: IC95)")):
        m = res[nome]; a.plot(m.timestamp_s / 60, m.hr_est, color=cor, ls=ls, label=lab)
    b = _hr_band(res["rip"]); a.fill_between(b.t / 60, b.lo, b.hi, color=PAL["orange"], alpha=0.13, lw=0)
    a.set_ylabel("HR = $\\lambda_{sys}/\\lambda_{sys,ref}$"); a.set_title("(c) razão de hazard", loc="left")
    a.legend(frameon=False, loc="upper left")
    a = ax[3]
    m = res["ref"]; a.plot(m.timestamp_s / 60, m.rh_true, color=PAL["truth"], label="$R_H$ verdadeira")
    for nome, cor, ls, lab in (("ref", PAL["blue"], "-", "EKF, referência"), ("rip", PAL["orange"], "--", "EKF, + ripple")):
        m = res[nome]; a.plot(m.timestamp_s / 60, m.rh_est, color=cor, ls=ls, label=lab)
    a.set_ylabel("$R_H = R(t+H\\,|\\,t)$"); a.set_xlabel("tempo de sessão [min] (envelhecimento comprimido)")
    a.set_title("(d) confiabilidade condicional, $H$ = 8760 h, $\\lambda_0$ normalizado", loc="left")
    a.legend(frameon=False, loc="lower left")
    _comma(fig); fig.tight_layout(); fig.savefig(FIGS / "E08_causal_chain.png"); plt.close(fig)
    resumo = {nome: {"esr_rmse_mohm": float(np.sqrt(((m.esr_est_ohm - m.esr_ohm) ** 2).mean()) * 1e3),
                     "hr_mae_rel": float((np.abs(m.hr_est - m.hr_true) / m.hr_true).mean()),
                     "hr_final_true": float(m.hr_true.iloc[-1]), "hr_final_est": float(m.hr_est.iloc[-1]),
                     "rh_final_true": float(m.rh_true.iloc[-1]), "rh_final_est": float(m.rh_est.iloc[-1])}
              for nome, m in res.items()}
    resumo["cenario"] = {"scenario_id": sid, "profile": g.profile_type.iloc[0],
                         "esr_ini_mohm": float(g.esr_ohm.iloc[0] * 1e3), "esr_fim_mohm": float(g.esr_ohm.iloc[-1] * 1e3),
                         "d_capacitor": float(g.d_capacitor.max()), "d_mosfet": float(g.d_mosfet.max()),
                         "d_inductor": float(g.d_inductor.max())}
    (LOGS / "E08_causal_chain.json").write_text(json.dumps(resumo, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(resumo, indent=1, ensure_ascii=False))


def fig_s3(plt):
    d = json.loads((LOGS / "E08_S3.json").read_text(encoding="utf-8"))
    ordem = ["estimável", "condicionado à excitação", "mal condicionado", "não identificável"]
    tons = ["#2a78d6", "#7fb0ea", "#c7dcf5", "#f0efec"]
    est = [("tj_c", "$T_J$"), ("dcr_ohm", "DCR"), ("rds_on_ohm", "$R_{DS(on)}$"), ("esr_ohm", "ESR")]
    curto = {"referência (6 canais)": "referência (6 canais)", "reduzida: sem Iin": "sem $I_{in}$",
             "reduzida: sem Tcase": "sem $T_{case}$", "reduzida: sem Iin e sem Tcase": "sem $I_{in}$ e $T_{case}$",
             "ampliada: + ripple de Vout": "+ ripple de $V_{out}$",
             "ampliada: + ⟨V_L⟩ (INA228 nº3)": r"+ $\langle V_L\rangle$ (INA228 nº3)",
             "ampliada: + ripple e ⟨V_L⟩": r"+ ripple e $\langle V_L\rangle$"}
    cfgs = list(d)
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.9 + 0.3 * max(len(cfgs) - 5, 0)), gridspec_kw={"width_ratios": [1.6, 1]})
    a = ax[0]
    for i, c in enumerate(cfgs):
        for j, (s, _) in enumerate(est):
            cl = d[c][s]["classe"]; k = ordem.index(cl)
            a.add_patch(plt.Rectangle((j + 0.03, i + 0.05), 0.94, 0.9, color=tons[k], lw=0))
            a.text(j + 0.5, i + 0.5, cl.replace("condicionado à excitação", "cond. à excitação"),
                   ha="center", va="center", fontsize=6.3, color="white" if k == 0 else "#0b0b0b")
    a.set_xlim(0, len(est)); a.set_ylim(len(cfgs), 0); a.grid(False)
    a.set_xticks([j + 0.5 for j in range(len(est))], [l for _, l in est])
    a.set_yticks([i + 0.5 for i in range(len(cfgs))], [curto.get(c, c) for c in cfgs])
    a.tick_params(length=0); [sp.set_visible(False) for sp in a.spines.values()]
    a.set_title("(a) classificação dos estados (regra fixada antes da execução)", loc="left")
    a = ax[1]
    y = np.arange(len(cfgs)); v = [d[c]["HR"]["mae_rel"] for c in cfgs]
    a.barh(y, v, color=PAL["blue"], height=0.6)
    for yi, vi, c in zip(y, v, cfgs):
        a.text(vi + 0.005, yi, f"{vi:.2f}  ({d[c]['C_tel_bit_s']:.0f} bit/s)".replace(".", ","), va="center", fontsize=6.8)
    a.set_yticks(y, [""] * len(cfgs)); a.set_ylim(len(cfgs) - 0.5, -0.5)
    a.set_xlim(0, max(v) * 1.75); a.set_xlabel("erro relativo médio de HR")
    a.set_title("(b) erro de HR e custo de telemetria", loc="left")
    _comma(fig); fig.tight_layout(); fig.savefig(FIGS / "E08_S3_telemetry.png"); plt.close(fig)


def fig_s5(plt):
    d = json.loads((LOGS / "E08_S5.json").read_text(encoding="utf-8"))["casos"]
    casos = list(d); y = np.arange(len(casos))
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.8), gridspec_kw={"width_ratios": [1.2, 1]})
    a = ax[0]; hr = [d[c]["HR"] for c in casos]
    a.barh(y, hr, color=PAL["blue"], height=0.6); a.set_xscale("log")
    for yi, c in zip(y, casos):
        a.text(d[c]["HR"] * 1.08, yi, f"HR {d[c]['HR']:.2f} · $R_H$ {d[c]['R_H']:.3f}".replace(".", ","), va="center", fontsize=6.6)
    a.set_yticks(y, casos); a.set_ylim(len(casos) - 0.5, -0.5); a.set_xlim(0.8, 80)
    a.set_xlabel("HR (escala log)"); a.set_title("(a) razão de hazard por caso", loc="left")
    a = ax[1]; comps = [("mosfet", "MOSFET", PAL["blue"]), ("diode", "diodo", PAL["orange"]),
                        ("inductor", "indutor", PAL["aqua"]), ("capacitor", "capacitor", PAL["violet"])]
    left = np.zeros(len(casos))
    for k, lab, cor in comps:
        v = np.array([d[c]["contrib"][k] for c in casos])
        a.barh(y, v, left=left, color=cor, height=0.6, label=lab, edgecolor="white", linewidth=1.0)
        left += v
    a.set_yticks(y, [""] * len(casos)); a.set_ylim(len(casos) - 0.5, -0.5); a.set_xlim(0, 1)
    a.set_xlabel("participação em $\\lambda_{sys}$"); a.grid(axis="y", visible=False)
    a.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    a.set_title("(b) composição de $\\lambda_{sys}$", loc="left")
    _comma(fig); fig.tight_layout(); fig.savefig(FIGS / "E08_S5_sensitivity.png"); plt.close(fig)


def fig_s6(plt):
    d = json.loads((LOGS / "E08_S6.json").read_text(encoding="utf-8"))
    grupos = [("tj_c", "$T_J$"), ("rds_on_ohm", "$R_{DS(on)}$"), ("dcr_ohm", "DCR")]
    series = [("test | ruído 0,5 %", "teste, ruído 0,5 %", PAL["blue"]), ("test | ruído 1 %", "teste, ruído 1 %", "#7fb0ea"),
              ("external | ruído 0,5 %", "externos, ruído 0,5 %", PAL["orange"]), ("external | ruído 1 %", "externos, ruído 1 %", "#f4a27f")]
    x = np.arange(len(grupos) + 1); w = 0.2
    fig, a = plt.subplots(figsize=(6.4, 2.7))
    for i, (k, lab, cor) in enumerate(series):
        v = [d[k][s]["coverage95"] for s, _ in grupos] + [d[k]["HR_ic95_final"]["coverage95_final"]]
        a.bar(x + (i - 1.5) * w, v, w * 0.92, color=cor, label=lab)
    a.axhline(0.95, color=PAL["muted"], ls=":", lw=1, label="cobertura nominal 0,95")
    a.set_xticks(x, [l for _, l in grupos] + ["HR (instante final)"]); a.set_ylim(0.7, 1.02)
    a.set_ylabel("cobertura do IC95"); a.legend(frameon=False, ncol=3, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    _comma(fig); fig.tight_layout(); fig.savefig(FIGS / "E08_S6_robustness.png"); plt.close(fig)


def cmd_s5aud():
    """Auditoria do S5 (v8, 20/11/2026), sem alterar o S5 publicado (E08_S5.json).
    (1) Reproduz os seis casos e decompõe o HR do caso 'referência': λ_sys,ref (rdt.lam_ref) usa o ponto nominal do
        SPICE (T_J,MOS = 33,1 °C, T_J,D = 25,8 °C, V_out = 40,68 V), e o caso 'referência' do S5 usa o modelo reduzido
        com auto-aquecimento no mesmo ponto nominal.
    (2) Sensibilidade aos pesos relativos das taxas de base, w_i = λ0,i / Σλ0,i, com Σλ0,i fixo: pesos iguais (publicado),
        pontos médio, inferior e superior dos intervalos de FIT da Tabela de FIT da dissertação e 2000 sorteios de
        Dirichlet(1,1,1,1) (semente 20261120). O HR é recalculado com o mesmo vetor de pesos no numerador e no denominador."""
    th, grid, cfg = ctx()
    K = ("mosfet", "diode", "inductor", "capacitor")
    def comp_at(vin=48.0, iout=0.18, tamb=25.0, d=0.0):
        x = {"vin_v": vin, "tamb_c": tamb, "rds_on_mult": 1 + 0.30 * d, "esr_ohm": rdt.ESR0 * (1 + d ** 1.3),
             "dcr_ohm": rdt.DCR0 * (1 + 0.40 * d ** 1.1), "l_h": rdt.L0, "c_f": 180e-6 * (1 - 0.10 * d)}
        r = 40.0 / iout
        for _ in range(6):
            o = rm.electrothermal({**x, "rload_ohm": r}, th); r = o["vout_v"] / iout - rm.R1
        o = rm.electrothermal({**x, "rload_ohm": r}, th)
        lam, comp = rdt.hazard(o["tj_c"], o["tj_diode_c"], tamb, vin, o["vout_v"], o["iout_a"],
                               rm.RDS_CARD + 0.30 * d * rm.RDS_DATASHEET, x["dcr_ohm"], x["esr_ohm"])
        return o, np.array([float(comp[k]) for k in K])
    cases = {"referência": {}, "corrente elevada (0,25 A)": {"iout": 0.25}, "Tamb elevada (40 °C)": {"tamb": 40.0},
             "Vin elevada (50 V)": {"vin": 50.0}, "degradação paramétrica (d = 1)": {"d": 1.0},
             "estresse combinado": {"iout": 0.25, "tamb": 40.0, "vin": 50.0, "d": 1.0}}
    # (1) referência
    _, cref_spice = rdt.hazard(33.1, 25.8, rdt.REF["t_ref_c"], rdt.REF["vin_v"], rdt.REF["vout_v"], rdt.REF["iout_a"],
                               rm.RDS_CARD, rdt.DCR0, rdt.ESR0)
    cref = np.array([float(cref_spice[k]) for k in K]); lam_ref = float(cref.sum())
    o0, c0 = comp_at()
    _, c_tj = rdt.hazard(o0["tj_c"], o0["tj_diode_c"], 25.0, 48.0, rdt.REF["vout_v"], rdt.REF["iout_a"], rm.RDS_CARD, rdt.DCR0, rdt.ESR0)
    decomp = {"lambda_sys_ref_h": lam_ref, "soma_lambda0_h": rdt.LAMBDA_SYS_REF,
              "ponto_lam_ref": {"tj_mos_c": 33.1, "tj_diode_c": 25.8, "vout_v": rdt.REF["vout_v"], "iout_a": rdt.REF["iout_a"]},
              "ponto_caso_referencia_S5": {"tj_mos_c": o0["tj_c"], "tj_diode_c": o0["tj_diode_c"], "vout_v": o0["vout_v"], "iout_a": o0["iout_a"]},
              "HR_caso_referencia": float(c0.sum() / lam_ref),
              "HR_so_temperaturas_do_modelo_reduzido": float(sum(c_tj.values()) / lam_ref),
              "razao_por_componente": {k: float(c0[i] / cref[i]) for i, k in enumerate(K)},
              "fracao_por_componente_em_lam_ref": {k: float(cref[i] / lam_ref) for i, k in enumerate(K)}}
    C = {nm: comp_at(**kw)[1] for nm, kw in cases.items()}
    def hr_set(w):
        w = np.asarray(w, float) / np.sum(w)
        den = float(np.dot(4 * w, cref)); out = {}
        for nm, c in C.items():
            lam = float(np.dot(4 * w, c))
            out[nm] = {"HR": lam / den, "HR_rel_caso_ref": lam / float(np.dot(4 * w, C["referência"])),
                       "fracao_mosfet": float(4 * w[0] * c[0] / lam)}
        return out
    fit = {"iguais (publicado)": [1, 1, 1, 1], "FIT ponto médio": [100, 200, 60, 1750],
           "FIT limite inferior": [50, 100, 20, 500], "FIT limite superior": [150, 300, 100, 3000]}
    vetores = {nm: {"pesos": (np.asarray(w, float) / np.sum(w)).tolist(), "casos": hr_set(w)} for nm, w in fit.items()}
    rng = np.random.default_rng(20261120); W = rng.dirichlet(np.ones(4), 2000)
    res = {nm: np.array([[hr_set(w)[nm]["HR"], hr_set(w)[nm]["HR_rel_caso_ref"]] for w in W]) for nm in C}
    ordem_iguais = sorted((nm for nm in C if nm not in ("referência", "estresse combinado")),
                          key=lambda n: -vetores["iguais (publicado)"]["casos"][n]["HR"])
    mantem = []
    for w in W:
        h = hr_set(w); mantem.append(sorted(ordem_iguais, key=lambda n: -h[n]["HR"]) == ordem_iguais)
    dirichlet = {nm: {"HR_p05": float(np.percentile(v[:, 0], 5)), "HR_p50": float(np.median(v[:, 0])), "HR_p95": float(np.percentile(v[:, 0], 95)),
                      "HR_min": float(v[:, 0].min()), "HR_max": float(v[:, 0].max()),
                      "HRrel_p05": float(np.percentile(v[:, 1], 5)), "HRrel_p95": float(np.percentile(v[:, 1], 95))} for nm, v in res.items()}
    out = {"gerado_em": datetime.now(timezone.utc).isoformat(), "decomposicao_referencia": decomp,
           "reproducao_S5_publicado": {nm: float(C[nm].sum() / lam_ref) for nm in C},
           "pesos": vetores, "dirichlet_2000": {"semente": 20261120, "por_caso": dirichlet,
           "ordem_dos_estressores_isolados_com_pesos_iguais": ordem_iguais,
           "fracao_de_sorteios_que_mantem_a_ordem": float(np.mean(mantem))}}
    (LOGS / "E08_S5_auditoria.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False)[:6000])


def cmd_obs():
    """Observabilidade local do modelo linearizado do EKF (v8, 20/11/2026), sem alterar resultados publicados.
    Estado z = [T_case, ΔR_DS(on), ΔDCR, ΔESR, k_θ]; parâmetros em passeio aleatório. Para cada ponto de operação,
    O = [H; H F; ...; H F^4] com as matrizes do próprio Estimator (dt = 1 s), colunas escaladas pelo desvio-padrão a
    priori de cada estado (P0 do filtro). Posto numérico: valores singulares > 1e-9·σ_max.
    (a) ponto nominal com telemetria de referência; (b) idem + ripple; (c) idem + ⟨V_L⟩; (d) pontos de operação
    empilhados no domínio (V_in 44–50 V, I_out 0,09–0,25 A, T_amb 25 °C): condicionamento do bloco de parâmetros."""
    th, grid, cfg = ctx(); est = rdt.Estimator(th, grid); est.reset(1.0)
    sd = np.sqrt(np.diag(est.P)); sd[0] = 1.0
    def mats(vin, iout, tamb=25.0, canais=("tcase", "perda")):
        r = 40.0 / iout; x = {"vin_v": vin, "tamb_c": tamb, "rds_on_mult": 1.0, "esr_ohm": rdt.ESR0, "dcr_ohm": rdt.DCR0,
                               "l_h": rdt.L0, "c_f": 180e-6}
        for _ in range(6):
            o = rm.electrothermal({**x, "rload_ohm": r}, th); r = o["vout_v"] / iout - rm.R1
        o = rm.electrothermal({**x, "rload_ohm": r}, th)
        ipk, isw2, il2, ic2 = est.currents(vin, o["vout_v"], iout)
        pq = float(est.PQ0(np.array([[vin, iout, o["tj_c"]]]))[0]); a = est.a
        F = np.eye(5); F[0, 0] = a; F[0, 1] = (1 - a) * est.rca * isw2; F[0, 4] = (1 - a) * est.rca * pq
        H = []
        if "tcase" in canais: H.append([1, 0, 0, 0, 0])
        if "perda" in canais: H.append([0, isw2, il2, ic2, 0])
        if "ripple" in canais: H.append([0, 0, 0, ipk, 0])
        if "vl" in canais: H.append([0, 0, iout, 0, 0])
        return F, np.array(H, float)
    def obs(F, H):
        O = np.vstack([H @ np.linalg.matrix_power(F, k) for k in range(5)]) * sd
        sv = np.linalg.svd(O, compute_uv=False); return O, sv
    out = {"gerado_em": datetime.now(timezone.utc).isoformat(), "escala_colunas_sd_prior": sd.tolist(), "pontos": {}}
    for nome, can in (("referência (T_case + perda)", ("tcase", "perda")), ("+ ripple", ("tcase", "perda", "ripple")),
                      ("+ <V_L>", ("tcase", "perda", "vl")), ("+ ripple + <V_L>", ("tcase", "perda", "ripple", "vl"))):
        F, H = mats(48.0, 0.18, canais=can); O, sv = obs(F, H)
        out["pontos"][nome] = {"valores_singulares": sv.tolist(), "posto_numerico": int(np.sum(sv > 1e-9 * sv[0])),
                               "condicionamento": float(sv[0] / sv[-1]) if sv[-1] > 0 else None}
    # (d) bloco dos parâmetros no canal de perda, empilhando pontos de operação
    rows = []
    for vin in np.linspace(44, 50, 7):
        for iout in np.linspace(0.09, 0.25, 9):
            F, H = mats(vin, iout); rows.append(H[1, 1:4] * sd[1:4])
    B = np.array(rows); sv = np.linalg.svd(B, compute_uv=False)
    out["perda_pontos_empilhados"] = {"n_pontos": len(rows), "valores_singulares": sv.tolist(),
                                      "condicionamento": float(sv[0] / sv[-1]),
                                      "isw2_il2_ic2_nominal_A2": mats(48.0, 0.18)[1][1, 1:4].tolist()}
    (LOGS / "E08_observabilidade.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))


def cmd_figs():
    plt = _style()
    for f in (fig_e06_profiles, fig_e06_coverage, fig_s3, fig_s5, fig_s6):
        f(plt); print("ok", f.__name__)
    fig_causal(plt); print("ok fig_causal")


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    for d in (LOGS, TABLES, FIGS):
        d.mkdir(parents=True, exist_ok=True)
    cmds = {"tables": cmd_tables, "tune": cmd_tune, "s1": cmd_s1, "s2": cmd_s2, "s3": cmd_s3, "s4": cmd_s4, "s5": cmd_s5, "s5aud": cmd_s5aud, "obs": cmd_obs, "s6": cmd_s6, "figs": cmd_figs}
    for c in (["s2", "s3", "s4", "s5", "s6"] if cmd == "all" else [cmd]):
        cmds[c]()


if __name__ == "__main__":
    main()
