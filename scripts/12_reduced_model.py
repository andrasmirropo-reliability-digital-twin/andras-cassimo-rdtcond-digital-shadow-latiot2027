#!/usr/bin/env python3
"""E05 — Modelo eletrotérmico reduzido calibrado nos pontos-âncora (Roteiro, Seção 7.6).

Estrutura (física, poucos coeficientes):
  elétrico  : ciclo de chaveamento em DCM em forma fechada — subida exponencial com a resistência
              do caminho de condução (R4 + RDS(on) do cartão VDMOS + R6 + DCR), desmagnetização com a
              queda do diodo (equação do cartão MBR20100CT) e a DCR; Vout por balanço de carga
              (média de iL = Vout/(RLOAD + R1)).  Coeficiente ajustado: razão cíclica efetiva D_eff.
  perdas    : PL = DCR·IL,rms² ; PC = ESR·IC,rms² ; PD = <vD(i)·i> ; PQ = RDS·Isw,rms² + Psw ;
              Psw = fsw·(forma escolhida em validation entre 4 candidatas)·(1 + g·(T − 25)); forma adotada
              k + a·Vin·Ipk + b·Ipk² (coeficientes empíricos, válidos só no domínio dos pontos-âncora).
              Pext = R4·Isw,rms² + R1·Iout² + c0 + c1·Vin (potência do estágio para o acionamento/bootstrap).
              a, b, g ajustados à PQ; c0, c1 à parcela não atribuída da perda dissipada robusta.
  ripple    : integração numérica de iC = iL − Iout num período (C e ESR).
  térmico   : Eq. (4) do roteiro, um nó por dispositivo:  Cθ dTcase/dt = P − (Tcase − Tamb)/RθCA ;
              Tj = Tcase + P·RθJC.  RθJA e RθJC das folhas de dados; Cθ = prior físico
              (massa do encapsulamento TO-220 × calor específico do cobre), NÃO calibrado: o SPICE
              não tem dinâmica térmica.  Identificação de Cθ e RθCA fica para o E09 (bancada).

Calibração: somente split = development (roteiro 7.6); avaliação em validation e test.
Comparação com o SPICE com temperatura dos dispositivos = Tamb (o SPICE não tem auto-aquecimento);
o acoplamento eletrotérmico (T = Tj) é usado apenas na geração de cenários (E06).

Saídas: config/reduced_model.yaml (parâmetros), results/logs/E05_fidelity.json,
        data/simulated/processed/E05_reduced_vs_spice.csv, results/figures/E05_parity.png
Uso: python scripts/12_reduced_model.py
"""
from __future__ import annotations
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from scipy.optimize import brentq, least_squares

TS = 1e-5
R4, R1, R6_BASE, RDS_DATASHEET = 0.05, 0.05, 0.01, 0.16
RDS_CARD = 0.05 + 0.012 + 1 / (5 * (12 - 4))     # VDMOS IRF530: Rd + Rs + 1/(Kp·(VGS − Vto)), VGS = 12 V
KB, QE = 1.380649e-23, 1.602176634e-19
THERMAL = {  # folhas de dados (buck6/irf530.pdf, buck6/MBR2060CT.PDF)
    "mosfet": {"rth_ja": 62.0, "rth_jc": 1.7},
    "diode": {"rth_ja": 60.0, "rth_jc": 2.0},
}
MASS_TO220_G, CP_CU = 1.9, 0.385      # MBR2060CT.PDF ("Weight: 1.9 grams"); cobre, J/(g·K)
C_THETA_PRIOR = MASS_TO220_G * CP_CU  # J/K (prior; identificação no E09)
TARGETS = ["vout_v", "il_peak_a", "il_rms_a", "ripple_vpp_v", "pq_w", "pl_w", "pd_w",
           "loss_dissipated_w", "efficiency_corr_pct", "tj_c"]
MAPE_LIMIT = 2.0   # critério de fidelidade digital da dissertação (MAPE < 2 %)


def vdiode(i, t_c):
    """MBR20100CT (standard.dio): Is = 10 µA, N = 1,5, Rs = 5 mΩ; XTI = 3, EG = 1,11 eV."""
    tk, t0 = t_c + 273.15, 300.15
    vt = KB * tk / QE
    is_ = 10e-6 * (tk / t0) ** (3 / 1.5) * np.exp(1.11 / (1.5 * vt) * (tk / t0 - 1))
    return 1.5 * vt * np.log(np.maximum(i, 0) / is_ + 1) + 0.005 * i


def is_diode(t_c):
    tk, t0 = t_c + 273.15, 300.15
    vt = KB * tk / QE
    return 10e-6 * (tk / t0) ** (3 / 1.5) * np.exp(1.11 / (1.5 * vt) * (tk / t0 - 1))


def cycle(vin, vout, L, ra, dcr, t_c, D, n=2000, cp=0.0, tau_r=1e-6):
    """iL(t) num período: subida, desmagnetização e oscilação amortecida pós-desmagnetização
    (L com a capacitância parasita equivalente do nó de chaveamento, cp)."""
    ton = D * TS
    tau1 = L / ra
    ipk = (vin - vout) / ra * (1 - np.exp(-ton / tau1))
    vb = vout + vdiode(ipk / 2, t_c)
    tau2 = L / dcr
    t2 = tau2 * np.log(1 + ipk * dcr / vb)
    t = np.linspace(0, TS, n, endpoint=False)
    i = np.where(t < ton, (vin - vout) / ra * (1 - np.exp(-t / tau1)),
                 np.where(t < ton + t2, (ipk + vb / dcr) * np.exp(-(t - ton) / tau2) - vb / dcr, 0.0))
    i = np.maximum(i, 0)
    vsw_end = vout   # tensão do nó de chaveamento no fim do período (instante de entrada em condução)
    if cp > 0:
        t3 = ton + t2; z0 = np.sqrt(L / cp); w = 1 / np.sqrt(L * cp)
        m = t >= t3
        i[m] = -(vb / z0) * np.sin(w * (t[m] - t3)) * np.exp(-(t[m] - t3) / tau_r)
        vsw_end = vout - vb * np.cos(w * (TS - t3)) * np.exp(-(TS - t3) / tau_r)
    cycle.vsw_end = float(min(max(vsw_end, -0.5), vin))
    return t, i, ipk, ton, t2


PSW_FORMS = {"VI+V2": "a·Vin·Ipk + b·Vin²", "VI+VI2": "a·Vin·Ipk + b·Vin·Ipk²",
             "VI+V2I": "a·Vin·Ipk + b·Vin²·Ipk", "K+VI+I2": "k + a·Vin·Ipk + b·Ipk²"}


def psw_form(th, vin, ipk, T):
    f = th.get("psw_form", "VI+V2")
    second = {"VI+V2": vin ** 2, "VI+VI2": vin * ipk ** 2, "VI+V2I": vin ** 2 * ipk, "K+VI+I2": ipk ** 2}[f]
    k = th.get("k", 0.0) if f == "K+VI+I2" else 0.0
    return (1 / TS) * (k + th["a"] * vin * ipk + th["b"] * second) * (1 + th["g"] * (T - 25))


def operating_point(x: dict, th: dict, t_dev: float | None = None) -> dict:
    """x: vin_v, rload_ohm, tamb_c, rds_on_mult, esr_ohm, dcr_ohm, l_h, c_f.  t_dev: temperatura dos
    dispositivos (None → Tamb, condição equivalente ao SPICE)."""
    T = x["tamb_c"] if t_dev is None else t_dev
    extra = (x["rds_on_mult"] - 1) * RDS_DATASHEET
    rds = RDS_CARD + extra
    ra = R4 + rds + R6_BASE + x["dcr_ohm"]
    D = th["D_eff"]
    kw = {"cp": th.get("cp_f", 0.0), "tau_r": th.get("tau_r_s", 1e-6)}
    f = lambda v: np.mean(cycle(x["vin_v"], v, x["l_h"], ra, x["dcr_ohm"], T, D, **kw)[1]) - v / (x["rload_ohm"] + R1)
    vout = brentq(f, 1.0, x["vin_v"] - 1e-3)
    t, i, ipk, ton, t2 = cycle(x["vin_v"], vout, x["l_h"], ra, x["dcr_ohm"], T, D, **kw)
    if ton + t2 > TS:
        raise ValueError("ponto fora do DCM: o modelo reduzido não cobre CCM")
    iout = vout / (x["rload_ohm"] + R1)
    on, off = t < ton, (t >= ton) & (t < ton + t2)
    i2 = i ** 2
    irms = np.sqrt(i2.mean())
    isw2 = np.where(on, i2, 0).mean()
    pl = x["dcr_ohm"] * i2.mean()
    # condução direta + fuga reversa (Schottky: cresce com Is(T); reverso ≈ Vin com o MOSFET ligado e ≈ Vout no intervalo ocioso)
    vrev = x["vin_v"] * D + vout * max(0.0, 1 - D - t2 / TS)
    pd_ = np.where(off, vdiode(i, T) * i, 0).mean() + th.get("k_rev", 0.0) * is_diode(T) * vrev
    icap = i - iout
    pc = x["esr_ohm"] * (icap ** 2).mean()
    psw = psw_form(th, x["vin_v"], ipk, T)
    pq = (RDS_CARD + extra) * isw2 + psw
    pext = th["c0"] + th["c1"] * x["vin_v"] + R4 * isw2 + R1 * iout ** 2
    pout = vout * iout * x["rload_ohm"] / (x["rload_ohm"] + R1)
    loss = pq + pd_ + pl + pc + R6_BASE * isw2 + pext
    q = np.cumsum(icap) * (TS / len(t))
    vac = (q - q.mean()) / x["c_f"] + x["esr_ohm"] * icap
    m = THERMAL["mosfet"]; dd = THERMAL["diode"]
    return {"vout_v": vout, "iout_a": iout, "il_peak_a": ipk, "il_rms_a": irms,
            "ripple_vpp_v": float(vac.max() - vac.min()), "pq_w": pq, "pl_w": pl, "pd_w": pd_, "pc_w": pc,
            "psw_w": psw, "pext_w": pext, "loss_dissipated_w": loss, "pout_w": pout,
            "efficiency_corr_pct": 100 * pout / (pout + loss),
            "tj_c": x["tamb_c"] + pq * m["rth_ja"],
            "tcase_c": x["tamb_c"] + pq * (m["rth_ja"] - m["rth_jc"]),
            "tj_diode_c": x["tamb_c"] + pd_ * dd["rth_ja"], "dcm_margin": 1 - (ton + t2) / TS}


def electrothermal(x: dict, th: dict, tol=1e-3) -> dict:
    """Regime com auto-aquecimento: T dos dispositivos = Tj (iteração de ponto fixo)."""
    T = x["tamb_c"]
    for _ in range(50):
        r = operating_point(x, th, t_dev=T)
        if abs(r["tj_c"] - T) < tol:
            break
        T = r["tj_c"]
    return r


def transient_tcase(p_w: np.ndarray, tamb_c: np.ndarray, dt_s: float, dev="mosfet", c_theta=C_THETA_PRIOR,
                    tcase0=None) -> np.ndarray:
    """Eq. (4): Cθ dTcase/dt = P − (Tcase − Tamb)/RθCA (Euler exato por passo)."""
    rca = THERMAL[dev]["rth_ja"] - THERMAL[dev]["rth_jc"]
    tau = rca * c_theta
    a = np.exp(-dt_s / tau)
    tc = np.empty(len(p_w)); x = tamb_c[0] if tcase0 is None else tcase0
    for k in range(len(p_w)):
        ss = tamb_c[k] + p_w[k] * rca
        x = ss + (x - ss) * a
        tc[k] = x
    return tc


def row_inputs(r) -> dict:
    return {"vin_v": r.vin_v, "rload_ohm": r.rload_ohm, "tamb_c": r.tamb_c,
            "rds_on_mult": 1 + (r.rds_on_ohm - RDS_DATASHEET) / RDS_DATASHEET,
            "esr_ohm": r.esr_ohm, "dcr_ohm": r.dcr_ohm, "l_h": r.l_h, "c_f": r.c_f}


def main() -> int:
    d = pd.read_csv("data/simulated/processed/E04_spice_anchors.csv")
    d = d[d.quality_flag != "invalid"].reset_index(drop=True)
    dev = d[d.split == "development"]
    X = [row_inputs(r) for r in d.itertuples()]
    Xd = [row_inputs(r) for r in dev.itertuples()]

    # 1) D_eff (Vout) e oscilação pós-desmagnetização cp, tau_r (IL,rms e ripple), development
    th = {"D_eff": 0.45, "cp_f": 0.0, "tau_r_s": 1e-6, "a": 0.0, "b": 0.0, "g": 0.0, "k_rev": 0.0,
          "c0": 0.0, "c1": 0.0}
    if True:   # versão v0 (sem oscilação e sem fuga do diodo) registrada em metadata/E05_decisions.csv
        def r1(p):
            t_ = {**th, "D_eff": p[0], "cp_f": p[1] * 1e-12, "tau_r_s": p[2] * 1e-6}
            o = [operating_point(x, t_) for x in Xd]
            return np.r_[[(b["vout_v"] - y) / y for b, y in zip(o, dev.vout_v)],
                         [(b["il_rms_a"] - y) / y for b, y in zip(o, dev.il_rms_a)],
                         [(b["ripple_vpp_v"] - y) / y for b, y in zip(o, dev.ripple_vpp_v)]]
        res = least_squares(r1, [0.453, 250, 2.0], bounds=([0.40, 10, 0.05], [0.50, 2000, 50]))
        th.update(D_eff=float(res.x[0]), cp_f=float(res.x[1] * 1e-12), tau_r_s=float(res.x[2] * 1e-6))
    # 2) fuga reversa do diodo, k_rev (development; PD por v·i tem baixa componente reativa)
    if True:
        base = [operating_point(x, th) for x in Xd]
        pdf = np.array([b["pd_w"] for b in base])
        unit = np.array([operating_point(x, {**th, "k_rev": 1.0})["pd_w"] for x in Xd]) - pdf
        th["k_rev"] = float(np.dot(unit, dev.pd_w.to_numpy() - pdf) / np.dot(unit, unit))
    # 3) Psw (a, b, g) ajustada à PQ (v·i, três terminais) e consumo do estágio para o acionamento c0, c1
    #    ajustado à coluna p_stage_other_w (perda dissipada robusta − componentes atribuídos). Forma de Psw
    #    escolhida pelo conjunto de validação; ajuste sempre em development.
    base = [operating_point(x, th) for x in Xd]          # com a = b = 0: pq = condução
    vin = dev.vin_v.to_numpy(); ipk = np.array([b_["il_peak_a"] for b_ in base]); T = dev.tamb_c.to_numpy()
    y_q = dev.pq_w.to_numpy() - np.array([b_["pq_w"] for b_ in base])
    A = np.c_[np.ones_like(vin), vin]
    cc, *_ = np.linalg.lstsq(A, dev.p_stage_other_w.to_numpy(), rcond=None)
    th.update(c0=float(cc[0]), c1=float(cc[1]))
    val = d[d.split == "validation"]; Xv = [row_inputs(r) for r in val.itertuples()]
    sel = {}
    for form in PSW_FORMS:
        f_ = lambda p, form=form: psw_form({"psw_form": form, "a": p[0], "b": p[1], "g": p[2], "k": p[3]},
                                           vin, ipk, T) - y_q
        p0 = [1e-8, 1e-10, 0.0, 0.0]
        rq = least_squares(f_, p0, x_scale="jac") if form == "K+VI+I2" else \
            least_squares(lambda p: f_(np.r_[p, 0.0]), p0[:3], x_scale="jac")
        xk = np.r_[rq.x, 0.0][:4]
        cand = {**th, "psw_form": form, "a": float(xk[0]), "b": float(xk[1]), "g": float(xk[2]), "k": float(xk[3])}
        pv = [operating_point(x, cand) for x in Xv]
        lv = np.array([o["loss_dissipated_w"] for o in pv]); qv = np.array([o["pq_w"] for o in pv])
        sel[form] = {k_: cand[k_] for k_ in ("a", "b", "g", "k")} | {
            "expressao": PSW_FORMS[form],
            "mape_val_pq_pct": float(100 * np.mean(np.abs(qv - val.pq_w) / val.pq_w)),
            "mape_val_perda_pct": float(100 * np.mean(np.abs(lv - val.loss_dissipated_w) / val.loss_dissipated_w))}
    best = min(sel, key=lambda k: sel[k]["mape_val_pq_pct"])
    th.update(psw_form=best, a=sel[best]["a"], b=sel[best]["b"], g=sel[best]["g"], k=sel[best]["k"])

    # avaliação (temperatura dos dispositivos = Tamb, como no SPICE)
    pred = pd.DataFrame([operating_point(x, th) for x in X])
    out = d[["scenario_id", "split", "condition", "vin_v", "rload_ohm", "tamb_c", "quality_flag"]].copy()
    fid = {}
    for v in TARGETS:
        out[f"{v}_spice"] = d[v]; out[f"{v}_model"] = pred[v]
        for s in ("development", "validation", "test"):
            m = d.split == s
            y, yh = d.loc[m, v].to_numpy(), pred.loc[m, v].to_numpy()
            ape = 100 * np.abs((yh - y) / y)
            fid.setdefault(v, {})[s] = {"n": int(m.sum()), "mape_pct": float(ape.mean()),
                                        "max_ape_pct": float(ape.max()),
                                        "bias": float(np.mean(yh - y)), "rmse": float(np.sqrt(np.mean((yh - y) ** 2))),
                                        "aprovado_mape_2pct": bool(ape.mean() < MAPE_LIMIT)}
    # variações pareadas degradado − nominal (o modelo reproduz o efeito da degradação?)
    key = ["vin_v", "rload_ohm", "tamb_c"]
    pair = {}
    for v in ["ripple_vpp_v", "pl_w", "pq_w", "loss_dissipated_w", "vout_v"]:
        a_ = out.pivot_table(index=key, columns="condition", values=[f"{v}_spice", f"{v}_model"])
        ds = a_[(f"{v}_spice", "degraded")] - a_[(f"{v}_spice", "nominal")]
        dm = a_[(f"{v}_model", "degraded")] - a_[(f"{v}_model", "nominal")]
        pair[v] = {"spice_mediana": float(ds.median()), "modelo_mediana": float(dm.median()),
                   "erro_abs_medio": float((dm - ds).abs().mean())}

    Path("data/simulated/processed").mkdir(parents=True, exist_ok=True)
    out.to_csv("data/simulated/processed/E05_reduced_vs_spice.csv", index=False)
    params = {
        "model_id": "E05-v2", "status": "calibrated", "base_spice": "E04-v2 (L1 = 2 × MGS DR10121000: 50 µH, 0,0725 Ω); E05-v1 (L = 47 µH) em results/v1_L47uH/", "classe_evidencia": "DS (modelo derivado dos pontos-âncora)",
        "calibration_split": "development", "n_calibration": int(len(dev)),
        "source_anchors": "data/simulated/processed/E04_spice_anchors.csv",
        "fixed": {"Ts_s": TS, "R4_ohm": R4, "R1_ohm": R1, "R6_base_ohm": R6_BASE,
                  "rds_card_ohm": RDS_CARD, "rds_card_source": "LTspice standard.mos IRF530 VDMOS: Rd=50m Rs=12m Kp=5 Vto=4; VGS=12 V",
                  "rds_datasheet_max_ohm": RDS_DATASHEET,
                  "diode_card": "LTspice standard.dio MBR20100CT: Is=10u N=1.5 Rs=5m (XTI=3, EG=1.11 padrão)",
                  "thermal": THERMAL, "c_theta_prior_j_per_k": C_THETA_PRIOR,
                  "c_theta_source": "massa TO-220 1,9 g (buck6/MBR2060CT.PDF) × c_Cu 0,385 J/(g·K); prior não calibrado — identificar no E09",
                  "tau_case_prior_s": {k: (v["rth_ja"] - v["rth_jc"]) * C_THETA_PRIOR for k, v in THERMAL.items()}},
        "fitted": th,
        "domain": {"vin_v": [44, 50], "iout_a": [0.088, 0.253], "tamb_c_anchors": [25, 40],
                   "mode": "DCM apenas", "multipliers_anchors": "nominal e degradado (RDS 1,3; ESR 2,0; DCR 1,4; C 0,9; L 1,0)"},
        "limitations": [
            "RDS(on): efeito entra pela perda de condução calculada; a perda total do MOSFET nos pontos-âncora não o resolve (E04)",
            "Cθ e RθCA não identificáveis no SPICE; Tcase transitório depende do prior",
            "L ≠ 1 e C ≠ 0,9/1,0 não aparecem nos pontos-âncora: uso fora desses níveis é extrapolação pela estrutura física",
            "comparação com o SPICE sem auto-aquecimento (dispositivos a Tamb)"],
    }
    Path("config/reduced_model.yaml").write_text(yaml.safe_dump(params, allow_unicode=True, sort_keys=False), encoding="utf-8")
    rep = {"entregavel": "E05", "gerado_em": datetime.now(timezone.utc).isoformat(),
           "script": "scripts/12_reduced_model.py", "criterio": f"MAPE < {MAPE_LIMIT} % por variável (dissertação, Métrica de Fidelidade Digital)",
           "parametros_ajustados": th, "selecao_forma_psw": sel, "fidelidade": fid, "variacao_pareada": pair}
    et = {}
    for sid in ("A13", "A15", "A23", "A39"):
        r_ = d[d.scenario_id == sid]
        if len(r_):
            x = row_inputs(next(r_.itertuples()))
            a0, a1 = operating_point(x, th), electrothermal(x, th)
            et[sid] = {"tj_sem_autoaquecimento_c": a0["tj_c"], "tj_com_autoaquecimento_c": a1["tj_c"],
                       "pq_sem_w": a0["pq_w"], "pq_com_w": a1["pq_w"], "tcase_com_c": a1["tcase_c"]}
    rep["acoplamento_eletrotermico"] = et
    Path("results/logs/E05_fidelity.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")

    # figura de paridade
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    show = ["vout_v", "il_peak_a", "ripple_vpp_v", "pq_w", "pl_w", "loss_dissipated_w"]
    lab = {"vout_v": "V$_{out}$ [V]", "il_peak_a": "i$_{L,pico}$ [A]", "ripple_vpp_v": "ripple [V]",
           "pq_w": "P$_Q$ [W]", "pl_w": "P$_L$ [W]", "loss_dissipated_w": "perda total [W]"}
    fig, ax = plt.subplots(2, 3, figsize=(10.5, 6.6)); ax = ax.ravel()
    cols = {"development": "#8c8c8c", "validation": "#4c72b0", "test": "#dd8452"}
    for a_, v in zip(ax, show):
        for s, c_ in cols.items():
            m = out.split == s
            a_.scatter(out.loc[m, f"{v}_spice"], out.loc[m, f"{v}_model"], s=18, color=c_,
                       label={"development": "desenvolvimento", "validation": "validação", "test": "teste"}[s],
                       marker="o")
        lo, hi = out[[f"{v}_spice", f"{v}_model"]].min().min(), out[[f"{v}_spice", f"{v}_model"]].max().max()
        a_.plot([lo, hi], [lo, hi], "k:", lw=0.8)
        a_.set_title(f"{lab[v]}  MAPE teste {fid[v]['test']['mape_pct']:.2f} %".replace(".", ","), fontsize=9)
        a_.set_xlabel("SPICE", fontsize=8); a_.set_ylabel("modelo reduzido", fontsize=8); a_.grid(alpha=0.3)
    ax[0].legend(fontsize=7)
    fig.suptitle("E05 — modelo reduzido × pontos-âncora SPICE (calibração apenas em development)", fontsize=10)
    fig.tight_layout(); Path("results/figures").mkdir(parents=True, exist_ok=True)
    fig.savefig("results/figures/E05_parity.png", dpi=200)

    print(json.dumps(th, indent=1))
    for v in TARGETS:
        print(f"{v:22s}" + "  ".join(f"{s[:3]} {fid[v][s]['mape_pct']:6.2f}%/{fid[v][s]['max_ape_pct']:6.2f}%"
                                      for s in ("development", "validation", "test")))
    print(json.dumps(pair, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
