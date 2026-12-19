#!/usr/bin/env python3
"""E08 — Núcleo RDT-Cond: estimação de estados (EKF) e hazard/confiabilidade (Roteiro, Parte D, 9.1–9.4).

Pipeline (9.1): carrega telemetria → valida → extrai características → modelo eletrotérmico do estimador
→ EKF → estressores → hazard por mecanismo → λ_sys → R(t+H|t) com intervalo → salva saídas.

Modelo do ESTIMADOR (deliberadamente mais simples que o gerador E06):
  * correntes do ciclo em DCM ideal a partir de Vin, Vout, Iout medidos e L nominal:
        D2 = D·(Vin − Vout)/Vout ; Ipk = 2·Iout/(D + D2)
        Isw² = Ipk²·D/3 ; IL² = Ipk²·(D + D2)/3 ; IC² = IL² − Iout²
  * perda nominal P0(Vin, Iout, T) e PQ0(Vin, Iout, T) interpoladas numa grade do modelo reduzido E05
    (parâmetros nominais); efeito dos estados: ΔP = Isw²·ΔRDS + IL²·ΔDCR + IC²·ΔESR
  * térmico: Eq. (4) com Rθ e Cθ nominais (prior E05) — os cenários usam Rθ, Cθ perturbados.
Estado x = [Tcase, ΔRDS, ΔDCR, ΔESR, kθ] (kθ: erro relativo de RθCA, prior σ = 0,10, igual à incerteza
declarada no E06); medições y = [Tcase, Pperda = Vin·Iin − Vout·Iout]. A variância de Pperda inclui o
erro do modelo do estimador (3 % da perda nominal, da ordem da fidelidade do E05).
Atualização de P na forma de Joseph; restrições físicas (resistências > 0) por projeção; inovação registrada.
R vem do modelo de medição (ruído e quantização declarados da aquisição); Q é ajustada só em development.

Hazard (Cap. 3 da dissertação): λ_i = λ0_i·Φ_T(T_i)·Φ_V(V_i)·Φ_I(I_i)·Φ_D,i (Φ_D por componente) ; λ_sys = Σ λ_i ;
R_H(t) = exp(−λ_sys(t)·H) (estressores mantidos no horizonte); HR = λ_sys/λ_sys,ref.
λ0_i normalizados (λ_sys,ref = 1e-6 h⁻¹ dividido igualmente): valores ABSOLUTOS de R_H são ilustrativos;
a comparação entre cenários usa HR (Roteiro 9.3).
"""
from __future__ import annotations
import importlib.util, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from scipy.interpolate import RegularGridInterpolator

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("rm", HERE / "12_reduced_model.py")
rm = importlib.util.module_from_spec(spec); sys.modules["rm"] = rm; spec.loader.exec_module(rm)

_IND = yaml.safe_load((HERE.parent / "config/converter.yaml").read_text(encoding="utf-8"))["components"]["inductor"]
ESR0 = 0.075
DCR0 = float(_IND["dcr_typ_ohm"]["value"])   # E03-v2: 0,0725 Ω (2 × MGS DR10121000); v1: 0,258 Ω
L0 = float(_IND["l_h"]["value"])             # E03-v2: 50 µH; v1: 47 µH
ALPHA_CU = 0.00393         # 1/K, cobre: DCR(T) = DCR25·(1 + α(T − 25)) no canal ampliado ⟨V_L⟩
KB_EV = 8.617e-5
HAZ = {  # dissertação: Ea (eV), n_I, n_V, β; T de cada mecanismo; referência λ0 normalizada
    "mosfet":    {"Ea": 0.7, "nI": 2.0, "nV": 3.0},
    "diode":     {"Ea": 0.6, "nI": 2.0, "nV": 3.0},
    "inductor":  {"Ea": 0.5, "nI": 1.5, "nV": 0.0},
    "capacitor": {"Ea": 0.4, "nI": 0.0, "nV": 3.0},
}
BETA = {"esr": 0.5, "dcr": 0.3, "rds": 0.4}
REF = {"vin_v": 48.0, "iout_a": 0.18, "vout_v": 40.68, "t_ref_c": 25.0}   # Vout do E03-v2 (v1: 40,86 V)
LAMBDA_SYS_REF = 1e-6     # h⁻¹ (normalização ilustrativa)
H_HOURS = 8760.0
CACHE = Path("data/simulated/processed/E08_estimator_grid.npz")


# ---------------------------------------------------------------- modelo do estimador
def build_grid(th: dict) -> dict:
    if CACHE.exists():
        z = np.load(CACHE)
        return {k: z[k] for k in z.files}
    vin = np.linspace(43, 51, 9); iout = np.linspace(0.07, 0.28, 15); tt = np.array([15, 30, 45, 60, 75, 90.0])
    P0 = np.zeros((len(vin), len(iout), len(tt))); PQ0 = np.zeros_like(P0); PD0 = np.zeros_like(P0)
    RIP0 = np.zeros_like(P0)
    for a, v in enumerate(vin):
        for b, i in enumerate(iout):
            for c, T in enumerate(tt):
                x = {"vin_v": v, "tamb_c": T, "rds_on_mult": 1.0, "esr_ohm": ESR0, "dcr_ohm": DCR0,
                     "l_h": L0, "c_f": 180e-6}
                r = 40.0 / i
                for _ in range(6):
                    o = rm.operating_point({**x, "rload_ohm": r}, th, t_dev=T)
                    r = o["vout_v"] / i - rm.R1
                o = rm.operating_point({**x, "rload_ohm": r}, th, t_dev=T)
                P0[a, b, c] = o["loss_dissipated_w"] - rm.R1 * i ** 2   # perda vista por Vin·Iin − Vout·Iout
                PQ0[a, b, c] = o["pq_w"]; PD0[a, b, c] = o["pd_w"]; RIP0[a, b, c] = o["ripple_vpp_v"]
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE, vin=vin, iout=iout, tt=tt, P0=P0, PQ0=PQ0, PD0=PD0, RIP0=RIP0)
    return {"vin": vin, "iout": iout, "tt": tt, "P0": P0, "PQ0": PQ0, "PD0": PD0, "RIP0": RIP0}


class Estimator:
    def __init__(self, th, grid, q_param=1e-8, q_tc=1e-3, model_err_frac=0.03, k_theta_sd=0.10):
        self.D = th["D_eff"]
        ax = (grid["vin"], grid["iout"], grid["tt"])
        kw = {"bounds_error": False, "fill_value": None}
        self.P0 = RegularGridInterpolator(ax, grid["P0"], **kw)
        self.PQ0 = RegularGridInterpolator(ax, grid["PQ0"], **kw)
        self.PD0 = RegularGridInterpolator(ax, grid["PD0"], **kw)
        self.RIP0 = RegularGridInterpolator(ax, grid["RIP0"], **kw)
        m = rm.THERMAL["mosfet"]; self.rca = m["rth_ja"] - m["rth_jc"]; self.rjc = m["rth_jc"]
        self.cth = rm.C_THETA_PRIOR
        self.Q = np.diag([q_tc, q_param, q_param, q_param, 1e-9])
        self.mef = model_err_frac; self.kth_sd = k_theta_sd
        self.rds0 = rm.RDS_CARD

    def currents(self, vin, vout, iout):
        vout = np.clip(vout, 1.0, vin - 0.5)
        d2 = self.D * (vin - vout) / vout
        d2 = np.clip(d2, 0.0, 1 - self.D)
        ipk = 2 * iout / (self.D + d2)
        isw2 = ipk ** 2 * self.D / 3; il2 = ipk ** 2 * (self.D + d2) / 3
        return ipk, isw2, il2, max(il2 - iout ** 2, 0.0)

    def reset(self, dt: float):
        """Estado inicial do filtro (prior) — usado no processamento em lote e no gêmeo em tempo real."""
        self.x = np.array([np.nan, 0.0, 0.0, 0.0, 0.0])
        # σ a priori de ΔDCR proporcional a DCR0 (0,15 Ω com DCR0 = 0,258 Ω no v1 ⇒ 0,58·DCR0 ≈ 1,45× a faixa de
        # degradação 0,40·DCR0); com o par MGS (0,0725 Ω) vale 0,042 Ω. Decisão D-E08-PRIOR-DCR (E08_decisions.csv)
        self.P = np.diag([1.0, 0.05 ** 2, (0.15 / 0.258 * DCR0) ** 2, 0.1 ** 2, self.kth_sd ** 2])
        self.last = {}; self.dt = dt
        self.a = np.exp(-dt / (self.rca * self.cth))
        self.nis = np.nan

    def run(self, tel: pd.DataFrame, sig: dict, dt: float) -> pd.DataFrame:
        """tel: telemetria de um cenário (canais podem conter NaN = amostra ausente)."""
        self.reset(dt)
        return pd.DataFrame([self.step(r, sig) for r in tel.itertuples()])

    def step(self, r, sig: dict, dt: float | None = None) -> dict:
        """Um passo do EKF (predição + correção) para uma amostra r (atributos dos canais).
        Mesmo código no lote (run) e no gêmeo em tempo real (twin/motor_gemeo.py); dt opcional
        permite amostragem irregular (o fator a do nó térmico é recalculado)."""
        if dt is not None and dt != self.dt:
            self.dt = dt; self.a = np.exp(-dt / (self.rca * self.cth))
        x, P, last, a = self.x, self.P, self.last, self.a
        u = {k: getattr(r, k) for k in ("vin_v", "iin_a", "vout_v", "iout_a", "tcase_c", "tamb_c")}
        u["ripple_vpp_v"] = getattr(r, "ripple_vpp_v", np.nan)
        u["vl_v"] = getattr(r, "vl_v", np.nan)                    # canal ampliado: ⟨V_L⟩ (INA228 nº3 com filtro RC)
        for k in ("vin_v", "vout_v", "iout_a", "tamb_c"):          # entradas ausentes: retém a última
            if not np.isfinite(u[k]):
                u[k] = last.get(k, np.nan)
            else:
                last[k] = u[k]
        if not np.isfinite(x[0]):
            x[0] = u["tcase_c"] if np.isfinite(u["tcase_c"]) else u["tamb_c"]
        if not all(np.isfinite([u["vin_v"], u["vout_v"], u["iout_a"], u["tamb_c"]])):
            self.nis = np.nan
            return self._row(r, x, P, np.nan, np.nan, u)
        ipk, isw2, il2, ic2 = self.currents(u["vin_v"], u["vout_v"], u["iout_a"])
        tj = x[0] + 0.0
        pt = np.array([[u["vin_v"], u["iout_a"], np.clip(tj, 15, 90)]])
        pq0 = float(self.PQ0(pt)[0]); pq = pq0 + isw2 * x[1]
        tj = x[0] + pq * self.rjc
        # predição (Euler exato do nó térmico; parâmetros: passeio aleatório)
        rca = self.rca * (1 + x[4])
        ss = u["tamb_c"] + pq * rca
        F = np.eye(5); F[0, 0] = a; F[0, 1] = (1 - a) * rca * isw2; F[0, 4] = (1 - a) * self.rca * pq
        x = np.array([ss + (x[0] - ss) * a, x[1], x[2], x[3], x[4]])
        P = F @ P @ F.T + self.Q * self.dt
        self.x_pred = x.copy()                              # predição a priori (gêmeo: previsto × medido)
        # medições disponíveis
        H, y, h, Rv = [], [], [], []
        if np.isfinite(u["tcase_c"]):
            H.append([1, 0, 0, 0, 0]); y.append(u["tcase_c"]); h.append(x[0]); Rv.append(sig["tcase_c"] ** 2)
        if np.isfinite(u["iin_a"]):
            p0 = float(self.P0(np.array([[u["vin_v"], u["iout_a"], np.clip(tj, 15, 90)]]))[0])
            pm = u["vin_v"] * u["iin_a"] - u["vout_v"] * u["iout_a"]
            H.append([0, isw2, il2, ic2, 0]); y.append(pm); h.append(p0 + isw2 * x[1] + il2 * x[2] + ic2 * x[3])
            Rv.append((u["iin_a"] * sig["vin_v"]) ** 2 + (u["vin_v"] * sig["iin_a"]) ** 2
                      + (u["iout_a"] * sig["vout_v"]) ** 2 + (u["vout_v"] * sig["iout_a"]) ** 2
                      + (self.mef * p0) ** 2)
        if np.isfinite(u["ripple_vpp_v"]) and "ripple_vpp_v" in sig:   # canal ampliado (S3)
            r0 = float(self.RIP0(np.array([[u["vin_v"], u["iout_a"], np.clip(tj, 15, 90)]]))[0])
            H.append([0, 0, 0, ipk, 0]); y.append(u["ripple_vpp_v"]); h.append(r0 + ipk * x[3])
            Rv.append(sig["ripple_vpp_v"] ** 2 + (self.mef * r0) ** 2)
        if np.isfinite(u["vl_v"]) and "vl_v" in sig:                   # canal ampliado: ⟨V_L⟩ = DCR·⟨I_L⟩ (Eq. dcr_mq)
            kt = 1 + ALPHA_CU * (u["tamb_c"] - 25.0); g = kt * u["iout_a"]   # indutor à T_amb, como no hazard; ⟨I_L⟩ = I_out
            H.append([0, 0, g, 0, 0]); y.append(u["vl_v"]); h.append((DCR0 + x[2]) * g)
            Rv.append(sig["vl_v"] ** 2 + ((DCR0 + x[2]) * kt * sig["iout_a"]) ** 2)
        innov = np.nan; self.nis = np.nan
        if H:
            H = np.array(H, float); Rm = np.diag(Rv); nu = np.array(y) - np.array(h)
            S = H @ P @ H.T + Rm; Si = np.linalg.inv(S); K = P @ H.T @ Si
            self.nis = float(nu @ Si @ nu)                     # NIS: consistência do filtro (diagnóstico)
            x = x + K @ nu
            I_KH = np.eye(5) - K @ H
            P = I_KH @ P @ I_KH.T + K @ Rm @ K.T            # forma de Joseph
            P = 0.5 * (P + P.T)
            innov = float(nu[1]) if len(nu) > 1 else float(nu[0])
        # restrições físicas: resistências positivas
        x[1] = max(x[1], -0.9 * self.rds0); x[2] = max(x[2], -0.9 * DCR0); x[3] = max(x[3], -0.9 * ESR0)
        self.x, self.P = x, P
        return self._row(r, x, P, innov, isw2, u)

    def _row(self, r, x, P, innov, isw2, u):
        sd = np.sqrt(np.clip(np.diag(P), 0, None))
        pq = np.nan
        if np.isfinite(isw2):
            pq = float(self.PQ0(np.array([[u["vin_v"], u["iout_a"], np.clip(x[0], 15, 90)]]))[0]) + isw2 * x[1]
        pd_ = float(self.PD0(np.array([[u["vin_v"], u["iout_a"], np.clip(x[0], 15, 90)]]))[0]) \
            if np.isfinite(u["vin_v"]) and np.isfinite(u["iout_a"]) else np.nan
        return {"scenario_id": r.scenario_id, "timestamp_s": r.timestamp_s,
                "tcase_est_c": x[0], "tcase_sd": sd[0], "tj_est_c": x[0] + (pq * self.rjc if np.isfinite(pq) else 0),
                "tj_sd": sd[0], "pq_est_w": pq, "pd_est_w": pd_,
                "rds_on_est_ohm": self.rds0 + x[1], "rds_sd": sd[1],
                "dcr_est_ohm": DCR0 + x[2], "dcr_sd": sd[2], "esr_est_ohm": ESR0 + x[3], "esr_sd": sd[3],
                "k_theta_est": x[4], "k_theta_sd": sd[4], "innovation_w": innov, "p_symmetric_pd": bool(np.all(np.linalg.eigvalsh(P) > -1e-12)),
                "vin_v": u["vin_v"], "vout_v": u["vout_v"], "iout_a": u["iout_a"], "tamb_c": u["tamb_c"]}


# ---------------------------------------------------------------- hazard
def hazard(tj_mos, tj_diode, t_amb, vin, vout, iout, rds, dcr, esr):
    """λ_sys (h⁻¹) e componentes; T em °C. Indutor e capacitor à Tamb (sem nó térmico próprio).
    Fator de degradação ESPECÍFICO por componente (E08-v2, decisão D-E08-PHID): cada precursor só acelera o
    mecanismo do próprio componente — R_DS(on) → MOSFET, DCR → indutor, ESR → capacitor; o diodo não tem
    precursor paramétrico na telemetria (Φ_D = 1). Na versão v1 um Φ_D comum multiplicava os quatro componentes."""
    lam0 = LAMBDA_SYS_REF / 4
    tref = REF["t_ref_c"] + 273.15
    phi_d = {"mosfet": 1 + BETA["rds"] * (np.asarray(rds) / rm.RDS_CARD - 1),
             "diode": 1.0,
             "inductor": 1 + BETA["dcr"] * (np.asarray(dcr) / DCR0 - 1),
             "capacitor": 1 + BETA["esr"] * (np.asarray(esr) / ESR0 - 1)}
    T = {"mosfet": tj_mos, "diode": tj_diode, "inductor": t_amb, "capacitor": t_amb}
    V = {"mosfet": vin / REF["vin_v"], "diode": vin / REF["vin_v"], "inductor": 1.0, "capacitor": vout / REF["vout_v"]}
    I = {"mosfet": iout / REF["iout_a"], "diode": iout / REF["iout_a"], "inductor": iout / REF["iout_a"], "capacitor": 1.0}
    comp = {}
    for k, p in HAZ.items():
        phi_t = np.exp(p["Ea"] / KB_EV * (1 / tref - 1 / (np.asarray(T[k]) + 273.15)))
        comp[k] = lam0 * phi_t * np.asarray(V[k]) ** p["nV"] * np.asarray(I[k]) ** p["nI"] * phi_d[k]
    lam = sum(comp.values())
    return lam, comp


def lam_ref():
    """λ_sys no ponto nominal do E03 (48 V, 228 Ω, 25 °C; T_J,MOS = 33,1 °C e T_J,D1 = 25,8 °C)."""
    lam, _ = hazard(33.1, 25.8, REF["t_ref_c"], REF["vin_v"], REF["vout_v"], REF["iout_a"],
                    rm.RDS_CARD, DCR0, ESR0)
    return float(lam)


def load_th():
    return yaml.safe_load(Path("config/reduced_model.yaml").read_text(encoding="utf-8"))["fitted"]


def sensor_sigma(tel: pd.DataFrame, noise_frac: float, bits: int) -> dict:
    """σ por canal do modelo de medição declarado (ruído relativo à faixa + quantização)."""
    sig = {}
    for c in ("vin_v", "iin_a", "vout_v", "iout_a", "tcase_c", "tamb_c", "ripple_vpp_v", "vl_v"):
        if c not in tel or not np.isfinite(tel[c].to_numpy(float)).any():
            if c not in ("ripple_vpp_v", "vl_v"):
                sig[c] = np.inf
            continue
        x = tel[c].to_numpy(float)
        span = max(np.nanmax(x) - np.nanmin(x), abs(np.nanmean(x)))
        q = (np.nanmax(x) - np.nanmin(x)) / (2 ** bits - 1)
        sig[c] = float(np.sqrt((noise_frac * span) ** 2 + q ** 2 / 12))
    return sig
