#!/usr/bin/env python3
"""Motor do gêmeo digital RDT-Cond em tempo real.

Envolve o MESMO estimador do lote (scripts/14_rdt_cond.py, método Estimator.step) e o mesmo modelo de
hazard; por isso o processamento de uma telemetria em tempo real reproduz exatamente o processamento
offline (verificado em twin/teste_integracao.py). Para cada amostra recebida do gêmeo físico:

  1. assimilação (EKF): Tcase, Tj, ΔRDS(on), ΔDCR, ΔESR, kθ com incertezas; predição a priori de Tcase;
  2. modelo nominal em malha aberta: Tcase e perda que o conversor nominal teria nas mesmas entradas
     (distância simulação–real ao vivo);
  3. hazard por componente, λ_sys, HR = λ_sys/λ_sys,ref e R_H = exp(−λ_sys·H); IC95 do HR por amostragem;
  4. diagnóstico: NIS (consistência do filtro), latência, perda de pacotes, alarmes de segurança da bancada.

O motor não atua no conversor: comandos da plataforma servem apenas para marcar etapas e eventos.
"""
from __future__ import annotations
import importlib.util, json, math, sys
from collections import deque
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
CANAIS = ("vin_v", "iin_a", "vout_v", "iout_a", "tamb_c", "tcase_c", "tcase_diode_c")
# configuração ampliada (dissertação, subsec:config_ampliada): ⟨V_L⟩ do INA228 nº3 [mV] → DCR e ripple de V_out do
# osciloscópio [V] → ESR. Ausentes (NaN) = telemetria de referência, e o gêmeo faz exatamente as mesmas contas de antes.
CANAIS_AMPLIADA = ("vl_mv", "ripple_vpp_v")
CANAIS_TODOS = CANAIS + CANAIS_AMPLIADA


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m


rdt = _load("rdt", "14_rdt_cond.py")
rm = rdt.rm


# ------------------------------------------------------------------ perfis de DUT (uma plataforma, um DUT por vez)
def _mesclar(base: dict, extra: dict) -> dict:
    for k, v in (extra or {}).items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _mesclar(base[k], v)
        else:
            base[k] = v
    return base


def aplicar_perfil(cfg: dict, perfil: str | None = None) -> dict:
    """Aplica cfg['perfis'][perfil] sobre a configuração base. O perfil vem do argumento, da variável de ambiente
    RDTCOND_PERFIL ou de cfg['perfil'] (padrão: universal = a configuração base, sem mudança nenhuma)."""
    import copy, os
    perfil = perfil or os.environ.get("RDTCOND_PERFIL") or cfg.get("perfil") or "universal"
    out = copy.deepcopy(cfg); out["perfil"] = perfil
    if perfil != "universal":
        if perfil not in (cfg.get("perfis") or {}):
            raise SystemExit(f"perfil '{perfil}' não existe em perfis: {list((cfg.get('perfis') or {}))}")
        _mesclar(out, copy.deepcopy(cfg["perfis"][perfil]))
    out.pop("perfis", None)
    return out


def criar_motor(cfg: dict):
    """Motor do DUT ativo: placa universal (buck em DCM, 4 componentes) ou módulo 300 W (síncrono, 5 componentes)."""
    return MotorModulo300(cfg) if cfg.get("perfil") == "modulo300" else MotorGemeo(cfg)


def _ampliada(cfg: dict, u: dict) -> dict:
    """Os canais ampliados só entram no EKF com motor.canais_ampliados: true (ensaio E09-D). Fora dele o INA228 nº3 e o
    par Kelvin ficam desligados (o filtro RC acrescenta uma perda pequena ao balanço) e um vl_mv ≈ 0 de um módulo
    plugado sem o par não pode ser lido como DCR nula."""
    if not cfg.get("motor", {}).get("canais_ampliados", False):
        u = {**u, "vl_mv": float("nan"), "ripple_vpp_v": float("nan")}
    return u


def _num(v):
    try:
        v = float(v)
        return v if math.isfinite(v) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def carregar_sigma(cfg: dict) -> dict:
    """σ por canal: config/sensors.yaml (calibração da bancada, Guia 5.2) quando preenchido; senão os
    valores a priori do config do gêmeo. Pode ser sobrescrito por cfg['motor']['sigma'] (dict)."""
    m = cfg.get("motor", {})
    if isinstance(m.get("sigma"), dict):
        return {k: float(v) for k, v in m["sigma"].items()}
    sig = {k: float(v) for k, v in m.get("sigma_padrao", {}).items()}
    p = ROOT / "config" / "sensors.yaml"
    if p.exists():
        ch = (yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get("channels", {})
        for k, v in ch.items():
            try:
                sig[k] = float(v.get("uncertainty_std"))
            except (TypeError, ValueError, AttributeError):
                pass
    return sig


class MotorGemeo:
    def __init__(self, cfg: dict):
        self.cfg = cfg; m = cfg.get("motor", {})
        th = rdt.load_th(); grid = rdt.build_grid(th)
        q = m.get("q_param", "auto")
        if q == "auto":
            p = ROOT / "results" / "logs" / "E08_tuning.json"
            q = json.loads(p.read_text())["q_param_escolhido"] if p.exists() else 1e-8
        self.q = float(q)
        self.est = rdt.Estimator(th, grid, q_param=self.q)
        self.sig = carregar_sigma(cfg)
        self.lam_ref = rdt.lam_ref(); self.H = rdt.H_HOURS
        self.rth_d = rm.THERMAL["diode"]["rth_ja"]
        self.dt0 = float(m.get("dt_padrao_s", 0.1))
        self.n_mc = int(m.get("hr_mc_amostras", 200))
        self.lim_on = m.get("ligado", {"vin_min_v": 40.0, "iout_min_a": 0.03})
        self.al = cfg.get("alarmes", {})
        self.rng = np.random.default_rng(20260714)
        self.reset("SEM_RUN")

    # ------------------------------------------------------------------ estado
    def reset(self, run_id: str):
        self.run_id = run_id
        self.est.reset(self.dt0); self.est.x_pred = None
        self.t_prev = None; self.tc_ol = None; self.n = 0
        self.nis_win = deque(); self.ultimo = None

    def _ligado(self, u):
        return (np.isfinite(u["vin_v"]) and u["vin_v"] >= self.lim_on["vin_min_v"]
                and np.isfinite(u["iout_a"]) and u["iout_a"] >= self.lim_on["iout_min_a"])

    # ------------------------------------------------------------------ uma amostra
    def processar(self, t_s: float, u: dict, stage: str = "") -> dict | None:
        u = _ampliada(self.cfg, {k: _num(u.get(k)) for k in CANAIS_TODOS})
        if self.t_prev is not None and t_s <= self.t_prev:
            return None                                     # duplicada ou fora de ordem
        dt = self.dt0 if self.t_prev is None else t_s - self.t_prev
        self.t_prev = t_s; self.n += 1
        out = {"run_id": self.run_id, "t_s": t_s, "stage": stage, **u}
        ligado = self._ligado(u)
        out["ligado"] = int(ligado)
        if not ligado:
            # conversor desligado: sem assimilação de perdas; o nó térmico do filtro acompanha a medição
            if np.isfinite(u["tcase_c"]):
                self.est.x[0] = u["tcase_c"]; self.tc_ol = u["tcase_c"]
            self.est.last.update({k: u[k] for k in ("vin_v", "vout_v", "iout_a", "tamb_c") if np.isfinite(u[k])})
            out.update({"tcase_est_c": u["tcase_c"], "p_med_w": float("nan")})
            self.ultimo = out
            return out
        self.est.x_pred = None
        r = SimpleNamespace(scenario_id=self.run_id, timestamp_s=t_s, ripple_vpp_v=u["ripple_vpp_v"], vl_v=u["vl_mv"] / 1000.0,
                            **{k: u[k] for k in ("vin_v", "iin_a", "vout_v", "iout_a", "tcase_c", "tamb_c")})
        row = self.est.step(r, self.sig, dt)
        xp = self.est.x_pred
        out.update({k: row[k] for k in ("tcase_est_c", "tcase_sd", "tj_est_c", "tj_sd", "pq_est_w", "pd_est_w",
                                        "rds_on_est_ohm", "rds_sd", "dcr_est_ohm", "dcr_sd", "esr_est_ohm",
                                        "esr_sd", "k_theta_est", "k_theta_sd", "innovation_w")})
        out["p_pd"] = int(row["p_symmetric_pd"])
        out["tcase_pred_c"] = float(xp[0]) if xp is not None else float("nan")
        out["nis"] = float(self.est.nis) if self.est.nis is not None else float("nan")
        # modelo nominal em malha aberta (mesmas entradas medidas, parâmetros nominais e Rθ, Cθ a priori)
        vin, iout, tamb = u["vin_v"], u["iout_a"], u["tamb_c"]
        if self.tc_ol is None or not np.isfinite(self.tc_ol):
            self.tc_ol = u["tcase_c"] if np.isfinite(u["tcase_c"]) else tamb
        if np.isfinite(vin) and np.isfinite(iout) and np.isfinite(tamb):
            e = self.est; tj_ol = self.tc_ol
            pq0 = float(e.PQ0(np.array([[vin, iout, np.clip(tj_ol, 15, 90)]]))[0])
            ss = tamb + pq0 * e.rca; a = math.exp(-dt / (e.rca * e.cth))
            self.tc_ol = ss + (self.tc_ol - ss) * a
            out["tcase_ol_c"] = self.tc_ol
            out["p_mod_w"] = float(e.P0(np.array([[vin, iout, np.clip(row["tj_est_c"], 15, 90)]]))[0])
        if all(np.isfinite([u["vin_v"], u["iin_a"], u["vout_v"], u["iout_a"]])):
            out["p_med_w"] = u["vin_v"] * u["iin_a"] - u["vout_v"] * u["iout_a"]
        # hazard (mesma função do lote; T_J do diodo pela perda estimada, como no E08)
        vin, iout, tamb = row["vin_v"], row["iout_a"], row["tamb_c"]     # entradas retidas (amostra ausente)
        tjd = tamb + row["pd_est_w"] * self.rth_d
        lam, comp = rdt.hazard(row["tj_est_c"], tjd, tamb, vin, row["vout_v"], iout,
                               row["rds_on_est_ohm"], row["dcr_est_ohm"], row["esr_est_ohm"])
        lam = float(lam)
        out.update({"vin_h": vin, "vout_h": row["vout_v"], "iout_h": iout, "tamb_h": tamb, "tjd_est_c": float(tjd), "lambda_sys_h": lam, "hr": lam / self.lam_ref,
                    "r_h": math.exp(-lam * self.H),
                    **{f"lam_{k}": float(v) for k, v in comp.items()}})
        # NIS médio na janela (consistência do filtro)
        if np.isfinite(out["nis"]):
            self.nis_win.append((t_s, out["nis"]))
        while self.nis_win and self.nis_win[0][0] < t_s - float(self.al.get("janela_nis_s", 60)):
            self.nis_win.popleft()
        out["nis_medio"] = float(np.mean([v for _, v in self.nis_win])) if self.nis_win else float("nan")
        self.ultimo = out
        return out

    # ------------------------------------------------------------------ IC95 do HR (amostragem)
    def hr_ic95(self, o: dict) -> tuple[float, float]:
        if o is None or not np.isfinite(o.get("hr", np.nan)):
            return float("nan"), float("nan")
        n, g = self.n_mc, self.rng
        tj = o["tj_est_c"] + g.normal(0, o["tj_sd"], n)
        rds = np.maximum(o["rds_on_est_ohm"] + g.normal(0, o["rds_sd"], n), 1e-3)
        dcr = np.maximum(o["dcr_est_ohm"] + g.normal(0, o["dcr_sd"], n), 1e-3)
        esr = np.maximum(o["esr_est_ohm"] + g.normal(0, o["esr_sd"], n), 1e-3)
        lam, _ = rdt.hazard(tj, o["tjd_est_c"], o["tamb_h"], o["vin_h"], o["vout_h"], o["iout_h"], rds, dcr, esr)
        lo, hi = np.percentile(lam / self.lam_ref, [2.5, 97.5])
        return float(lo), float(hi)

    # ------------------------------------------------------------------ alarmes
    def alarmes(self, o: dict, diag: dict) -> list[dict]:
        a, al = [], self.al
        def add(cod, nivel, msg):
            a.append({"codigo": cod, "nivel": nivel, "msg": msg})
        if o is None:
            return a
        g = lambda k: o.get(k, float("nan"))
        if g("tcase_c") > al.get("tcase_max_c", 70):
            add("TCASE_MAX", "critico", f"Tcase {g('tcase_c'):.1f} °C acima de {al.get('tcase_max_c', 70)} °C: abortar")
        if g("iin_a") > al.get("iin_max_a", 0.35):
            add("IIN_MAX", "critico", f"Iin {g('iin_a'):.3f} A acima de {al.get('iin_max_a', 0.35)} A: abortar")
        if g("vout_v") > al.get("vout_max_v", 47) and g("iout_a") > 0.02:
            add("VOUT_MAX", "critico", f"Vout {g('vout_v'):.1f} V acima de {al.get('vout_max_v', 47)} V com carga")
        if o.get("ligado") and g("vout_v") / g("vin_v") < al.get("razao_dcm_min", 0.6):
            add("FORA_DCM", "critico", "Vout/Vin baixo: conversor fora do DCM esperado (rever montagem)")
        if g("tcase_c") - g("tcase_ol_c") > al.get("delta_tcase_modelo_c", 5):
            add("TCASE_MODELO", "critico", f"Tcase {g('tcase_c') - g('tcase_ol_c'):.1f} °C acima do modelo nominal")
        if g("nis_medio") > al.get("nis_fator", 3) * 2:
            add("NIS", "atencao", f"NIS médio {g('nis_medio'):.1f}: filtro inconsistente com os dados (rever σ ou modelo)")
        if o.get("ligado") and not o.get("p_pd", 1):
            add("COV", "atencao", "covariância não positiva definida")
        if not np.isfinite(g("tcase_c")) or not np.isfinite(g("iin_a")):
            add("CANAL", "atencao", "canal Tcase ou Iin ausente na última amostra")
        if diag.get("latencia_ms", 0) > 1000 * al.get("latencia_max_s", 2):
            add("LATENCIA", "atencao", f"latência {diag['latencia_ms']:.0f} ms")
        if diag.get("perda_pct", 0) > al.get("perda_max_pct", 1):
            add("PERDA", "atencao", f"perda de pacotes {diag['perda_pct']:.1f} %")
        return a


# ====================================================================================== perfil modulo300
class MotorModulo300:
    """Gêmeo do módulo 300 W (TPS40057, 2× RU7088R) — o MESMO estimador e o mesmo hazard do lote
    (scripts/17_modulo_300W.py: EstimadorM300, hazard_m300). Canais: os 6 da tese (Vin, Iin, Vout, Iout, T_case de M1,
    T_amb); T_case de M2 não é medida (o estado é propagado pelo modelo térmico) e o campo tcase_diode_c é ignorado."""
    COMPONENTES = ("M1", "M2", "Cin", "Cout", "L1")
    EST_KEYS = ("tcase1_est_c", "tcase1_sd", "tcase2_est_c", "tcase2_sd", "tj1_est_c", "tj2_est_c", "rds1_rel", "rds1_sd",
                "rds2_rel", "rds2_sd", "dcr_rel", "dcr_sd", "esr_rel", "esr_sd", "kth1_est", "kth1_sd", "kth2_est", "kth2_sd",
                "p_m1_est_w", "p_m2_est_w", "d_est")
    COLS = (["run_id", "t_s", "stage", "seq", "recv_unix", "lat_ms", "ligado",
             "vin_v", "iin_a", "vout_v", "iout_a", "tamb_c", "tcase_c", "tcase_diode_c"] + list(EST_KEYS)
            + ["tcase_ol_c", "p_med_w", "p_mod_w", "nis", "nis_medio", "lambda_sys_h", "hr", "r_h"]
            + [f"lam_{c}" for c in ("M1", "M2", "Cin", "Cout", "L1")] + list(CANAIS_AMPLIADA))

    def __init__(self, cfg: dict):
        self.cfg = cfg; m = cfg.get("motor", {})
        self.m3 = _load("m300", "17_modulo_300W.py")
        self.est = self.m3.EstimadorM300()
        self.lam_ref = float(self.m3.lam_ref_m300()); self.H = self.m3.H_HOURS
        self.dt0 = float(m.get("dt_padrao_s", 0.1))
        self.n_mc = int(m.get("hr_mc_amostras", 200))
        self.lim_on = m.get("ligado", {"vin_min_v": 8.0, "iout_min_a": 0.2})
        self.al = cfg.get("alarmes", {})
        self.rng = np.random.default_rng(20260714)
        self.reset("SEM_RUN")

    def nominal(self):
        p = self.est.p0
        return {"rds1_ohm": p["rds25_1"], "rds2_ohm": p["rds25_2"], "dcr_ohm": p["dcr"], "esr_ohm": p["esr_out"]}

    def reset(self, run_id: str):
        self.run_id = run_id; self.est.reset(25.0)
        self.t_prev = None; self.tc_ol = None; self.n = 0; self.ult_u = {}
        self.nis_win = deque(); self.ultimo = None; self.prim = True

    def _ligado(self, u):
        return (np.isfinite(u["vin_v"]) and u["vin_v"] >= self.lim_on["vin_min_v"]
                and np.isfinite(u["iout_a"]) and u["iout_a"] >= self.lim_on["iout_min_a"])

    def processar(self, t_s: float, u: dict, stage: str = "") -> dict | None:
        u = _ampliada(self.cfg, {k: _num(u.get(k)) for k in CANAIS_TODOS})
        if self.t_prev is not None and t_s <= self.t_prev:
            return None
        dt = self.dt0 if self.t_prev is None else t_s - self.t_prev
        self.t_prev = t_s; self.n += 1
        out = {"run_id": self.run_id, "t_s": t_s, "stage": stage, **u}
        for k in ("vin_v", "vout_v", "iout_a", "tamb_c"):                  # entradas ausentes: retém a última
            if np.isfinite(u[k]):
                self.ult_u[k] = u[k]
        ue = {**u, **{k: self.ult_u.get(k, np.nan) for k in ("vin_v", "vout_v", "iout_a", "tamb_c")},
              "tcase2_c": float("nan"), "vl_v": u["vl_mv"] / 1000.0}   # 6 canais: sem termopar em M2
        ligado = self._ligado(u); out["ligado"] = int(ligado)
        if self.prim and np.isfinite(ue["tamb_c"]):
            self.est.reset(ue["tamb_c"]); self.prim = False
        if not ligado or not np.isfinite(ue["tamb_c"]):
            if np.isfinite(u["tcase_c"]):                                     # desligado: o nó térmico segue a medição
                self.est.x[0] = u["tcase_c"]
            if np.isfinite(ue["tamb_c"]):
                self.est.x[1] = ue["tamb_c"]                                  # M2 sem medição: no ambiente
            if np.isfinite(u["tcase_c"]):
                self.tc_ol = u["tcase_c"]
            out.update({"tcase1_est_c": u["tcase_c"], "tcase2_est_c": ue["tamb_c"], "tcase_est_c": u["tcase_c"],
                        "p_med_w": float("nan")})
            self.ultimo = out
            return out
        r = self.est.step(ue, dt)
        out.update({k: float(r[k]) for k in self.EST_KEYS})
        out.update({"tcase_est_c": r["tcase1_est_c"], "tj_est_c": r["tj1_est_c"], "nis": r["nis"], "p_mod_w": r["p_mod_w"]})
        if all(np.isfinite([u["vin_v"], u["iin_a"], u["vout_v"], u["iout_a"]])):
            out["p_med_w"] = u["vin_v"] * u["iin_a"] - u["vout_v"] * u["iout_a"]
        # modelo nominal em malha aberta (M1): T_case que o módulo nominal teria com as mesmas entradas
        o = r["_o"]; rca = self.est.rca[0]; cth = self.est.cth
        if self.tc_ol is None or not np.isfinite(self.tc_ol):
            self.tc_ol = u["tcase_c"] if np.isfinite(u["tcase_c"]) else ue["tamb_c"]
        ss = ue["tamb_c"] + o["p_m1_red"] * rca
        self.tc_ol = ss + (self.tc_ol - ss) * math.exp(-dt / (rca * cth)); out["tcase_ol_c"] = self.tc_ol
        lam, comp, fat = self.m3.hazard_m300(r, ue)
        self._ult_r, self._ult_ue = r, ue
        out.update({"lambda_sys_h": float(lam), "hr": float(lam) / self.lam_ref, "r_h": math.exp(-float(lam) * self.H),
                    "fatores": fat, **{f"lam_{k}": float(v) for k, v in comp.items()}})
        if np.isfinite(out["nis"]):
            self.nis_win.append((t_s, out["nis"]))
        while self.nis_win and self.nis_win[0][0] < t_s - float(self.al.get("janela_nis_s", 60)):
            self.nis_win.popleft()
        out["nis_medio"] = float(np.mean([v for _, v in self.nis_win])) if self.nis_win else float("nan")
        self.ultimo = out
        return out

    def hr_ic95(self, o: dict) -> tuple[float, float]:
        if o is None or not np.isfinite(o.get("hr", np.nan)) or not hasattr(self, "_ult_r"):
            return float("nan"), float("nan")
        g, r, ue = self.rng, self._ult_r, self._ult_ue
        hr = []
        for _ in range(self.n_mc):
            rr = dict(r)
            for k, sd in (("rds1_rel", "rds1_sd"), ("rds2_rel", "rds2_sd"), ("dcr_rel", "dcr_sd"), ("esr_rel", "esr_sd")):
                rr[k] = max(r[k] + g.normal(0, r[sd]), 0.1)
            rr["tj1_est_c"] = r["tj1_est_c"] + g.normal(0, r["tcase1_sd"]); rr["tj2_est_c"] = r["tj2_est_c"] + g.normal(0, r["tcase2_sd"])
            hr.append(self.m3.hazard_m300(rr, ue)[0] / self.lam_ref)
        lo, hi = np.percentile(hr, [2.5, 97.5])
        return float(lo), float(hi)

    def alarmes(self, o: dict, diag: dict) -> list[dict]:
        a, al = [], self.al
        def add(cod, nivel, msg):
            a.append({"codigo": cod, "nivel": nivel, "msg": msg})
        if o is None:
            return a
        g = lambda k: o.get(k, float("nan"))
        tmax = al.get("tcase_max_c", 80)
        if g("tcase_c") > tmax:
            add("TCASE_MAX", "critico", f"T_case de M1 {g('tcase_c'):.1f} °C acima de {tmax} °C: abortar")
        if g("iin_a") > al.get("iin_max_a", 6.0):
            add("IIN_MAX", "critico", f"Iin {g('iin_a'):.2f} A acima de {al.get('iin_max_a', 6.0)} A: abortar")
        if g("vout_v") > al.get("vout_max_v", 30) and g("iout_a") > 0.02:
            add("VOUT_MAX", "critico", f"Vout {g('vout_v'):.1f} V acima de {al.get('vout_max_v', 30)} V (C_out de 35 V)")
        if g("tcase_c") - g("tcase_ol_c") > al.get("delta_tcase_modelo_c", 8):
            add("TCASE_MODELO", "critico", f"T_case de M1 {g('tcase_c') - g('tcase_ol_c'):.1f} °C acima do modelo nominal")
        if g("nis_medio") > al.get("nis_fator", 3) * 3:
            add("NIS", "atencao", f"NIS médio {g('nis_medio'):.1f}: filtro inconsistente com os dados (rever σ ou modelo)")
        if not np.isfinite(g("tcase_c")) or not np.isfinite(g("iin_a")):
            add("CANAL", "atencao", "canal Tcase (M1) ou Iin ausente na última amostra")
        if diag.get("latencia_ms", 0) > 1000 * al.get("latencia_max_s", 2):
            add("LATENCIA", "atencao", f"latência {diag['latencia_ms']:.0f} ms")
        if diag.get("perda_pct", 0) > al.get("perda_max_pct", 1):
            add("PERDA", "atencao", f"perda de pacotes {diag['perda_pct']:.1f} %")
        return a
