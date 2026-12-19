#!/usr/bin/env python3
"""Indicadores derivados para os painéis 4 (gêmeo do buck) e 5 (saúde e confiabilidade) e para as
comparações da instrumentação (painel 3). Funções puras, chamadas pelo serviço de borda (edge_bancada.py)
sobre o estado que o gêmeo publica em rdtcond/<DUT>/gemeo (servico_gemeo.py → motor_gemeo.py).

Nada aqui altera o estimador: as correntes vêm de Estimator.currents (mesma função do lote, DCM analítico),
os fatores de estresse e de aceleração refazem, termo a termo, rdt.hazard (Cap. 3 da dissertação), e a
confiabilidade segue as Eqs. de R_H e RUL da dissertação:

  R_H = exp(−λ_sys·H)        (estressores mantidos no horizonte H = 8760 h)
  RUL = inf{τ : R(t+τ|t) ≤ R_crit} = −ln(R_crit)/λ_sys   (mesma hipótese de estressores constantes)

As taxas de base são normalizadas (λ_sys,ref = 1e-6 h⁻¹): R_H e RUL são condicionais e ilustrativos; a saída
principal é a razão de hazard (HR). R_crit não tem valor padrão: deve ser definido no protocolo e registrado
(dissertação, Seção de decisão: "não se assume R_crit = 0,9 como valor universal"). Sem R_crit, RUL = None.
"""
from __future__ import annotations
import math
from types import SimpleNamespace

import motor_gemeo as mg

rdt, rm = mg.rdt, mg.rm
TH = rdt.load_th()
_EST_D = SimpleNamespace(D=TH["D_eff"])          # Estimator.currents só usa self.D
COMPONENTES = ("mosfet", "diode", "inductor", "capacitor")


def _f(v):
    try:
        v = float(v)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _ok(*v):
    return all(x is not None for x in v)


# ---------------------------------------------------------------------------------------------- painel 4
def correntes(vin, vout, iout):
    """Formas de onda DCM (triangular): pico e eficazes de L, MOSFET e capacitor; médias de MOSFET e diodo."""
    if not _ok(vin, vout, iout) or iout <= 0 or vin <= vout:
        return {}
    ipk, isw2, il2, ic2 = rdt.Estimator.currents(_EST_D, vin, vout, iout)
    D = _EST_D.D
    d2 = min(max(D * (vin - vout) / max(vout, 1.0), 0.0), 1 - D)
    return {"il_pico_a": float(ipk), "il_rms_a": math.sqrt(il2), "imos_rms_a": math.sqrt(isw2),
            "imos_med_a": float(ipk) * D / 2, "idiodo_med_a": float(ipk) * d2 / 2,
            "idiodo_rms_a": float(ipk) * math.sqrt(d2 / 3), "icap_rms_a": math.sqrt(ic2),
            "d_on": D, "d2_desmag": d2, "margem_dcm": 1 - D - d2}


def fatores(st):
    """Fatores de estresse e de aceleração por componente, exatamente como em rdt.hazard."""
    m, e = st.get("med", {}), st.get("est", {})
    vin, vout, iout, tamb = (_f(m.get(k)) for k in ("vin_v", "vout_v", "iout_a", "tamb_c"))
    tj, tjd = _f(e.get("tj_est_c")), _f(e.get("tjd_est_c"))
    rds, dcr, esr = (_f(e.get(k)) for k in ("rds_on_est_ohm", "dcr_est_ohm", "esr_est_ohm"))
    if not _ok(vin, vout, iout, tamb, tj, tjd, rds, dcr, esr):
        return {}
    ref = rdt.REF; tref = ref["t_ref_c"] + 273.15
    T = {"mosfet": tj, "diode": tjd, "inductor": tamb, "capacitor": tamb}
    V = {"mosfet": vin / ref["vin_v"], "diode": vin / ref["vin_v"], "inductor": 1.0, "capacitor": vout / ref["vout_v"]}
    I = {"mosfet": iout / ref["iout_a"], "diode": iout / ref["iout_a"], "inductor": iout / ref["iout_a"], "capacitor": 1.0}
    phi_d = {"mosfet": 1 + rdt.BETA["rds"] * (rds / rm.RDS_CARD - 1), "diode": 1.0,
             "inductor": 1 + rdt.BETA["dcr"] * (dcr / rdt.DCR0 - 1), "capacitor": 1 + rdt.BETA["esr"] * (esr / rdt.ESR0 - 1)}
    out = {}
    lam0 = rdt.LAMBDA_SYS_REF / 4
    for k, p in rdt.HAZ.items():
        af_t = math.exp(p["Ea"] / rdt.KB_EV * (1 / tref - 1 / (T[k] + 273.15)))
        fv, fi = V[k] ** p["nV"], I[k] ** p["nI"]
        out[k] = {"t_c": T[k], "s_v": V[k], "s_i": I[k], "af_t": af_t, "phi_v": fv, "phi_i": fi, "phi_d": phi_d[k],
                  "af_total": af_t * fv * fi * phi_d[k], "lam_h": lam0 * af_t * fv * fi * phi_d[k],
                  "ea_ev": p["Ea"], "n_v": p["nV"], "n_i": p["nI"]}
    return out


def gemeo_modulo(st, lim_term):
    """Painel 4 no perfil modulo300 (síncrono, 5 componentes): mesmas chaves que o painel lê, com M1 no lugar do
    MOSFET; os fatores vêm do próprio motor (scripts/17_modulo_300W.hazard_m300), sem recalcular aqui."""
    m, e, mod, haz = st.get("med", {}), st.get("est", {}), st.get("mod", {}), st.get("haz", {}) or {}
    vin, iin, vout, iout, tamb, tc1, tc2 = (_f(m.get(k)) for k in ("vin_v", "iin_a", "vout_v", "iout_a", "tamb_c", "tcase_c", "tcase_diode_c"))
    pin = vin * iin if _ok(vin, iin) else None
    pout = vout * iout if _ok(vout, iout) else None
    perda = pin - pout if _ok(pin, pout) else None
    pmod = _f(mod.get("p_mod_w"))
    tj1, tj2 = _f(e.get("tj1_est_c")), _f(e.get("tj2_est_c"))
    nom = st.get("nominal", {})
    desv = {}
    for k, kn, ks in (("rds1_rel", "rds1_ohm", "rds1_sd"), ("rds2_rel", "rds2_ohm", "rds2_sd"),
                      ("dcr_rel", "dcr_ohm", "dcr_sd"), ("esr_rel", "esr_ohm", "esr_sd")):
        r, v0, sd = _f(e.get(k)), _f(nom.get(kn)), _f(e.get(ks))
        if _ok(r, v0):
            desv[k.replace("_rel", "")] = {"est": r * v0, "nominal": v0, "sd": (sd * v0) if sd is not None else None,
                                           "rel_pct": 100 * (r - 1), "z": (r - 1) / sd if sd else None}
    tjmax = lim_term.get("tj_max_mosfet_c", 175)
    margens = {k: tjmax - t for k, t in (("tj_m1_c", tj1), ("tj_m2_c", tj2)) if t is not None}
    for k, t in (("tcase_m1_aborto_c", tc1), ("tcase_m2_aborto_c", tc2)):
        if t is not None:
            margens[k] = lim_term.get("tcase_aborto_c", 80) - t
    return {"vin_v": vin, "vout_v": vout, "iin_a": iin, "iout_a": iout, "ganho": vout / vin if _ok(vin, vout) and vin else None,
            "d_est": _f(e.get("d_est")),
            "componentes": {"M1": "MOSFET M1 (alto)", "M2": "MOSFET M2 (baixo)", "Cin": "C entrada", "Cout": "C saída", "L1": "Indutor L1"},
            "desvio_nomes": {"rds1": "R<sub>DS(on)</sub> M1", "rds2": "R<sub>DS(on)</sub> M2", "dcr": "DCR L1", "esr": "ESR C saída"},
            "potencias": {"pin_w": pin, "pout_w": pout, "perda_medida_w": perda, "perda_modelo_w": pmod,
                          "residuo_balanco_w": perda - pmod if _ok(perda, pmod) else None,
                          "eficiencia_pct": 100 * pout / pin if _ok(pin, pout) and pin > 0 else None,
                          "p_mosfet_est_w": _f(e.get("p_m1_est_w")), "p_m2_est_w": _f(e.get("p_m2_est_w"))},
            "temperaturas": {"tamb_c": tamb, "tcase_c": tc1, "tcase2_c": None, "tcase_est_c": _f(e.get("tcase1_est_c")),
                             "tcase_modelo_c": _f(mod.get("tcase_ol_c")), "tj_mosfet_c": tj1, "tj_mosfet_sd": _f(e.get("tcase1_sd")),
                             "tj_m2_c": tj2, "k_theta": _f(e.get("kth1_est")), "k_theta_sd": _f(e.get("kth1_sd")),
                             "k_theta2": _f(e.get("kth2_est")), "k_theta2_sd": _f(e.get("kth2_sd"))},
            "margens_c": margens, "desvios": desv, "fatores": haz.get("fatores") or {},
            "nis_medio": _f(e.get("nis_medio"))}


def gemeo_buck(st, lim_term):
    """Painel 4: tensões, correntes internas, potências e balanço, temperaturas e margens, estresse e degradação."""
    if st.get("perfil") == "modulo300":
        return gemeo_modulo(st, lim_term)
    m, e, mod = st.get("med", {}), st.get("est", {}), st.get("mod", {})
    vin, iin, vout, iout, tamb, tcase = (_f(m.get(k)) for k in ("vin_v", "iin_a", "vout_v", "iout_a", "tamb_c", "tcase_c"))
    pin = vin * iin if _ok(vin, iin) else None
    pout = vout * iout if _ok(vout, iout) else None
    perda = pin - pout if _ok(pin, pout) else None
    tj, tjd = _f(e.get("tj_est_c")), _f(e.get("tjd_est_c"))
    pq = _f(e.get("pq_est_w"))
    pd = (tjd - tamb) / rm.THERMAL["diode"]["rth_ja"] if _ok(tjd, tamb) else None
    pmod = _f(mod.get("p_mod_w"))
    tc_ol = _f(mod.get("tcase_ol_c"))
    nom = st.get("nominal", {})
    desv = {}
    for k, kn, ks in (("rds_on_est_ohm", "rds_on_ohm", "rds_sd"), ("dcr_est_ohm", "dcr_ohm", "dcr_sd"),
                      ("esr_est_ohm", "esr_ohm", "esr_sd")):
        v, v0, sd = _f(e.get(k)), _f(nom.get(kn)), _f(e.get(ks))
        if _ok(v, v0) and v0:
            desv[k.replace("_est_ohm", "")] = {"est": v, "nominal": v0, "sd": sd, "rel_pct": 100 * (v / v0 - 1),
                                                "z": (v - v0) / sd if sd else None}
    margens = {}
    if tj is not None:
        margens["tj_mosfet_c"] = lim_term["tj_max_mosfet_c"] - tj
    if tjd is not None:
        margens["tj_diodo_c"] = lim_term["tj_max_diodo_c"] - tjd
    if tcase is not None:
        margens["tcase_aborto_c"] = lim_term["tcase_aborto_c"] - tcase
    return {"vin_v": vin, "vout_v": vout, "iin_a": iin, "iout_a": iout, "ganho": vout / vin if _ok(vin, vout) and vin else None,
            "correntes": correntes(vin, vout, iout),
            "potencias": {"pin_w": pin, "pout_w": pout, "perda_medida_w": perda, "perda_modelo_w": pmod,
                          "residuo_balanco_w": perda - pmod if _ok(perda, pmod) else None,
                          "eficiencia_pct": 100 * pout / pin if _ok(pin, pout) and pin > 0 else None,
                          "p_mosfet_est_w": pq, "p_diodo_est_w": pd,
                          "p_outras_w": perda - pq - pd if _ok(perda, pq, pd) else None},
            "temperaturas": {"tamb_c": tamb, "tcase_c": tcase, "tcase_est_c": _f(e.get("tcase_est_c")),
                             "tcase_modelo_c": tc_ol, "tj_mosfet_c": tj, "tj_mosfet_sd": _f(e.get("tj_sd")),
                             "tj_diodo_c": tjd, "k_theta": _f(e.get("k_theta_est")), "k_theta_sd": _f(e.get("k_theta_sd"))},
            "margens_c": margens, "desvios": desv, "fatores": fatores(st),
            "nis_medio": _f(e.get("nis_medio"))}


# ---------------------------------------------------------------------------------------------- painel 5
class Confiabilidade:
    """Hazard acumulado do run, R_H com IC95, RUL condicionado a R_crit e estado operacional."""

    def __init__(self, cfg_conf: dict):
        self.rcrit = cfg_conf.get("r_crit")              # None até o protocolo definir
        self.run = None; self.Lambda = 0.0; self.t_prev = None; self.h_ligado = 0.0

    def atualizar(self, st, alarmes_bancada):
        haz = st.get("haz", {}) or {}
        run, t = st.get("run"), _f(st.get("t_s"))
        if run != self.run:
            self.run, self.Lambda, self.t_prev, self.h_ligado = run, 0.0, None, 0.0
        lam, H = _f(haz.get("lambda_sys_h")), _f(haz.get("H_h")) or rdt.H_HOURS
        if t is not None and self.t_prev is not None and lam is not None and st.get("ligado") and 0 < t - self.t_prev < 600:
            dh = (t - self.t_prev) / 3600.0
            self.Lambda += lam * dh; self.h_ligado += dh
        if t is not None:
            self.t_prev = t
        hr, lo, hi = _f(haz.get("hr")), _f(haz.get("hr_lo")), _f(haz.get("hr_hi"))
        lref = _f(haz.get("lam_ref_h")) or rdt.lam_ref()          # λ_sys,ref do motor do perfil ativo
        r_h = _f(haz.get("r_h"))
        r_h_ic = [math.exp(-hi * lref * H), math.exp(-lo * lref * H)] if _ok(lo, hi) else None
        rul = -math.log(self.rcrit) / lam if (self.rcrit and lam) else None
        lam_c = {k: _f(v) for k, v in (haz.get("lam") or {}).items()} or {k: None for k in COMPONENTES}
        estado, motivos = self.estado(st, hr, lo, r_h, alarmes_bancada)
        return {"lambda_sys_h": lam, "fit": lam * 1e9 if lam is not None else None,
                "lam_comp_h": lam_c, "fit_comp": {k: (v * 1e9 if v is not None else None) for k, v in lam_c.items()},
                "frac_comp": (haz.get("frac") or {}), "hr": hr, "hr_ic95": [lo, hi] if _ok(lo, hi) else None,
                "H_h": H, "r_h": r_h, "r_h_ic95": r_h_ic, "f_h": 1 - r_h if r_h is not None else None,
                "hazard_acum": self.Lambda, "r_acum_run": math.exp(-self.Lambda), "h_ligado_run": self.h_ligado,
                "r_crit": self.rcrit, "rul_h": rul,
                "rul_nota": None if self.rcrit else "R_crit não definido no protocolo: RUL não calculado",
                "estado": estado, "motivos": motivos,
                "aviso": "taxas de base normalizadas (λ_sys,ref = 1e-6 h⁻¹): R_H e RUL condicionais e ilustrativos; use HR"}

    def estado(self, st, hr, hr_lo, r_h, alarmes_bancada):
        """normal / atencao / degradacao_provavel / condicao_insegura, só com limiares já congelados
        (alarmes do gêmeo e do roteiro) e com R_crit quando o protocolo o definir."""
        al = (st.get("alarmes") or []) + (alarmes_bancada or [])
        seg = {"TCASE_MAX", "IIN_MAX", "VOUT_MAX", "FORA_DCM", "INTERTRAVAMENTO", "RD_PROTECAO", "SEM_TELEMETRIA"}
        crit = [a for a in al if a.get("codigo") in seg]
        if crit:
            return "condicao_insegura", [a["msg"] for a in crit]
        degr = [a["msg"] for a in al if a.get("codigo") == "TCASE_MODELO"]
        if self.rcrit and r_h is not None and r_h < self.rcrit:
            degr.append(f"R_H = {r_h:.4f} abaixo de R_crit = {self.rcrit}")
        if degr:
            return "degradacao_provavel", degr
        aten = [a["msg"] for a in al if a.get("nivel") in ("atencao", "critico")]
        if hr_lo is not None and hr_lo > 1.0:
            aten.append(f"HR acima da referência com 95 % de confiança (limite inferior {hr_lo:.2f})")
        if aten:
            return "atencao", aten
        return "normal", []


# ---------------------------------------------------------------------------------------------- painel 3
def comparacoes(st, inst, cfg_cmp):
    """Instrumentos de referência × sensores do Edge (INA228, termopar): diferença absoluta e relativa."""
    m = (st or {}).get("med", {})
    def par(nome, ref, edge, unid):
        ref, edge = _f(ref), _f(edge)
        if not _ok(ref, edge):
            return {"nome": nome, "ref": ref, "edge": edge, "unid": unid, "dif": None, "dif_pct": None, "ok": None}
        d = edge - ref; pct = 100 * d / ref if ref else None
        tol = cfg_cmp.get("tol_pct", 2.0)
        return {"nome": nome, "ref": ref, "edge": edge, "unid": unid, "dif": d, "dif_pct": pct,
                "ok": (abs(pct) <= tol) if pct is not None else None}
    rd, at, ow, osc = (inst.get(k) or {} for k in ("rd6018", "atorch", "owon", "osc"))
    # correntes dos LEDs da placa universal (comparacoes.derivacoes): o LED1 (R17, em VIN48) sai ANTES do shunt do
    # INA228 nº1 → a RD6018 mede ≈ 4,6 mA a mais; o LED3 (R19, VOUT → J2−) volta PELO shunt do INA228 nº2 → o INA mede
    # ≈ 0,6 mA a mais que a Atorch. Sem descontar, Iin sairia ≈ 3 % fora da tolerância de 2 % só por causa do LED1.
    dv = cfg_cmp.get("derivacoes") or {}
    vf = float(dv.get("vf_led_v", 1.9))
    def i_led(v, r, vf_):
        v = _f(v)
        return max(v - vf_, 0.0) / float(r) if (v is not None and r) else 0.0
    iin_ref = _f(rd.get("i_out"))     # R17 sem LED (resistor de descarga) → vf_r17_v: 0
    iin_ref = iin_ref - i_led(rd.get("v_out"), dv.get("r17_ohm"), float(dv.get("vf_r17_v", vf))) if iin_ref is not None else None
    iout_ref = _f(at.get("i"))
    iout_ref = iout_ref + i_led(m.get("vout_v"), dv.get("r19_ohm"), float(dv.get("vf_r19_v", vf))) if iout_ref is not None else None
    out = [par("Vin: RD6018 × INA228 nº1", rd.get("v_out"), m.get("vin_v"), "V"),
           par("Iin: RD6018 (− R17) × INA228 nº1" if dv.get("r17_ohm") else "Iin: RD6018 × INA228 nº1", iin_ref, m.get("iin_a"), "A"),
           par("Vout: Atorch × INA228 nº2", at.get("v"), m.get("vout_v"), "V"),
           par("Iout: Atorch (+ LED3) × INA228 nº2" if dv.get("r19_ohm") else "Iout: Atorch × INA228 nº2", iout_ref, m.get("iout_a"), "A")]
    canal = cfg_cmp.get("owon_canal")
    if canal:                                   # redundância: sem leitura do OWON, a referência de Vout é a Atorch
        if _f(ow.get("valor")) is not None and ow.get("conectado", True):
            out.append(par(f"OWON × {canal}", ow.get("valor"), m.get(canal), ow.get("unidade", "")))
        else:
            out.append(par(f"Vout de referência: Atorch (OWON sem leitura) × {canal}", at.get("v"), m.get(canal), "V"))
    med = osc.get("medidas") or {}
    for k, alvo, unid in (("fsw_hz", cfg_cmp.get("fsw_hz"), "Hz"), ("duty", cfg_cmp.get("duty"), "")):
        if k in med:
            out.append(par(f"Osciloscópio {k} × configuração", alvo, med[k].get("valor") if isinstance(med[k], dict) else med[k], unid))
    return out


def carga_vital(at, med, r_cr_ohm, tol_pct=5.0):
    """Sinais vitais da carga: da Atorch se ela estiver lendo; senão, da saída do conversor (J2), medida pela
    placa (Vout e Iout do INA228 nº2) — é a mesma tensão e a mesma corrente que entram na carga."""
    if at.get("conectado") and _ok(_f(at.get("v")), _f(at.get("i"))):
        fonte, v, i = "atorch", _f(at.get("v")), _f(at.get("i"))
    else:
        med = med or {}
        fonte, v, i = "placa", _f(med.get("vout_v")), _f(med.get("iout_a"))
    if not _ok(v, i):
        return {"fonte": None, "v": None, "i": None, "p": None, "r_eq_ohm": None, "i_esperada_a": None, "dif_pct": None, "ok": None}
    c = carga_consistente({"v": v, "i": i}, r_cr_ohm, tol_pct)
    return {"fonte": fonte, "v": v, "i": i, "p": v * i, "r_eq_ohm": v / i if i > 1e-3 else None, **c}


def carga_consistente(at, r_cr_ohm, tol_pct=5.0):
    """Atorch em CR: corrente esperada V/R × corrente medida (o setpoint CR não é legível pelo BLE)."""
    v, i = _f(at.get("v")), _f(at.get("i"))
    if not _ok(v, i) or not r_cr_ohm or v < 1:
        return {"i_esperada_a": None, "dif_pct": None, "ok": None}
    ie = v / r_cr_ohm; pct = 100 * (i - ie) / ie
    return {"i_esperada_a": ie, "dif_pct": pct, "ok": abs(pct) <= tol_pct}


# ---------------------------------------------------------------------------------------------- manutenção
# 2026-11-20: todo alarme e aviso no mesmo formato (o que acontece, causa, ação, prazo, ação automática, base),
# a partir de twin/catalogo_manutencao.yaml. Os avisos preditivos usam só grandezas que o gêmeo já publica.
PRAZO = {"imediato": "imediato", "neste_turno": "neste turno", "proxima_parada": "na próxima parada programada",
         "planejar": "planejar"}
ORDEM_NIVEL = {"critico": 0, "atencao": 1, "info": 2}


def carregar_catalogo(caminho):
    import yaml
    from pathlib import Path
    p = Path(caminho)
    return yaml.safe_load(p.read_text(encoding="utf-8")) if p.exists() else {"preditivo": {}, "eventos": {}}


def avisos_preditivos(buck: dict, conf: dict, lim: dict) -> list[dict]:
    """Avisos que antecipam a falha: margem térmica, HR, R_H < R_crit e indícios de degradação por componente."""
    a, buck, conf = [], buck or {}, conf or {}
    mg_ = (buck.get("margens_c") or {}).get("tj_mosfet_c")
    if _f(mg_) is not None and mg_ < lim.get("tj_margem_c", 25):
        a.append({"codigo": "TJ_MARGEM", "nivel": "atencao", "msg": f"T_J do MOSFET a {mg_:.1f} °C do limite"})
    ic = conf.get("hr_ic95") or []
    if len(ic) == 2 and _f(ic[0]) is not None and ic[0] > lim.get("hr_lo_min", 1.0):
        fit = conf.get("fit_comp") or {}
        dom = max(fit, key=lambda k: fit[k] or 0) if fit else None
        nomes = {"mosfet": "MOSFET", "diode": "diodo", "inductor": "indutor", "capacitor": "capacitor"}
        a.append({"codigo": "HR_ALTO", "nivel": "atencao",
                  "msg": f"HR {conf.get('hr', 0):.2f} (IC95 {ic[0]:.2f}–{ic[1]:.2f})" + (f"; maior taxa de falha: {nomes.get(dom, dom)}" if dom else "")})
    rc, rh = _f(conf.get("r_crit")), _f(conf.get("r_h"))
    if rc and rh is not None and rh < rc:
        rul = _f(conf.get("rul_h"))
        a.append({"codigo": "RH_CRIT", "nivel": "atencao",
                  "msg": f"R_H = {rh:.4f} abaixo de R_crit = {rc}" + (f"; trocar antes de {rul:.0f} h de operação" if rul else "")})
    for k, cod in (("esr", "DEG_ESR"), ("dcr", "DEG_DCR"), ("rds_on", "DEG_RDS")):
        d = (buck.get("desvios") or {}).get(k) or {}
        z, rel = _f(d.get("z")), _f(d.get("rel_pct"))
        if z is not None and rel is not None and z > lim.get("deg_z_min", 3.0) and rel > lim.get("deg_rel_min_pct", 20.0):
            a.append({"codigo": cod, "nivel": "atencao", "msg": f"{rel:+.0f} % em relação ao nominal (z = {z:.1f})"})
    return a


def plano_manutencao(alarmes: list[dict], catalogo: dict) -> list[dict]:
    """Une alarmes e avisos sem repetir código e devolve cada um no formato único do catálogo, críticos primeiro."""
    ev, vistos, out = catalogo.get("eventos") or {}, set(), []
    for x in alarmes:
        cod = x.get("codigo") or "?"
        if cod in vistos:
            continue
        vistos.add(cod)
        c = ev.get(cod) or ev.get(cod.split("_")[0]) or {}
        out.append({"codigo": cod, "nivel": x.get("nivel") or c.get("nivel", "atencao"), "valor": x.get("msg"),
                    "o_que": c.get("o_que", x.get("msg")), "causa": c.get("causa", "—"),
                    "acao": c.get("acao", "consultar o registro de eventos e o roteiro do ensaio"),
                    "prazo": PRAZO.get(c.get("prazo"), c.get("prazo", "—")), "automatico": c.get("automatico", "nenhuma"),
                    "base": c.get("base", "—"), "no_catalogo": bool(c)})
    return sorted(out, key=lambda r: ORDEM_NIVEL.get(r["nivel"], 3))
