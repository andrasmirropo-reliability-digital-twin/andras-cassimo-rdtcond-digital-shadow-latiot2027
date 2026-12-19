#!/usr/bin/env python3
"""E09/E10 — análise da validação física mínima (Roteiro E09/E10 rev4, Seções 15 e 22–35).

Pipeline congelado antes dos dados de bancada (config/bench_e09_e10.yaml). Lê os brutos diários da ponte serial
(formato da Tabela 4 do roteiro), audita a aquisição, gera os derivados de 1 Hz e de 60 s e executa, sobre o
derivado de 1 Hz, o MESMO motor do gêmeo usado na campanha (scripts/14_rdt_cond.py via twin/motor_gemeo.py), com
os parâmetros congelados: modelo nominal em malha aberta (T_case do modelo), EKF, T_J inferida, HR e R_H.

  e09  comissionamento e baseline nominal: estatísticas da janela final com carga e critérios de liberação E09→E10.
  e09d degradação imposta (configuração ampliada): resistores conhecidos em série com L1 e com C1, um de cada vez; o
       mesmo motor recebe ⟨V_L⟩ (coluna vl_mv do bruto) e o ripple do osciloscópio (BANCADA_<data>.csv) e o salto
       estimado de DCR e ESR é comparado com o R_add nominal do resistor (critério fixado antes dos dados).
  e10  operação contínua: integridade, estabilidade elétrica, resposta térmica, gap simulação-real (MAE, RMSE, viés),
       EKF/NIS/covariâncias, T_J inferida, HR e R_H, comparação frio × quente, resumo diário, eventos e,
       se houver o CSV do gêmeo online, a comparação online × lote.

  auditoria  só a auditoria da aquisição (Procedimento de aquisição, Seções 21, 22 e 26), que deve preceder qualquer
       interpretação física: duração, amostras esperadas e recebidas, disponibilidade, gaps (Δt > 200 ms), maior gap,
       reinícios do ESP32, faixas de Vin, Iout, Tamb e Tcase, contagem de quality_flag != OK e distribuição de Δt.

Uso:
  python scripts/16_bench_analysis.py auditoria --ensaio-arquivos e09 --run 1
  python scripts/16_bench_analysis.py e09 --run 1
  python scripts/16_bench_analysis.py e10 --run 1 [--online data/experimental/twin/E10_LONG_R01_gemeo.csv]
  Verificação do pipeline com dados emulados (classe DS; saídas separadas, nunca misturadas com DE):
  python scripts/16_bench_analysis.py e10 --raw-dir <dir> --classe DS --tag VER_E10 --saida results/verificacao_bancada
  python scripts/16_bench_analysis.py e10fq --tag E10v2   (revisão v8: IC da diferença quente − frio por bootstrap de blocos)

Classe de evidência das saídas: DE com dados de bancada; T_J, HR e R_H continuam saídas de modelo.
"""
from __future__ import annotations
import argparse, csv, hashlib, io, json, math, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "twin"))
import motor_gemeo as mg                     # noqa: E402  (mesmo motor da plataforma e do E08)
from ponte_serial import tempo_continuo       # noqa: E402  (mesma base de tempo da ponte)

CFG = yaml.safe_load((ROOT / "config" / "bench_e09_e10.yaml").read_text(encoding="utf-8"))
CH = ["vin_v", "iin_a", "vout_v", "iout_a", "tcase_c", "tamb_c"]
# quality_flag: firmware 1.4.0 + ponte (Procedimento, Seção 12) e o formato anterior (ok/warning/invalid). Amostra
# válida = seis canais presentes e nenhum código que invalide o valor. STALE_TAMB não invalida: Tamb é multirate
# (1 Hz retido, Seção 3) e a idade fica em tamb_age_ms; SERIAL_GAP e ESP32_RESET marcam a amostra seguinte à perda.
FLAGS_INVALIDAM = {"invalid", "OUT_OF_RANGE", "TCASE_SENSOR_FAULT", "INA228_1_FAULT", "INA228_2_FAULT"}
FLAGS_OK = {"OK", "ok"}
PAL = {"blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a", "violet": "#4a3aa7", "yellow": "#eda100",
       "grid": "#e6e6e3", "muted": "#52514e", "ink": "#0b0b0b"}


# ======================================================================= leitura e auditoria (Seção 22)
def ler_brutos(arqs: list[Path]) -> pd.DataFrame:
    partes = []
    for p in arqs:
        txt = "".join(l for l in open(p, encoding="utf-8") if not l.startswith("#"))
        d = pd.read_csv(io.StringIO(txt), dtype={"note": str, "phase": str, "run_id": str, "quality_flag": str})
        d["arquivo"] = p.name; partes.append(d)
    df = pd.concat(partes, ignore_index=True)
    # host_time_iso: UTC com "Z" (ponte do Procedimento, 2026-11-11) ou horário local sem fuso (brutos anteriores);
    # tudo vai para o horário local do laboratório (config aquisicao.fuso), sem fuso, para as agregações por dia/hora
    s = df.host_time_iso.astype(str); z = s.str.endswith("Z")
    t = pd.to_datetime(s.str.rstrip("Z"), format="ISO8601")
    if z.any():
        t = t.astype("datetime64[ns]")
        t[z] = t[z].dt.tz_localize("UTC").dt.tz_convert(CFG["aquisicao"].get("fuso", "America/Sao_Paulo")).dt.tz_localize(None)
    df["host_time"] = t
    df["quality_flag"] = df.quality_flag.fillna("OK").astype(str)
    for c in CH + [c for c in ("vl_mv", "tamb_age_ms", "tcase_age_ms") if c in df]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    cal = CFG.get("calibracao") or {}                 # 2026-11-12: correção das correntes só na análise (brutos intocados)
    for c, k in (("iin_a", cal.get("k_iin")), ("iout_a", cal.get("k_iout"))):
        if k:
            df[f"{c}_bruto"] = df[c]; df[c] = df[c] * float(k)
    return df


def auditar(df: pd.DataFrame, hz: float) -> tuple[pd.DataFrame, dict]:
    n_lidas = len(df)
    dup = df.duplicated(subset=["host_time_iso", "esp32_ms", "sample_seq"])
    df = df[~dup].sort_values("host_time", kind="stable").reset_index(drop=True)
    reinicio = (df.esp32_ms.diff() < 0)
    seg = reinicio.cumsum()
    dseq = df.groupby(seg).sample_seq.diff()
    falt_seq = int((dseq[dseq > 1] - 1).sum())
    df["t_cont_s"] = np.array(tempo_continuo(df.esp32_ms)) / 1000.0
    df["t_host_s"] = (df.host_time - df.host_time.iloc[0]).dt.total_seconds()
    codigos = df.quality_flag.str.split(";")
    ok6 = df[CH].notna().all(axis=1) & ~codigos.apply(lambda f: bool(FLAGS_INVALIDAM.intersection(f)))
    dur = float(df.t_host_s.iloc[-1] - df.t_host_s.iloc[0]) if len(df) > 1 else 0.0
    n_esp = int(round(dur * hz)) + 1
    dt = df.t_host_s.diff().fillna(0)
    lac = {f">{s}s": {"n": int((dt > s).sum()), "duracao_total_s": round(float(dt[dt > s].sum()), 1)}
           for s in CFG["auditoria"]["lacunas_s"]}
    grandes = [{"inicio": df.host_time_iso.iloc[i - 1], "fim": df.host_time_iso.iloc[i], "duracao_s": round(float(dt.iloc[i]), 1)}
               for i in np.flatnonzero(dt.to_numpy() > 60)]
    # Seções 21, 22 e 26 do Procedimento: Δt entre quadros consecutivos (relógio do host, que inclui reinícios) e
    # jitter no relógio monotônico do ESP32 (esp32_ms, só dentro de um mesmo boot)
    gap_s = float(CFG["auditoria"].get("gap_s", 0.2))
    dt_ms = 1000 * dt.iloc[1:]
    dt_esp = df.esp32_ms.diff()[~reinicio].iloc[1:]
    n_receb = int(len(df))
    cont = pd.Series([c for f in codigos for c in f if c not in FLAGS_OK]).value_counts().to_dict() if len(df) else {}
    faixa = lambda c: [round(float(df[c].min()), 4), round(float(df[c].max()), 4)] if df[c].notna().any() else [None, None]  # noqa: E731
    proc = {"1_duracao_total_s": round(dur, 1), "2_amostras_esperadas": n_esp, "3_amostras_recebidas": n_receb,
            "4_disponibilidade_recebidas": round(n_receb / n_esp, 5) if n_esp else float("nan"),
            "5_gaps_maiores_que_s": gap_s, "5_n_gaps": int((dt > gap_s).sum()),
            "6_maior_gap_s": round(float(dt.max()), 3) if len(dt) else 0.0,
            "7_reinicios_esp32": int(reinicio.sum()),
            "8_faixa_vin_v": faixa("vin_v"), "9_faixa_iout_a": faixa("iout_a"), "10_faixa_tamb_c": faixa("tamb_c"),
            "11_faixa_tcase_c": faixa("tcase_c"),
            "12_registros_quality_flag_diferente_de_OK": int((~df.quality_flag.isin(FLAGS_OK)).sum()),
            "quality_flag_por_codigo": {str(k): int(v) for k, v in cont.items()},
            "dt_host_ms": {q: round(float(dt_ms.quantile(v)), 1) for q, v in (("p01", .01), ("p50", .5), ("p95", .95), ("p99", .99))} | {"max": round(float(dt_ms.max()), 1)} if len(dt_ms) else {},
            "dt_esp32_ms": {q: round(float(dt_esp.quantile(v)), 1) for q, v in (("p01", .01), ("p50", .5), ("p99", .99))} | {"max": float(dt_esp.max())} if len(dt_esp) else {},
            "fracao_dt_esp32_80_120_ms": round(float(dt_esp.between(80, 120).mean()), 5) if len(dt_esp) else float("nan"),
            "tamb_age_ms_p99": round(float(df.tamb_age_ms.quantile(.99)), 0) if "tamb_age_ms" in df and df.tamb_age_ms.notna().any() else None}
    aud = {"procedimento_secao26": proc,
           "amostras_lidas": n_lidas, "duplicatas": int(dup.sum()), "amostras_unicas": int(len(df)),
           "reinicializacoes_esp32": int(reinicio.sum()), "amostras_faltantes_por_sample_seq": falt_seq,
           "amostras_invalid": int((~ok6 & df[CH].notna().all(axis=1)).sum() + df[CH].isna().any(axis=1).sum()),
           "amostras_warning": int((ok6 & ~df.quality_flag.isin(FLAGS_OK)).sum()),
           "amostras_validas": int(ok6.sum()), "amostras_esperadas": n_esp,
           "A_data": round(float(ok6.sum()) / n_esp, 5) if n_esp else float("nan"),
           "duracao_relogio_h": round(dur / 3600, 3), "duracao_valida_h": round(float(ok6.sum()) / hz / 3600, 3),
           "lacunas": lac, "lacunas_maiores_60s": grandes}
    df["valida"] = ok6
    return df, aud


def derivados(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    v = df[df.valida].copy()
    v["seg"] = v.host_time.dt.floor("1s")
    # Seção 25: cada segundo leva a contagem de amostras e a indicação de falha em qualquer amostra dele (válida ou não)
    tudo = df.assign(seg=df.host_time.dt.floor("1s"), _f=~df.valida | ~df.quality_flag.isin(FLAGS_OK))
    falha_seg = tudo.groupby("seg")._f.any()
    agg = {c: "median" for c in CH + (["vl_mv"] if "vl_mv" in v else [])}
    agg.update({"phase": "first", "note": lambda s: " | ".join(x for x in s.dropna().astype(str) if x)})
    d1 = v.groupby("seg").agg(agg)
    d1["n_amostras"] = v.groupby("seg").size()
    d1["falha_no_segundo"] = falha_seg.reindex(d1.index).fillna(True).astype(bool)
    d1 = d1.reset_index().rename(columns={"seg": "host_time"})
    d1["t_s"] = (d1.host_time - d1.host_time.iloc[0]).dt.total_seconds()
    r = v.set_index("host_time")[CH].resample(f"{CFG['aquisicao']['janela_estatisticas_s']}s")
    d60 = pd.concat({"mean": r.mean(), "std": r.std(), "min": r.min(), "max": r.max(), "median": r.median(), "n": r.count()}, axis=1)
    d60.columns = [f"{c}_{s}" for s, c in d60.columns]
    return d1, d60.dropna(how="all").reset_index()


def correntes_atorch(d1: pd.DataFrame, bancada_dir: str | None = None) -> pd.DataFrame:
    """E10, análise v2 (2026-11-18, divergência E10_gate2a_gate3_analise_v1_2026_11_18): a deriva dos dois INA228 é comum e
    segue a temperatura. Iout passa a ser a corrente real do shunt nº2 = Atorch (BANCADA_<data>.csv, 1 Hz) + LED3
    ((Vout − VF)/R19); Iin é corrigido pela mesma razão do nº2: Iin_v2 = Iin_cal · Iout_ref / Iout_cal (mantém a relação
    entre os fatores k_iin e k_iout do OWON de 12/11). Brutos e análise v1 intocados; segundos sem Atorch ficam sem corrente."""
    arqs = sorted((ROOT / (bancada_dir or CFG["e09d"]["bancada_dir"])).glob("BANCADA_*.csv"))
    if not arqs:
        raise SystemExit("--correntes atorch: nenhum BANCADA_*.csv em --bancada-dir")
    b = pd.concat([pd.read_csv(p, usecols=["t_unix", "at_i", "at_carga"]) for p in arqs], ignore_index=True)
    b = b[pd.to_numeric(b.at_i, errors="coerce").notna()]
    b["seg"] = pd.to_datetime(b.t_unix.astype(float), unit="s", utc=True).dt.floor("1s")
    at = b.groupby("seg").at_i.median()
    dv = yaml.safe_load((ROOT / "twin" / "config_gemeo.yaml").read_text(encoding="utf-8"))["bancada"]["comparacoes"]["derivacoes"]
    r19, vf = float(dv["r19_ohm"]), float(dv["vf_led_v"])
    d1 = d1.copy()
    ht = d1.host_time if d1.host_time.dt.tz is not None else d1.host_time.dt.tz_localize(CFG["aquisicao"].get("fuso", "America/Sao_Paulo")).dt.tz_convert("UTC")
    a = at.reindex(ht.dt.floor("1s").to_numpy(), method="nearest", tolerance=pd.Timedelta("2s")).to_numpy()
    iref = a + (d1.vout_v - vf).clip(lower=0) / r19
    d1["iout_cal_v1_a"], d1["iin_cal_v1_a"] = d1.iout_a, d1.iin_a
    d1["iin_a"] = d1.iin_a * iref / d1.iout_a
    d1["iout_a"] = iref
    return d1


# ======================================================================= motor do gêmeo sobre o derivado de 1 Hz (Seções 26–31)
def motor(dt_s: float, sigma=None, ampliada=False):
    tw = yaml.safe_load((ROOT / "twin" / "config_gemeo.yaml").read_text(encoding="utf-8"))
    tw["motor"]["canais_ampliados"] = ampliada
    tw["motor"]["dt_padrao_s"] = dt_s; tw["motor"]["q_param"] = CFG["ekf"]["q_param"]
    tw["motor"]["hr_mc_amostras"] = CFG["ekf"]["hr_ic95_amostras"]
    if sigma is not None:
        tw["motor"]["sigma"] = sigma
    return mg.MotorGemeo(tw), tw


def executar_gemeo(d1: pd.DataFrame, run_id: str, ampliada=False) -> pd.DataFrame:
    m, _ = motor(CFG["ekf"]["dt_s"], ampliada=ampliada); m.reset(run_id)
    passo = CFG["ekf"]["hr_ic95_passo_s"]; prox = 0.0; linhas = []
    for r in d1.itertuples():
        u = {c: getattr(r, c) for c in CH}; u["tcase_diode_c"] = float("nan")
        for c in ("vl_mv", "ripple_vpp_v"):                      # configuração ampliada (só no E09-D)
            u[c] = getattr(r, c, float("nan"))
        o = m.processar(float(r.t_s), u, r.phase)
        if o is None:
            continue
        lo = hi = float("nan")
        if o.get("ligado") and r.t_s >= prox:
            lo, hi = m.hr_ic95(o); prox = r.t_s + passo
        linhas.append({k: o.get(k, float("nan")) for k in
                       ("t_s", "ligado", "tcase_ol_c", "tcase_est_c", "tcase_sd", "tj_est_c", "tj_sd", "rds_on_est_ohm",
                        "rds_sd", "dcr_est_ohm", "dcr_sd", "esr_est_ohm", "esr_sd", "k_theta_est", "k_theta_sd", "nis",
                        "p_pd", "hr", "r_h", "lambda_sys_h")} | {"hr_lo": lo, "hr_hi": hi})
    return d1.merge(pd.DataFrame(linhas), on="t_s", how="left")


def online_vs_lote(df: pd.DataFrame, online: Path, run_id: str, grade: Path | None = None) -> dict:
    """grade: cache da grade do estimador (E08_estimator_grid.npz) a usar no lote. O gêmeo do Raspberry usou no E10 a grade
    gerada para o indutor de 47 µH (E05-v1), que ficou em cache depois da troca para o par MGS (decisão
    online_lote_grade_v1_2026_11_19); com --grade results/v1_L47uH/data/simulated/processed/E08_estimator_grid.npz o lote
    reproduz o online. Sem --grade, o lote usa a grade do modelo congelado (E05-v2), a dos resultados da dissertação."""
    on = pd.read_csv(online)
    cache0 = mg.rdt.CACHE
    if grade is not None:
        mg.rdt.CACHE = Path(grade)
    try:
        m, _ = motor(0.1)
    finally:
        mg.rdt.CACHE = cache0
    m.reset(run_id); out = {}
    # o gêmeo online recebeu as correntes SEM os fatores k (2026-11-19): o lote usa as mesmas entradas (*_bruto),
    # para que a comparação teste determinismo e integração, e não a calibração
    for r in df.sort_values("t_cont_s").itertuples():
        u = {c: getattr(r, f"{c}_bruto", getattr(r, c)) for c in CH}; u["tcase_diode_c"] = float("nan")
        o = m.processar(float(r.t_cont_s), u, r.phase)
        if o is not None:
            out[round(float(r.t_cont_s), 3)] = (o.get("tj_est_c", np.nan), o.get("hr", np.nan), o.get("tcase_est_c", np.nan))
    on["k"] = on.t_s.round(3)
    lote = pd.DataFrame([(k, *v) for k, v in out.items()], columns=["k", "tj_lote", "hr_lote", "tcase_lote"])
    j = on.merge(lote, on="k")
    res = {"amostras_online": int(len(on)), "amostras_comparadas": int(len(j)), "entradas_lote": "correntes brutas (sem k), como no gêmeo online",
           "grade_estimador": str(grade) if grade is not None else "modelo congelado E05-v2 (padrão)",
           "grade_sha256": sha(Path(grade) if grade is not None else ROOT / cache0)}
    for a, b in (("tj_est_c", "tj_lote"), ("hr", "hr_lote"), ("tcase_est_c", "tcase_lote")):
        e = (j[a] - j[b]).dropna()
        res[a] = {"rmse": float(np.sqrt(np.mean(e ** 2))) if len(e) else float("nan"),
                  "max_abs": float(e.abs().max()) if len(e) else float("nan")}
    return res


# ======================================================================= estatísticas
def resumo(s: pd.Series) -> dict:
    s = s.dropna()
    if not len(s):
        return {}
    return {"media": float(s.mean()), "dp": float(s.std()), "mediana": float(s.median()), "min": float(s.min()),
            "p05": float(s.quantile(0.05)), "p95": float(s.quantile(0.95)), "max": float(s.max())}


def mascara_estavel(d: pd.DataFrame) -> pd.Series:
    mk = CFG["mascara_eletrica"]
    lr = d.phase.eq(CFG["e10"]["fase_analise"]) & d.ligado.eq(1)
    t_on = d.loc[lr, "t_s"].min() if lr.any() else 0.0
    lr &= d.t_s >= t_on + 60 * CFG["e10"]["descartar_inicio_min"]          # exclui o transitório térmico inicial
    mv, mi = d.loc[lr, "vin_v"].median(), d.loc[lr, "iout_a"].median()
    return lr & ((d.vin_v / mv - 1).abs() <= mk["vin_tol_rel"]) & ((d.iout_a / mi - 1).abs() <= mk["iout_tol_rel"])


def analise_e10(d: pd.DataFrame) -> dict:
    d["pin_w"] = d.vin_v * d.iin_a; d["pout_w"] = d.vout_v * d.iout_a; d["eta"] = d.pout_w / d.pin_w
    d["dtcase_c"] = d.tcase_c - d.tamb_c; d["e_t"] = d.tcase_c - d.tcase_ol_c
    d["tj_menos_tcase"] = d.tj_est_c - d.tcase_c; d["dia"] = d.host_time.dt.date.astype(str)
    st = mascara_estavel(d); d["estavel"] = st; e = d.loc[st]
    res = {"amostras_1hz": int(len(d)), "amostras_1hz_estaveis": int(st.sum()),
           "fracao_estavel": round(float(st.sum()) / max(int(d.phase.eq(CFG['e10']['fase_analise']).sum()), 1), 4)}
    res["eletrica_global"] = {c: resumo(e[c]) for c in ("vin_v", "vout_v", "iin_a", "iout_a", "pin_w", "pout_w", "eta")}
    res["termica_global"] = {c: resumo(e[c]) for c in ("tamb_c", "tcase_c", "dtcase_c")}
    err = e.e_t.dropna()
    res["simulacao_real"] = {"N": int(len(err)), "MAE_T_c": float(err.abs().mean()), "RMSE_T_c": float(np.sqrt((err ** 2).mean())),
                             "Bias_T_c_modelo_menos_medido": float((-err).mean()),
                             "nota": "Bias_T = média(T_case,modelo − T_case,med) (Eq. 11 do roteiro); e_T = T_case,med − T_case,modelo"}
    bins = np.arange(np.floor(e.tamb_c.min() * 2) / 2, np.ceil(e.tamb_c.max() * 2) / 2 + 0.5, 0.5)
    if len(bins) > 1:
        g = e.groupby(pd.cut(e.tamb_c, bins), observed=True).e_t
        res["erro_por_tamb"] = [{"tamb_c": float(k.mid), "n": int(v.count()), "e_t_medio_c": float(v.mean())} for k, v in g if v.count()]
        x = e[["tamb_c", "e_t"]].dropna()
        res["inclinacao_e_t_por_tamb_c_por_c"] = float(np.polyfit(x.tamb_c, x.e_t, 1)[0]) if len(x) > 10 else float("nan")
    fq = CFG["frio_quente"]; q25, q75 = e.tamb_c.quantile(fq["q_frio"]), e.tamb_c.quantile(fq["q_quente"])
    fr, qu = e[e.tamb_c <= q25], e[e.tamb_c >= q75]
    def lin(f):
        return {"tamb_c": f.tamb_c.median(), "vin_v": f.vin_v.median(), "iout_a": f.iout_a.median(), "tcase_c": f.tcase_c.median(),
                "dtcase_c": f.dtcase_c.median(), "tj_est_c": f.tj_est_c.median(), "hr": f.hr.median(),
                "largura_ic_hr": (f.hr_hi - f.hr_lo).median(), "nis_mediano": f.nis.median(), "n": len(f)}
    a, b = lin(fr), lin(qu)
    res["frio_quente"] = {"Q25_tamb_c": float(q25), "Q75_tamb_c": float(q75), "frio": {k: float(v) for k, v in a.items()},
                          "quente": {k: float(v) for k, v in b.items()},
                          "diferenca_quente_menos_frio": {k: float(b[k] - a[k]) for k in a if k != "n"}}
    nis = e.nis.dropna()
    res["nis"] = {"mediana": float(nis.median()), "p90": float(nis.quantile(0.9)), "p95": float(nis.quantile(0.95)),
                  "p99": float(nis.quantile(0.99)), "corr_spearman_nis_tamb": float(e[["nis", "tamb_c"]].corr("spearman").iloc[0, 1]),
                  "fracao_minutos_nis_acima_p99": float((e.groupby(e.host_time.dt.floor("60s")).nis.median() > nis.quantile(0.99)).mean())}
    res["covariancias"] = {c: {"primeiro_dia": float(e[e.dia == e.dia.min()][c].median()),
                               "ultimo_dia": float(e[e.dia == e.dia.max()][c].median()),
                               "todas_finitas": bool(np.isfinite(e[c]).all())} for c in ("tcase_sd", "tj_sd", "k_theta_sd", "rds_sd", "dcr_sd", "esr_sd")}
    res["covariancias"]["fracao_P_simetrica_pd"] = float(e.p_pd.mean())
    res["tj_inferida"] = {"tj_menos_tcase": resumo(e.tj_menos_tcase), "largura_ic95_c": resumo(2 * 1.96 * e.tj_sd),
                          "nota": "T_J é variável inferida; não há erro experimental de T_J (Roteiro, Seção 30)"}
    res["hr"] = resumo(e.hr); res["r_h"] = resumo(e.r_h); res["largura_ic_hr"] = resumo(e.hr_hi - e.hr_lo)
    dias = []
    for dia, f in d.groupby("dia"):
        fe = f[f.estavel]
        dias.append({"dia": dia, "horas_1hz": round(len(f) / 3600, 2), "horas_estaveis": round(len(fe) / 3600, 2),
                     "tamb_min": fe.tamb_c.min(), "tamb_max": fe.tamb_c.max(), "tcase_max": f.tcase_c.max(),
                     "dtcase_mediana": fe.dtcase_c.median(), "e_t_media": fe.e_t.mean(), "tj_mediana": fe.tj_est_c.median(),
                     "hr_mediana": fe.hr.median(), "nis_mediano": fe.nis.median()})
    res["diario"] = [{k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in x.items()} for x in dias]
    res["tcase_max_global_c"] = float(d.tcase_c.max())
    return res


def bootstrap_frio_quente(d: pd.DataFrame, blocos_h=(1, 3, 6, 12), B: int = 2000, semente: int = 20261120) -> dict:
    """E10, revisão v8 (20/11/2026): intervalo da DIFERENÇA quente − frio por bootstrap de blocos móveis.
    Usa a mesma condição estável e os mesmos limiares (Q25 e Q75 de T_amb) de analise_e10. A série estável de 1 Hz é
    cortada em blocos contíguos de duração fixa; cada réplica sorteia blocos com reposição até cobrir a série,
    reclassifica cada segundo como frio/quente pelos limiares fixos e recalcula a diferença das medianas. O intervalo
    representa a variabilidade temporal da estimativa central (autocorrelação incluída pelos blocos); NÃO inclui a
    incerteza de modelo do HR (parâmetros PoF e covariância do EKF), que é comum aos dois períodos."""
    d = d.copy(); d["host_time"] = pd.to_datetime(d.host_time)
    st = mascara_estavel(d); e = d.loc[st, ["host_time", "tamb_c", "tcase_c", "tj_est_c", "hr"]].dropna().reset_index(drop=True)
    fq = CFG["frio_quente"]; q25, q75 = e.tamb_c.quantile(fq["q_frio"]), e.tamb_c.quantile(fq["q_quente"])
    vars_ = ["tamb_c", "tcase_c", "tj_est_c", "hr"]
    X = e[vars_].to_numpy(float); fr = (e.tamb_c <= q25).to_numpy(); qu = (e.tamb_c >= q75).to_numpy()
    def dif(idx):
        f, q = fr[idx], qu[idx]
        if f.sum() < 60 or q.sum() < 60:
            return np.full(len(vars_), np.nan)
        return np.median(X[idx][q], axis=0) - np.median(X[idx][f], axis=0)
    obs = dif(np.arange(len(e)))
    rng = np.random.default_rng(semente); out = {}
    t = (e.host_time - e.host_time.iloc[0]).dt.total_seconds().to_numpy()
    for bh in blocos_h:
        ids = (t // (3600 * bh)).astype(int); blocos = [np.flatnonzero(ids == k) for k in np.unique(ids)]
        nb = len(blocos); reps = []
        for _ in range(B):
            esc = rng.integers(0, nb, nb); reps.append(dif(np.concatenate([blocos[k] for k in esc])))
        R = np.array(reps); R = R[~np.isnan(R).any(axis=1)]
        out[f"blocos_{bh}h"] = {"n_blocos": nb, "replicas_validas": int(len(R)),
                                **{v: {"dif_observada": float(obs[i]), "ic95": [float(np.percentile(R[:, i], 2.5)), float(np.percentile(R[:, i], 97.5))],
                                       "fracao_replicas_dif_positiva": float(np.mean(R[:, i] > 0))} for i, v in enumerate(vars_)}}
    return {"gerado_em": datetime.now(timezone.utc).isoformat(), "metodo": "bootstrap de blocos móveis (blocos contíguos, com reposição)",
            "estatistica": "mediana(quente) − mediana(frio), limiares fixos Q25/Q75 de T_amb na condição estável",
            "Q25_tamb_c": float(q25), "Q75_tamb_c": float(q75), "n_estavel_1hz": int(len(e)), "n_frio": int(fr.sum()), "n_quente": int(qu.sum()),
            "B": B, "semente": semente, "resultado": out,
            "nota": "variabilidade temporal da estimativa central; a incerteza de modelo do HR não está incluída"}


def analise_e09(d: pd.DataFrame, aud: dict) -> dict:
    c9, dut = CFG["e09"], CFG["dut"]
    on = d[d.ligado == 1]
    jan = on[on.t_s >= on.t_s.max() - 60 * c9["janela_baseline_min"]] if len(on) else on
    esper = jan.vout_v / dut["rload_ohm"]
    incl = float(np.polyfit(jan.t_s / 60, jan.tcase_c, 1)[0]) if len(jan) > 10 else float("nan")
    e_t = (jan.tcase_c - jan.tcase_ol_c).dropna()
    base = {c: resumo(jan[c]) for c in CH}
    crit = {"fonte_nao_limita": bool(d.iin_a.max() < c9["fonte_limite_frac"] * dut["limite_corrente_a"]),
            "vout_estavel": bool(jan.vout_v.std() / jan.vout_v.mean() <= c9["vout_cv_max"]),
            "iout_compativel_228ohm": bool(((jan.iout_a - esper).abs() / esper).median() <= c9["iout_tol_rel"]),
            "tcase_tende_a_estabilizar": bool(abs(incl) <= c9["tcase_inclinacao_max_c_min"]),
            "tamb_plausivel": bool(c9["tamb_plausivel_c"][0] <= jan.tamb_c.median() <= c9["tamb_plausivel_c"][1]),
            "nenhum_sensor_perde_leitura": aud["amostras_invalid"] == 0,
            "sample_seq_audita_lacunas": True,
            "pipeline_sem_divergencia": bool(np.isfinite(on[["tj_est_c", "hr", "tcase_est_c"]]).all().all() and on.p_pd.eq(1).all()),
            "tcase_abaixo_do_aborto": bool(d.tcase_c.max() < CFG["seguranca"]["tcase_aborto_c"])}
    return {"baseline_janela_final": base, "pin_w": float((jan.vin_v * jan.iin_a).median()),
            "pout_w": float((jan.vout_v * jan.iout_a).median()), "perda_w": float((jan.vin_v * jan.iin_a - jan.vout_v * jan.iout_a).median()),
            "inclinacao_tcase_c_por_min": incl,
            "tcase_modelo_menos_medido_c": float((-e_t).mean()) if len(e_t) else float("nan"),
            "criterios_liberacao": crit, "liberado_para_E10": bool(all(crit.values())),
            "nota": "fsw, duty, DCM e ripple são verificados no osciloscópio (capturas registradas na planilha de bancada)"}


def ripple_bancada(d1: pd.DataFrame, bancada_dir: str | None = None) -> pd.DataFrame:
    """Ripple do osciloscópio (BANCADA_<data>.csv, ~1 medida a cada 2 s) associado ao segundo seguinte do derivado de 1 Hz;
    cada medida entra uma única vez no EKF, como no gêmeo em tempo real."""
    d1 = d1.copy(); d1["ripple_vpp_v"] = float("nan")
    arqs = sorted((ROOT / (bancada_dir or CFG["e09d"]["bancada_dir"])).glob("BANCADA_*.csv"))
    if not arqs:
        return d1
    b = pd.concat([pd.read_csv(p) for p in arqs], ignore_index=True)
    b = b[pd.to_numeric(b.get("osc_ripple_vpp_v"), errors="coerce") > 0]
    b = b.drop_duplicates(subset=["osc_ripple_vpp_v"])            # o painel repete a última leitura a 1 Hz
    t = pd.to_datetime(b.t_unix.astype(float), unit="s").dt.tz_localize("UTC").dt.tz_convert(None)
    ht = d1.host_time.dt.tz_localize(None) if d1.host_time.dt.tz is not None else d1.host_time
    idx = np.searchsorted(ht.to_numpy(), t.to_numpy())
    for i, v in zip(idx, b.osc_ripple_vpp_v.astype(float)):
        if 0 <= i < len(d1):
            d1.iloc[i, d1.columns.get_loc("ripple_vpp_v")] = v
    return d1


def analise_e09d(d: pd.DataFrame) -> dict:
    """Degraus de degradação imposta: cada nota "E09D ..." abre um degrau; estatísticas na janela final com o conversor
    ligado. O salto estimado é comparado com o R_add conhecido; ⟨V_L⟩/I_out dá a estimativa direta (Eq. dcr_mq)."""
    c = CFG["e09d"]; marc = c["marcador"]
    nota = d.note.fillna("").astype(str)
    ini = [(i, n[n.index(marc):].split("|")[0].strip()) for i, n in zip(d.index, nota) if marc in n]
    degraus = []
    for k, (i, rot) in enumerate(ini):
        fim = ini[k + 1][0] if k + 1 < len(ini) else d.index[-1] + 1
        seg = d.loc[i:fim - 1]; on = seg[seg.ligado == 1]
        jan = on[on.t_s >= on.t_s.max() - 60 * c["janela_final_min"]] if len(on) else on
        par = rot.split()
        tipo = par[1] if len(par) > 1 else "?"; radd = float(par[2]) if len(par) > 2 else 0.0
        degraus.append({"rotulo": rot, "tipo": tipo, "r_add_ohm": radd, "n_janela": int(len(jan)),
                        "dcr_est_ohm": float(jan.dcr_est_ohm.median()) if len(jan) else float("nan"),
                        "dcr_sd": float(jan.dcr_sd.median()) if len(jan) else float("nan"),
                        "esr_est_ohm": float(jan.esr_est_ohm.median()) if len(jan) else float("nan"),
                        "esr_sd": float(jan.esr_sd.median()) if len(jan) else float("nan"),
                        "rds_est_ohm": float(jan.rds_on_est_ohm.median()) if len(jan) else float("nan"),
                        "dcr_direta_vl_iout_ohm": float((jan.vl_mv / 1000 / jan.iout_a).median()) if "vl_mv" in jan and len(jan) else float("nan"),
                        "ripple_mediano_v": float(jan.ripple_vpp_v.median()) if "ripple_vpp_v" in jan and len(jan) else float("nan")})
    base = next((g for g in degraus if g["tipo"] == "BASE"), None)
    for g in degraus:
        if base is None or g is base:
            continue
        est = {"DCR": "dcr_est_ohm", "ESR": "esr_est_ohm"}.get(g["tipo"])
        if est:
            salto = g[est] - base[est]; g["salto_estimado_ohm"] = salto
            g["erro_rel_salto"] = (salto - g["r_add_ohm"]) / g["r_add_ohm"] if g["r_add_ohm"] else float("nan")
            g["aprovado"] = bool(abs(g["erro_rel_salto"]) <= c["criterio_salto_rel"])
            outro = "esr_est_ohm" if est == "dcr_est_ohm" else "dcr_est_ohm"
            g["vazamento_para_outro_estado_ohm"] = g[outro] - base[outro]
    on = d[d.ligado == 1]
    D = mg.rdt.load_th()["D_eff"]; vin, vout = float(on.vin_v.median()), float(on.vout_v.median())
    d2 = min(D * (vin - vout) / vout, 1 - D)
    p_rc = (D * (vin - vout) ** 2 + d2 * vout ** 2) / c["rf_total_ohm"]          # V_L,rms² / (RF1 + RF2), DCM
    return {"degraus": degraus, "perda_filtro_rc_w": p_rc,
            "perda_filtro_rc_frac": p_rc / float((on.vin_v * on.iin_a - on.vout_v * on.iout_a).median()),
            "dcr0_medida_ohm": c["dcr0_medida_ohm"], "esr0_medida_ohm": c["esr0_medida_ohm"],
            "criterio_salto_rel": c["criterio_salto_rel"],
            # referência do baseline: medida se houver, senão catálogo (decisão ref_DCR0_ESR0_catalogo_2026_11_07);
            # o critério de aprovação usa só saltos em relação ao BASE e não depende desta referência
            "base_vs_referencia": None if base is None else {
                "fonte_dcr0": "medida" if c["dcr0_medida_ohm"] else "catalogo",
                "fonte_esr0": "medida" if c["esr0_medida_ohm"] else "catalogo",
                "dcr_est_menos_ref_ohm": base["dcr_est_ohm"] - (c["dcr0_medida_ohm"] or c["dcr0_catalogo_ohm"]),
                "esr_est_menos_ref_ohm": base["esr_est_ohm"] - (c["esr0_medida_ohm"] or c["esr0_catalogo_ohm"])}}


def rampa_formas(formas: list[Path], event_log: Path, cfg: dict | None = None) -> dict:
    """ESR pela inclinação da rampa de subida de V_out (CH1, AC) nas capturas do Hantek (FORMAS_<data>.jsonl).
    Em cada captura: média móvel de 11 pontos, mínimo→máximo em cada período de 10 µs, reta nos 20–80 % da subida;
    a inclinação da captura é a mediana dos períodos. Durante t_on, d(V_out)/dt = ESR·di_L/dt + termo capacitivo, com
    di_L/dt = (V_in − V_out)/L; o salto de inclinação entre degraus dividido por di_L/dt dá o salto de ESR
    (decisão E09D_ESR_rampa_2026_11_19). Janelas: notas "E09D ..." do event_log; descarta o primeiro minuto e as capturas com
    V_pp(CH1) ≤ 30 mV (conversor desligado)."""
    c = cfg or CFG["e09d"]; marc = c["marcador"]
    ev = pd.read_csv(event_log)
    ev = ev[(ev.iloc[:, 2] == "NOTA_OPERADOR") & ev.iloc[:, 3].astype(str).str.startswith(marc)].copy()
    ev["t"] = pd.to_datetime(ev.iloc[:, 0], utc=True).map(lambda z: z.timestamp())
    caps = []
    for f in formas:
        for ln in open(f, encoding="utf-8"):
            r = json.loads(ln); s1 = next((z for z in r.get("series", []) if z.get("canal") == "CH1"), None)
            if not s1 or len(s1.get("t_us", [])) < 50:
                continue
            x = np.asarray(s1["t_us"], float); y = np.asarray(s1.get("v", s1.get("y", [])), float)
            if len(y) != len(x):
                continue
            ys = np.convolve(y, np.ones(11) / 11, mode="same"); dt = (x[-1] - x[0]) / (len(x) - 1); per = int(round(10 / dt))
            sl = []
            for i0 in range(0, len(x) - per + 1, per // 2):
                im = i0 + int(np.argmin(ys[i0:i0 + per])); iM = im + int(np.argmax(ys[im:min(im + per, len(x))]))
                A = ys[iM] - ys[im]
                if iM - im < 5 or A < 0.003:
                    continue
                k = (ys[im:iM + 1] >= ys[im] + 0.2 * A) & (ys[im:iM + 1] <= ys[im] + 0.8 * A)
                if k.sum() >= 4:
                    sl.append(1000 * np.polyfit(x[im:iM + 1][k], ys[im:iM + 1][k], 1)[0])
            if sl:
                caps.append({"t": r["t_unix"], "run": r.get("run"), "mv_us": float(np.median(sl)),
                             "ch1_vdiv": ((r.get("meta") or {}).get("vdiv") or {}).get("1"), "ch1_vpp": float(np.ptp(y))})
    cp = pd.DataFrame(caps)
    notas = ev.sort_values("t").reset_index(drop=True); out = []
    for k, n in notas.iterrows():
        rot = str(n.iloc[3]); t0 = n.t + 60; t1 = notas.t[k + 1] if k + 1 < len(notas) else t0 + 3600
        if "concluid" in rot or "invalid" in rot:
            continue
        w = cp[(cp.t >= t0) & (cp.t < t1) & (cp.ch1_vpp > 0.03)].mv_us.sort_values()
        if len(w) < 10:
            continue
        tr = w.iloc[int(len(w) * .1):int(np.ceil(len(w) * .9))]
        out.append({"run": n.iloc[1], "rotulo": rot, "inicio_utc": str(n.iloc[0]), "n": int(len(w)), "mediana": float(w.median()),
                    "media_aparada": float(tr.mean()), "ep": float(tr.std(ddof=1) / np.sqrt(len(tr))),
                    "ch1_vdiv": float(cp[(cp.t >= t0) & (cp.t < t1)].ch1_vdiv.median())})
    return {"di_dt_a_us": None, "degraus": out, "n_capturas": int(len(cp))}


# ======================================================================= tabelas e figuras
def fmt(v, n=2):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "--"
    return f"{v:.{n}f}".replace(".", "{,}")


def tabela(path: Path, legenda: str, rotulo: str, cab: list[str], linhas: list[list[str]], fonte: str, cols: str | None = None):
    cols = cols or "|" + "|".join(["l"] + ["c"] * (len(cab) - 1)) + "|"
    t = [r"\begin{table}[H]", r"\centering", rf"\caption{{{legenda}}}", rf"\label{{{rotulo}}}", r"\small",
         r"\renewcommand{\arraystretch}{1.15}", rf"\begin{{tabular}}{{{cols}}}", r"\hline",
         " & ".join(rf"\textbf{{{c}}}" for c in cab) + r" \\ \hline"]
    t += [" & ".join(l) + r" \\ \hline" for l in linhas]
    t += [r"\end{tabular}", r"\vspace{0.3em}", rf"{{\footnotesize Fonte: {fonte}\par}}", r"\end{table}"]
    path.write_text("\n".join(t) + "\n", encoding="utf-8")


def _style():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                         "legend.fontsize": 7.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.edgecolor": "#8a8984",
                         "axes.linewidth": 0.6, "axes.grid": True, "grid.color": PAL["grid"], "grid.linewidth": 0.6,
                         "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.2,
                         "savefig.dpi": 200, "savefig.bbox": "tight", "figure.facecolor": "white"})
    return plt


def figuras_e10(d: pd.DataFrame, d60: pd.DataFrame, res: dict, tag: str, figs: Path, classe: str):
    plt = _style(); h = (d.host_time - d.host_time.iloc[0]).dt.total_seconds() / 3600; e = d.estavel
    m = d.set_index("host_time").resample("60s").median(numeric_only=True); hm = (m.index - d.host_time.iloc[0]).total_seconds() / 3600
    lig = d.set_index("host_time").ligado.resample("60s").min().reindex(m.index).fillna(0).to_numpy() == 1
    sub = f"classe {classe}; T_J, HR e R_H são saídas de modelo"
    def salva(fig, nome):
        fig.savefig(figs / f"{tag}_{nome}.png"); plt.close(fig)
    fig, ax = plt.subplots(3, 1, figsize=(7.2, 4.6), sharex=True)
    for a, c, lb, cor in zip(ax, ("vin_v", "vout_v", "iout_a"), ("$V_{in}$ [V]", "$V_{out}$ [V]", "$I_{out}$ [A]"), (PAL["blue"], PAL["violet"], PAL["orange"])):
        a.plot(hm[lig], m[c][lig], color=cor, lw=0.9); a.set_ylabel(lb)
    ax[-1].set_xlabel("tempo de ensaio [h]"); ax[0].set_title(f"Grandezas elétricas no E10 com o conversor ligado (medianas de 60 s; {sub})"); salva(fig, "eletrica")
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    ax.plot(hm, m.tcase_c, color=PAL["orange"], label="$T_{case}$ medida"); ax.plot(hm, m.tamb_c, color=PAL["blue"], label="$T_{amb}$ medida")
    ax.set_xlabel("tempo de ensaio [h]"); ax.set_ylabel("temperatura [°C]"); ax.legend(frameon=False); salva(fig, "temperaturas")
    fig, ax = plt.subplots(figsize=(7.2, 2.4))
    ax.plot(hm, m.dtcase_c, color=PAL["violet"]); ax.set_xlabel("tempo de ensaio [h]"); ax.set_ylabel(r"$\Delta T_{case}$ [°C]"); salva(fig, "delta_tcase")
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    ax.plot(hm, m.tcase_c, color=PAL["ink"], lw=1.0, label="medida"); ax.plot(hm, m.tcase_ol_c, color=PAL["orange"], ls="--", label="modelo congelado (malha aberta)")
    ax.set_xlabel("tempo de ensaio [h]"); ax.set_ylabel("$T_{case}$ [°C]"); ax.legend(frameon=False); salva(fig, "tcase_modelo")
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [2, 1]})
    ax[0].plot(hm, m.e_t, color=PAL["violet"], lw=0.9); ax[0].axhline(0, color=PAL["muted"], lw=0.6)
    ax[0].set_xlabel("tempo de ensaio [h]"); ax[0].set_ylabel("$e_T$ = medida − modelo [°C]")
    eb = pd.DataFrame(res["simulacao_real"].get("_bins", res.get("erro_por_tamb", [])))
    if len(eb):
        ax[1].plot(eb.tamb_c, eb.e_t_medio_c, "o-", color=PAL["violet"], ms=3)
    ax[1].axhline(0, color=PAL["muted"], lw=0.6); ax[1].set_xlabel("$T_{amb}$ [°C]"); ax[1].set_ylabel("$e_T$ médio [°C]")
    fig.tight_layout(); salva(fig, "residuo_termico")
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    x = d[e]; ax.hexbin(x.tamb_c, x.tcase_c, gridsize=40, cmap="Blues", mincnt=1, linewidths=0)
    ax.set_xlabel("$T_{amb}$ [°C]"); ax.set_ylabel("$T_{case}$ [°C]"); salva(fig, "tcase_vs_tamb")
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    ax.fill_between(hm, m.tj_est_c - 1.96 * m.tj_sd, m.tj_est_c + 1.96 * m.tj_sd, color=PAL["orange"], alpha=0.25, lw=0, label="IC95 aproximado")
    ax.plot(hm, m.tj_est_c, color=PAL["orange"], label="$T_J$ inferida"); ax.plot(hm, m.tcase_c, color=PAL["ink"], lw=0.8, label="$T_{case}$ medida")
    ax.set_xlabel("tempo de ensaio [h]"); ax.set_ylabel("[°C]"); ax.legend(frameon=False, ncol=3); salva(fig, "tj_inferida")
    k = d.dropna(subset=["hr_lo"]); hk = (k.host_time - d.host_time.iloc[0]).dt.total_seconds() / 3600
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    ax.fill_between(hk, k.hr_lo, k.hr_hi, color=PAL["blue"], alpha=0.2, lw=0, label="IC95 aproximado")
    ax.plot(hm, m.hr, color=PAL["blue"], label="HR (saída de modelo)"); ax.set_xlabel("tempo de ensaio [h]"); ax.set_ylabel("HR"); ax.legend(frameon=False); salva(fig, "hr")
    fig, ax = plt.subplots(figsize=(7.2, 2.4))
    g = d.set_index("host_time").nis.resample("10min"); q50, q90 = g.median(), g.quantile(0.9)
    hq = (q50.index - d.host_time.iloc[0]).total_seconds() / 3600
    ax.plot(hq, q50, color=PAL["violet"], label="mediana (10 min)"); ax.plot(hq, q90, color=PAL["violet"], lw=0.7, ls=":", label="percentil 90")
    ax.set_yscale("log"); ax.set_xlabel("tempo de ensaio [h]"); ax.set_ylabel("NIS"); ax.legend(frameon=False); salva(fig, "nis")
    fq = res["frio_quente"]; nomes = ["tamb_c", "tcase_c", "dtcase_c", "tj_est_c", "hr"]
    rot = ["$T_{amb}$", "$T_{case}$", r"$\Delta T_{case}$", "$T_J$ inf.", "HR"]
    fig, ax = plt.subplots(1, len(nomes), figsize=(7.2, 2.2))
    for a, n, r in zip(ax, nomes, rot):
        a.bar([0, 1], [fq["frio"][n], fq["quente"][n]], color=[PAL["blue"], PAL["orange"]], width=0.6)
        a.set_xticks([0, 1], ["frio", "quente"]); a.set_title(r); a.grid(axis="x", visible=False)
        lo = min(fq["frio"][n], fq["quente"][n]); hi = max(fq["frio"][n], fq["quente"][n]); a.set_ylim(lo - 0.15 * (hi - lo + 1e-9) - 0.02 * abs(hi), hi + 0.1 * (hi - lo + 1e-9) + 0.02 * abs(hi))
    fig.tight_layout(); salva(fig, "frio_quente")


def figura_disponibilidade(df: pd.DataFrame, tag: str, figs: Path, hz: float):
    plt = _style()
    s = df.set_index("host_time").valida.resample("10min").sum() / (hz * 600)
    t = s.index; dia = (t.normalize() - t[0].normalize()).days; hora = t.hour + t.minute / 60
    M = np.full((dia.max() + 1, 144), np.nan)
    for d_, h_, v in zip(dia, hora, s.to_numpy()):
        M[d_, int(h_ * 6)] = v
    fig, ax = plt.subplots(figsize=(7.2, 0.5 + 0.35 * M.shape[0]))
    im = ax.imshow(M, aspect="auto", cmap="Greens", vmin=0, vmax=1, extent=[0, 24, M.shape[0] - 0.5, -0.5], interpolation="nearest")
    ax.set_yticks(range(M.shape[0]), [f"dia {k + 1}" for k in range(M.shape[0])]); ax.set_xlabel("hora do dia"); ax.grid(False)
    fig.colorbar(im, ax=ax, label="disponibilidade em 10 min", fraction=0.03); fig.savefig(figs / f"{tag}_disponibilidade.png"); plt.close(fig)


# ======================================================================= main
def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ensaio", choices=["auditoria", "e09", "e09d", "e10", "e10fq"]); ap.add_argument("--run", type=int, default=1)
    ap.add_argument("--ensaio-arquivos", choices=["e09", "e09d", "e10"], default="e09", help="auditoria: de qual ensaio são os brutos")
    ap.add_argument("--raw-dir", default=CFG["arquivos"]["dir_raw"]); ap.add_argument("--online")
    ap.add_argument("--grade", default=None, help="e10 --online: cache da grade do estimador usada no lote (ver online_vs_lote)")
    ap.add_argument("--classe", default="DE", choices=["DE", "DS"]); ap.add_argument("--tag")
    ap.add_argument("--saida", default="results", help="raiz das saídas (logs, tables, figures)")
    ap.add_argument("--bancada-dir", default=None, help="e09d: pasta dos BANCADA_<data>.csv (padrão: config)")
    ap.add_argument("--correntes", choices=["fixos", "atorch"], default="fixos",
                    help="e10: fixos = k_iin/k_iout da config (v1); atorch = Iout pela Atorch + LED3 e Iin corrigido pela razão do INA nº2 (v2)")
    a = ap.parse_args(argv)
    tag = a.tag or a.ensaio.upper()
    if a.ensaio == "e10fq":                              # revisão v8: só a série de 1 Hz já processada (não relê o bruto)
        tag = a.tag or "E10v2"; proc = ROOT / "data/experimental/processed"
        f1 = proc / f"{tag}_run{a.run:02d}_1hz.csv.gz"
        res = bootstrap_frio_quente(pd.read_csv(f1, low_memory=False)); res["entrada"] = {str(f1.relative_to(ROOT)): sha(f1)}
        logs = ROOT / a.saida / "logs" / "E10_analise_v2"; logs.mkdir(parents=True, exist_ok=True)
        (logs / f"{tag}_frio_quente_bootstrap.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(res["resultado"], indent=1, ensure_ascii=False)); return
    ens = a.ensaio_arquivos if a.ensaio == "auditoria" else a.ensaio
    padrao = (CFG["e09d"]["padrao"] if ens == "e09d" else CFG["arquivos"][f"padrao_{ens}"]).format(run=a.run)
    arqs = sorted((ROOT / a.raw_dir).glob(padrao))
    if not arqs:
        raise SystemExit(f"nenhum bruto {padrao} em {a.raw_dir}")
    out = ROOT / a.saida; logs, tabs, figs = out / "logs", out / "tables", out / "figures"
    proc = ROOT / ("data/experimental/processed" if a.classe == "DE" else f"{a.saida}/processed")
    for p in (logs, tabs, figs, proc):
        p.mkdir(parents=True, exist_ok=True)
    hz = float(CFG["aquisicao"]["taxa_hz"])
    df = ler_brutos(arqs); run_id = str(df.run_id.iloc[0])
    df, aud = auditar(df, hz)
    if a.ensaio == "auditoria":                         # Seção 26: antes de qualquer interpretação física
        ev = ROOT / a.raw_dir / "event_log.csv"
        eventos = pd.read_csv(ev).query("run_id == @run_id").to_dict("records") if ev.exists() else []
        rel = {"gerado_em": datetime.now(timezone.utc).isoformat(), "run_id": run_id, "classe": a.classe,
               "brutos": {p.name: sha(p) for p in arqs}, "auditoria": aud, "eventos_event_log": eventos}
        (logs / f"{tag}_run{a.run:02d}_auditoria.json").write_text(json.dumps(rel, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
        print(f"=== Auditoria da aquisição · {run_id} · {len(arqs)} arquivo(s)")
        for k, v in aud["procedimento_secao26"].items():
            print(f"  {k:44s} {v}")
        print(f"  {'eventos no event_log.csv':44s} {len(eventos)}")
        print(f"  relatório: {logs / f'{tag}_run{a.run:02d}_auditoria.json'}")
        return
    d1, d60 = derivados(df)
    if a.ensaio == "e09d":
        d1 = ripple_bancada(d1, a.bancada_dir)
    if a.ensaio == "e10" and a.correntes == "atorch":
        d1 = correntes_atorch(d1, a.bancada_dir)
    d = executar_gemeo(d1, run_id, ampliada=(a.ensaio == "e09d"))
    fonte = f"dados {'experimentais (DE)' if a.classe == 'DE' else 'emulados (DS, verificação do pipeline)'}; \\texttt{{scripts/16\\_bench\\_analysis.py}}."
    res = {"gerado_em": datetime.now(timezone.utc).isoformat(), "ensaio": a.ensaio.upper(), "run_id": run_id, "classe": a.classe,
           "config": CFG["versao"], "config_sha256": sha(ROOT / "config" / "bench_e09_e10.yaml"),
           "correntes": a.correntes,
           "brutos": {p.name: sha(p) for p in arqs}, "auditoria": aud,
           "eventos": [{"host_time": str(r.host_time), "nota": r.note} for r in d1.itertuples() if isinstance(r.note, str) and r.note]}
    if a.ensaio == "e09":
        res["e09"] = analise_e09(d, aud)
    elif a.ensaio == "e09d":
        res["e09d"] = analise_e09d(d)
        tabela(tabs / f"{tag}_degraus.tex", "E09-D --- degradação imposta: salto estimado $\\times$ resistência acrescentada (valor nominal)",
               f"tab:{tag.lower()}_degraus", ["Degrau", "$R_{add}$ [m$\\Omega$]", "DCR est. [m$\\Omega$]", "ESR est. [m$\\Omega$]",
                                             "$\\langle V_L\\rangle/I_{out}$ [m$\\Omega$]", "salto est. [m$\\Omega$]", "aprovado"],
               [[g["rotulo"].replace("_", "\\_"), fmt(1e3 * g["r_add_ohm"], 1), fmt(1e3 * g["dcr_est_ohm"], 1), fmt(1e3 * g["esr_est_ohm"], 1),
                 fmt(1e3 * g["dcr_direta_vl_iout_ohm"], 1), fmt(1e3 * g.get("salto_estimado_ohm", float("nan")), 1),
                 {True: "sim", False: "não"}.get(g.get("aprovado"), "---")] for g in res["e09d"]["degraus"]], fonte)
    else:
        res["e10"] = analise_e10(d)
        if a.online:
            res["online_vs_lote"] = online_vs_lote(df, ROOT / a.online, run_id, ROOT / a.grade if a.grade else None)
        figuras_e10(d, d60, res["e10"], tag, figs, a.classe)
        figura_disponibilidade(df, tag, figs, hz)
        r = res["e10"]
        tabela(tabs / f"{tag}_integridade.tex", "E10 --- duração e integridade da aquisição", f"tab:{tag.lower()}_integridade",
               ["Indicador", "Valor"],
               [["duração de relógio [h]", fmt(aud["duracao_relogio_h"], 1)], ["duração válida [h]", fmt(aud["duracao_valida_h"], 1)],
                ["disponibilidade $A_{data}$", fmt(100 * aud["A_data"], 2) + r"\%"], ["reinicializações do ESP32", str(aud["reinicializacoes_esp32"])],
                ["amostras faltantes (sample\\_seq)", str(aud["amostras_faltantes_por_sample_seq"])], ["amostras invalid", str(aud["amostras_invalid"])],
                ["lacunas $>$ 60 s", str(aud["lacunas"][">60s"]["n"])], ["lacunas $>$ 10 min", str(aud["lacunas"][">600s"]["n"])]], fonte)
        g = r["eletrica_global"]; t = r["termica_global"]
        tabela(tabs / f"{tag}_estatisticas.tex", "E10 --- estatísticas elétricas e térmicas na condição estável (derivado de 1 Hz)",
               f"tab:{tag.lower()}_estatisticas", ["Grandeza", "mediana", "desvio-padrão", "p05", "p95"],
               [[n, fmt(s["mediana"], k), fmt(s["dp"], k), fmt(s["p05"], k), fmt(s["p95"], k)] for n, s, k in
                (("$V_{in}$ [V]", g["vin_v"], 3), ("$V_{out}$ [V]", g["vout_v"], 3), ("$I_{in}$ [mA]", {kk: 1e3 * v for kk, v in g["iin_a"].items()}, 2),
                 ("$I_{out}$ [mA]", {kk: 1e3 * v for kk, v in g["iout_a"].items()}, 2), ("$\\eta$ aparente", g["eta"], 4),
                 ("$T_{amb}$ [°C]", t["tamb_c"], 2), ("$T_{case}$ [°C]", t["tcase_c"], 2), ("$\\Delta T_{case}$ [°C]", t["dtcase_c"], 2))], fonte)
        s = r["simulacao_real"]
        tabela(tabs / f"{tag}_simulacao_real.tex", "E10 --- gap simulação--real de $T_{case}$ (modelo congelado em malha aberta)",
               f"tab:{tag.lower()}_simreal", ["Métrica", "Valor"],
               [["MAE$_T$ [°C]", fmt(s["MAE_T_c"], 3)], ["RMSE$_T$ [°C]", fmt(s["RMSE_T_c"], 3)], ["Bias$_T$ (modelo $-$ medida) [°C]", fmt(s["Bias_T_c_modelo_menos_medido"], 3)],
                ["inclinação de $e_T$ com $T_{amb}$ [°C/°C]", fmt(r.get("inclinacao_e_t_por_tamb_c_por_c", float("nan")), 3)], ["amostras (1 Hz)", str(s["N"])]], fonte)
        fq = r["frio_quente"]
        rows = [("$T_{amb}$ [°C]", "tamb_c", 2), ("$V_{in}$ [V]", "vin_v", 3), ("$I_{out}$ [mA]", "iout_a", 2), ("$T_{case}$ [°C]", "tcase_c", 2),
                ("$\\Delta T_{case}$ [°C]", "dtcase_c", 2), ("$T_J$ inferida [°C]", "tj_est_c", 2), ("HR", "hr", 3),
                ("largura do IC95 do HR", "largura_ic_hr", 3), ("NIS mediano", "nis_mediano", 3)]
        mult = {"iout_a": 1e3}
        tabela(tabs / f"{tag}_frio_quente.tex", f"E10 --- comparação frio ($T_{{amb}}\\le$ {fmt(fq['Q25_tamb_c'], 2)} °C) $\\times$ quente ($T_{{amb}}\\ge$ {fmt(fq['Q75_tamb_c'], 2)} °C)",
               f"tab:{tag.lower()}_frio_quente", ["Grandeza", "FRIO", "QUENTE", "Diferença"],
               [[n, fmt(mult.get(k, 1) * fq["frio"][k], c), fmt(mult.get(k, 1) * fq["quente"][k], c), fmt(mult.get(k, 1) * fq["diferenca_quente_menos_frio"][k], c)] for n, k, c in rows], fonte)
        tabela(tabs / f"{tag}_diario.tex", "E10 --- resumo diário", f"tab:{tag.lower()}_diario",
               ["Dia", "h estáveis", "$T_{amb}$ mín.--máx. [°C]", "$T_{case}$ máx. [°C]", "$e_T$ médio [°C]", "HR mediano", "NIS mediano"],
               [[x["dia"], fmt(x["horas_estaveis"], 1), f"{fmt(x['tamb_min'], 1)}--{fmt(x['tamb_max'], 1)}", fmt(x["tcase_max"], 1),
                 fmt(x["e_t_media"], 2), fmt(x["hr_mediana"], 3), fmt(x["nis_mediano"], 2)] for x in r["diario"]], fonte)
        if "online_vs_lote" in res:
            o = res["online_vs_lote"]
            tabela(tabs / f"{tag}_online_lote.tex", "E10 --- gêmeo online $\\times$ reprocessamento em lote do bruto", f"tab:{tag.lower()}_online_lote",
                   ["Saída", "RMSE", "diferença máxima"], [[n, f"{o[k]['rmse']:.2e}", f"{o[k]['max_abs']:.2e}"] for n, k in
                                                          (("$T_J$ [°C]", "tj_est_c"), ("HR", "hr"), ("$T_{case}$ estimada [°C]", "tcase_est_c"))], fonte)
    d.drop(columns=[c for c in ("estavel",) if c in d]).to_csv(proc / f"{tag}_run{a.run:02d}_1hz.csv.gz", index=False)
    d60.to_csv(proc / f"{tag}_run{a.run:02d}_60s.csv", index=False)
    (logs / f"{tag}_bench.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("run_id", "classe")} | {"auditoria": {k: aud[k] for k in ("A_data", "duracao_valida_h", "reinicializacoes_esp32")}}, ensure_ascii=False))
    if a.ensaio == "e09":
        print("liberado_para_E10:", res["e09"]["liberado_para_E10"], res["e09"]["criterios_liberacao"])
    elif a.ensaio == "e09d":
        print(json.dumps(res["e09d"], indent=1, ensure_ascii=False, default=float))
    else:
        print("sim-real:", {k: round(v, 3) for k, v in res["e10"]["simulacao_real"].items() if isinstance(v, float)})
        print("frio x quente (dif.):", {k: round(v, 3) for k, v in res["e10"]["frio_quente"]["diferenca_quente_menos_frio"].items()})


if __name__ == "__main__":
    main()
