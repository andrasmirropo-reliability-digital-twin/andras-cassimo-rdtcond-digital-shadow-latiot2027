import os, sys, hashlib, json, io, shutil
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from _paths import *; os.chdir(ROOT)
import numpy as np, pandas as pd, drv
ba = drv.ba
out = {}
RAW = str(RAW/"E10LONG_20261112_run01_day01_raw.csv")
def sha(p):
    h = hashlib.sha256(); h.update(open(p,"rb").read()); return h.hexdigest()
os.makedirs(OUT_+"inj", exist_ok=True)
h0 = sha(RAW)
# V1a: um byte alterado
b = bytearray(open(RAW,"rb").read()); i = len(b)//2
while not chr(b[i]).isdigit(): i += 1
b[i] = ord("1") if b[i] != ord("1") else ord("2")
open(OUT_+"inj/day01_byte.csv","wb").write(b)
out["V1_byte_alterado"] = {"hash_igual": sha(OUT_+"inj/day01_byte.csv") == h0}
# V1b: remoção de quadros consecutivos (sample_seq)
lines = open(RAW, encoding="utf-8").read().split("\n")
cab = [k for k, l in enumerate(lines) if not l.startswith("#")][0]
dados = lines[cab+1:]
dados_rem = dados[:20000] + dados[20000+37:]
open(OUT_+"inj/day01_gap.csv","w", encoding="utf-8").write("\n".join(lines[:cab+1] + dados_rem))
def faltantes(path):
    p = ba.Path(path); df = ba.ler_brutos([p]); df, aud = ba.auditar(df, 10.0)
    return aud["amostras_faltantes_por_sample_seq"], aud["procedimento_secao26"]["5_n_gaps"], aud["amostras_unicas"]
out["V1_original_faltantes_gaps_unicas"] = faltantes(RAW)
out["V1_37_quadros_removidos_faltantes_gaps_unicas"] = faltantes(OUT_+"inj/day01_gap.csv")
# V2: hash de configuração e de grade
cfg = str(ROOT/"config/bench_e09_e10.yaml"); txt = open(cfg, encoding="utf-8").read()
import re
sem_cal = re.sub(r"calibracao:.*?\n\narquivos:", "arquivos:", txt, flags=re.S)
open(OUT_+"inj/cfg_sem_calibracao.yaml","w",encoding="utf-8").write(sem_cal)
out["V2_config_sem_bloco_calibracao"] = {"hash_igual": sha(cfg) == sha(OUT_+"inj/cfg_sem_calibracao.yaml"), "tem_calibracao": "calibracao:" in sem_cal}
g_new = str(ROOT/"data/simulated/processed/E08_estimator_grid.npz"); g_old = str(drv.GRID_OLD)
out["V2_grade_modelo_antigo"] = {"hash_igual": sha(g_new) == sha(g_old), "sha_nova": sha(g_new)[:16], "sha_antiga": sha(g_old)[:16]}
# V4: deriva injetada na corrente calibrada, detecção por regressão razão x Tamb com IC de bootstrap de blocos
d = drv.load(); st = ba.mascara_estavel(d).to_numpy(); e = d[st].dropna(subset=["iout_a","iout_cal_v1_a","tamb_c"]).reset_index(drop=True)
ratio0 = (e.iout_cal_v1_a / e.iout_a).to_numpy(); T = e.tamb_c.to_numpy()
rng = np.random.default_rng(1); ids = (np.arange(len(e))//(3600*3)).astype(int); blocos = [np.flatnonzero(ids == k) for k in np.unique(ids)]
def slope(r, idx): return np.polyfit(T[idx], r[idx], 1)[0]
res = {}
for nome, g in [("0 (sem falha)", 0.0), ("20 ppm/°C (limite da ficha)", 20e-6), ("0,1 %/°C", 1e-3), ("0,5 %/°C", 5e-3), ("2,5 %/°C (observado, sem calibração)", 2.5e-2)]:
    r = ratio0 * (1 + g * (T - T.mean()))
    reps = []
    for _ in range(300):
        idx = np.concatenate([blocos[k] for k in rng.integers(0, len(blocos), len(blocos))]); reps.append(slope(r, idx))
    lo, hi = np.percentile(reps, [2.5, 97.5])
    res[nome] = {"inclinacao_por_C": float(slope(r, np.arange(len(e)))), "ic95": [float(lo), float(hi)], "detectada_ic_exclui_zero": bool(lo > 0 or hi < 0)}
out["V4"] = {"inclinacao_real_da_razao_calibrada_por_C_sem_injecao": float(slope(ratio0, np.arange(len(e)))), "injecoes": res,
             "variacao_relativa_da_referencia_%": 0.36, "faixa_Tamb_C": [float(T.min()), float(T.max())]}
json.dump(out, open(OUT_+"inject_v1v2v4.json","w"), indent=1, ensure_ascii=False, default=str)
print(json.dumps(out, indent=1, ensure_ascii=False, default=str))
