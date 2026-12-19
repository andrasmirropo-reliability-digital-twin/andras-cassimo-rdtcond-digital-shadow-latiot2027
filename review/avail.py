import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from _paths import *; os.chdir(ROOT)
import numpy as np, pandas as pd, drv
ba = drv.ba
arqs = sorted(ba.Path(RAW).glob("E10LONG_*_run01_day*_raw.csv"))
print(len(arqs))
df = ba.ler_brutos(arqs); df, aud = ba.auditar(df, 10.0)
p = aud["procedimento_secao26"]
res = {"todo_o_run": {"duracao_h": p["1_duracao_total_s"]/3600, "esperadas": p["2_amostras_esperadas"], "recebidas": p["3_amostras_recebidas"], "A_recebidas": p["4_disponibilidade_recebidas"],
       "validas": aud["amostras_validas"], "A_data": aud["A_data"], "faltantes_seq": aud["amostras_faltantes_por_sample_seq"], "n_gaps_200ms": p["5_n_gaps"], "reinicios": aud["reinicializacoes_esp32"]}}
L = df[df.phase == "LONGRUN"]
dur = (L.host_time.iloc[-1] - L.host_time.iloc[0]).total_seconds(); esp = int(round(dur*10))+1
dt = L.host_time.diff().dt.total_seconds()
dseq = L.sample_seq.diff(); falt = int((dseq[(dseq > 1) & (dseq < 1e6)] - 1).sum())
res["LONGRUN"] = {"duracao_h": dur/3600, "esperadas": esp, "recebidas": int(len(L)), "A_recebidas": len(L)/esp, "validas": int(L.valida.sum()), "A_data": float(L.valida.sum())/esp, "valida_h": float(L.valida.sum())/36000,
                  "faltantes_seq": falt, "gaps_200ms": int((dt > 0.2).sum()), "gaps_horas": [str(x) for x in L.host_time[dt > 1.0].dt.strftime("%m-%d %H:%M:%S")][:15], "perda_s_total_gaps_gt1s": float(dt[dt > 1].sum())}
res["fases"] = {k: int(v) for k, v in df.phase.value_counts().items()}
d = drv.load(); on = d[d.ligado == 1]
res["segundos_ligado"] = int(len(on)); res["segundos_sem_corrente_ref"] = int(on.iout_a.isna().sum())
json.dump(res, open(OUT_+"avail.json", "w"), indent=1, ensure_ascii=False, default=str); print(json.dumps(res, indent=1, ensure_ascii=False, default=str))
