import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from _paths import *; os.chdir(ROOT)
import numpy as np, pandas as pd, drv
ba = drv.ba
arqs = sorted(ba.Path(RAW).glob("E10LONG_*_run01_day*_raw.csv"))
df = ba.ler_brutos(arqs); df, aud = ba.auditar(df, 10.0)
L = df[df.phase == "LONGRUN"].reset_index(drop=True)
dt = L.host_time.diff().dt.total_seconds(); dseq = L.sample_seq.diff()
g = pd.DataFrame({"t": L.host_time, "dt": dt, "seq_jump": (dseq - 1).where((dseq > 1) & (dseq < 1e6), 0), "flag": L.quality_flag})
g = g[g.dt > 0.2]
g["meia_noite"] = (g.t.dt.hour == 0) & (g.t.dt.minute == 0) & (g.t.dt.second < 30)
print(g.to_string())
res = {"n_gaps_200ms": int(len(g)), "n_meia_noite": int(g.meia_noite.sum()), "frames_perdidos_seq_meia_noite": int(g[g.meia_noite].seq_jump.sum()), "frames_perdidos_seq_outros": int(g[~g.meia_noite].seq_jump.sum()),
       "maior_gap_s": float(g.dt.max()), "n_gap_gt1s": int((g.dt > 1).sum()), "soma_gap_gt1s": float(g[g.dt > 1].dt.sum()),
       "rate_efetiva_hz": float(len(L) / (L.host_time.iloc[-1] - L.host_time.iloc[0]).total_seconds())}
print(json.dumps(res, indent=1))
json.dump(res, open(OUT_+"gaps.json", "w"), indent=1)
ev = pd.read_csv(str(ROOT/"data/experimental/raw_manifest/event_log.csv"))
print(ev[ev.run_id.astype(str).str.contains("E10_LONG")].event_type.value_counts() if "event_type" in ev else ev.columns.tolist())
