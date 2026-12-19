"""HR of the online twin (installed configuration), 12-h blocks. Needs the reduced online log (Zenodo)."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from _paths import *
import numpy as np, pandas as pd
LOG = Path(os.environ.get("RDT_ONLINE", ROOT / "data/experimental/twin_pi/E10_LONG_R01_gemeo_reduzido.csv.gz"))
d = pd.read_csv(LOG, usecols=["t_s", "stage", "hr"])
d = d[(d.stage == "LONGRUN") & np.isfinite(d.hr)]
blk = ((d.t_s - d.t_s.min()) // (12 * 3600)).astype(int)
bl = d.groupby(blk).hr.median()
res = {"n": int(len(d)), "mediana": float(d.hr.median()), "blocos": [float(x) for x in bl.values[:11]],
       "min_bloco": float(bl.values[:11].min()), "max_bloco": float(bl.values[:11].max())}
json.dump(res, open(OUT_ + "online_stats.json", "w"), indent=1); print(json.dumps(res))
