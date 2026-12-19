import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from _paths import *
from multiprocessing import Pool
def job(a):
    import drv
    cur, old, ic = a
    d = drv.load()
    o = drv.run(d, cur, old, ic=ic)
    name = f"{OUT_}out_{cur}_{'old' if old else 'new'}.csv.gz"
    o.to_csv(name, index=False); return name
if __name__ == "__main__":
    jobs = [("v2", False, True), ("v1", False, False), ("raw", False, False), ("raw", True, False), ("v1", True, False), ("v2", True, False)]
    with Pool(2) as p:
        for r in p.imap_unordered(job, jobs): print("pronto", r, flush=True)
