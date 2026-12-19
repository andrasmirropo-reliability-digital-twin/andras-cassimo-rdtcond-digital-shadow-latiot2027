"""Check the E10 raw daily files against the SHA-256 recorded when each file was closed.
usage: python tools/verify_raw.py [DIR_WITH_RAW_CSV]   (default data/experimental/raw_pi)"""
import sys, hashlib, csv
from pathlib import Path
root = Path(__file__).resolve().parent.parent
d = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "data/experimental/raw_pi"
ok = True
for r in csv.DictReader(open(root / "data/experimental/raw_manifest/E10_raw_files.csv", encoding="utf-8")):
    p = d / r["arquivo"]
    if not p.exists(): print("MISSING", r["arquivo"]); ok = False; continue
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    good = h.hexdigest() == r["sha256"] and p.stat().st_size == int(r["size_bytes"])
    print("OK     " if good else "DIFFERS", r["arquivo"]); ok &= good
sys.exit(0 if ok else 1)
