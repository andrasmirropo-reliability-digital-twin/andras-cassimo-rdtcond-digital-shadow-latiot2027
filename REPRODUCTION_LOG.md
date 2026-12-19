# Reproduction log (19 Dec 2026)

Clean copy of this folder, raw files and `BANCADA_*.csv` from the original run, Python 3.13.

| Step | Result |
|---|---|
| `tools/verify_raw.py` | 7 of 7 raw E10 files match the recorded SHA-256 |
| `scripts/16_bench_analysis.py e10 --correntes atorch ...` | all 235 values of `results/logs/E10v2_bench.json` reproduced (only the generation timestamp differs); 60-s series byte-identical; 1 Hz series identical after decompression (SHA-256 of the content equal) |
| `review/avail.py`, `review/gaps.py` | stored JSON reproduced exactly |
| `review/inject_v1v2v4.py`, `review/inj_v4.py` | stored JSON reproduced exactly |
| `review/online_stats.py` | stored JSON regenerated from the reduced online log (median 3.4814; 12-h blocks 3.20–4.07) |
| `review/runall.py`, `stats.py`, `sens.py`, `capture.py`, `paired.py` | run once on the original data; results stored in `review/results_review/` (not re-run on the clean copy: several hours on 2 cores) |
