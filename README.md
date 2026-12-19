# RDT-Cond — data and code for the 120-hour E10 evaluation (IEEE LatinIoT 2027 submission)

Code, configuration, hashes and results behind the paper
*"Verifying an Edge-Deployed Reliability Digital Shadow of a DC–DC Converter from Six Low-Rate IoT Channels: A 120-Hour Physical Evaluation"*
(Cassimo, Kofuji, Ufuene, Gamero, Silva, Silva).

> **Status:** public release for the paper above. The large raw files (about 1 GB, listed in `data/ZENODO_FILES.csv`) are being deposited on Zenodo; the DOI will be added here and in `CITATION.cff`. License: to be added by the authors. *Resumo em português:* pacote do repositório do artigo; os dados brutos grandes ficam no Zenodo, aqui ficam código, configuração, hashes e resultados.

## What is here and what is not

| Folder | Content |
|---|---|
| `scripts/` | Reduced model (`12`), PoF hazard model (`14`), campaign (`15`) and the bench analysis (`16_bench_analysis.py`, the offline replay v1/v2). |
| `twin/` | The engine that ran online on the Raspberry Pi 3 B+ (`motor_gemeo.py` EKF + hazard, service, edge, serial bridge, MQTT client, indicators, `config_gemeo.yaml`). |
| `config/` | Frozen configuration: converter, reduced model, SPICE anchors, bench E09/E10 (calibration factors, time zone, matching rules). |
| `data/experimental/raw_manifest/` | SHA-256, size and time span of every raw E10 file (`E10_raw_files.csv`), run manifest, event log. |
| `data/experimental/processed/` | 60-s series of the corrected offline replay (v2). The 1 Hz series is large and is on Zenodo. |
| `data/simulated/processed/` | Estimator grid used by the corrected analysis (`E08_estimator_grid.npz`) and the stale grid of the previous inductor (`legacy/`, the cache the online twin used). |
| `results/` | Outputs of the E10 v2 analysis: `logs/E10v2_bench.json`, bootstrap, tables, figures. |
| `review/` | Analyses added after review: availability, gaps, HR decomposition, NIS sensitivity, paired ΔHR, fault injection. Scripts in `review/*.py`, results in `review/results_review/*.json`. |
| `tools/verify_raw.py` | Checks the raw files against the recorded SHA-256. |

**Large files are on Zenodo, not in git** (`data/ZENODO_FILES.csv` lists name, size and SHA-256): the seven raw E10 daily CSV (about 615 MB), the seven daily reference-instrument files `BANCADA_*.csv` (about 66 MB; the v2 analysis needs them),
the reduced online twin log (245 MB) and the 1 Hz processed series (87 MB). DOI: *to be added after deposit.*

**Not included, on purpose:** the forced-stress program (D01), the master's dissertation and its files, deployment scripts that contain account names,
and the full online log (3.2 GB, only the reduced extract is released).

## Reproducing the numbers

Python ≥ 3.11 with `requirements.txt` (versions used: Python 3.13, numpy 2.5, pandas 3.0, scipy 1.18, PyYAML 6.0).

```bash
# 1. get the files from Zenodo: raw E10 CSV -> data/experimental/raw_pi/, BANCADA_*.csv (reference instruments) -> data/experimental/bancada/; check the raw ones
python tools/verify_raw.py data/experimental/raw_pi

# 2. offline replay v2 (reference current, corrected UTC alignment): HR, NIS, bias, cold-vs-warm
python scripts/16_bench_analysis.py e10 --correntes atorch --raw-dir data/experimental/raw_pi --bancada-dir data/experimental/bancada
#    v1 (fixed factors k_Iin = 0.857, k_Iout = 0.876):  add  --correntes fixos

# 3. analyses added after review (set RDT_RAW if the raw files are elsewhere; outputs go to review/out/)
python review/avail.py         # availability, sequence gaps, pauses > 200 ms
python review/gaps.py          # gap times and the 00:00 file rotations
python review/inject_v1v2v4.py # fault injection V1, V2 and the grid hash
python review/inj_v4.py        # fault injection V4 (synthetic drift, detection floor)
python review/runall.py && python review/stats.py   # HR of six variants (long: several hours on 2 cores)
python review/sens.py          # NIS sensitivity to Q and to the measurement covariance
python review/capture.py && python review/paired.py # component shares and paired ΔHR (needs the 1 Hz series)
python review/online_stats.py  # HR of the online twin (needs the reduced online log, set RDT_ONLINE)
```

Verified on a clean copy of this folder: `avail.py`, `gaps.py`, `inject_v1v2v4.py`, `inj_v4.py` and `online_stats.py` reproduce the stored JSON exactly.
The run of `16_bench_analysis.py` is recorded in `REPRODUCTION_LOG.md`.

## Where each paper value comes from

| Paper value | File |
|---|---|
| Availability 0.99996, gaps, pauses > 200 ms | `review/results_review/avail.json`, `gaps.json` |
| HR 0.59 (v2), v1 vs v2, decomposition of ×5.9 | `results/logs/E10v2_bench.json`, `review/results_review/stats_variants.json` |
| Online HR 3.48, 12-h blocks | `review/results_review/online_stats.json` |
| NIS median, mean, percentiles; sensitivity | `results/logs/E10v2_bench.json`, `review/results_review/sens_nis.json` |
| Cold-vs-warm ΔHR and block bootstrap | `results/logs/E10_analise_v2/E10v2_frio_quente_bootstrap.json` |
| Paired ΔHR under model uncertainty; component shares | `review/results_review/paired.json` |
| Fault injection V1, V2, V4 | `review/results_review/inject_v1v2v4.json`, `inject_v4.json` |

## Known limits

- The 1 Hz series of the v1 analysis is not stored; it is regenerated with `--correntes fixos`.
- The online twin ran at 10 Hz, the offline replay at 1 Hz on the derived series; a residual factor of about ×1.10 between the online HR and the replay with the same inputs is **not isolated** (see the paper, Sec. V-B).
- The processed series of this repository uses the corrected UTC alignment of the reference current; earlier copies of `E10v2_run01_1hz.csv.gz` have a 3-h shift and must not be used.
- Frozen configuration files keep their original text, because they were hashed that way (`config/converter.yaml`, `twin/config_gemeo.yaml`, the run manifest). The Windows user name in the LTspice paths of `config/converter.yaml` is that of the authors' analysis PC. The name `pedro` that appears as `operador` in the run manifest and as the Linux account of the Raspberry Pi is **not the operator of the experiment**: it is the account name created during the first installation of the Pi and was kept so that the recorded hashes remain valid. The experiment was operated by the first author (see `operador` in `twin/config_gemeo.yaml`).

## Citation and license

See `CITATION.cff`. **License: to be chosen by the authors before release.** Until then all rights are reserved.
