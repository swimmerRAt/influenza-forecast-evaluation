# KDCA replay: completed analysis, 2026-11-20

Deliverables contain one manuscript subsection and one table, in Korean Word/PDF/Markdown and English Word/PDF/LaTeX. Original manuscripts are unchanged.

## Scope and primary results

- 44 official PDFs; 371 unique age-week cells, two source discrepancies of 0.1; no within-archive ILI revisions observed.
- 24 origins × 7 ages × 4 horizons = 672 paired points per model/condition; four models, six arms.
- A → D calibrated sMAE: PP-Former 0.917973 → 1.085115; DLinear 1.080644 → 1.195737; GBM-AT 0.951856 → 1.162186; persistence 1.332837 → 1.545193.
- Same-date-inclusive D sensitivity: PP-Former 1.000893, DLinear 1.146848, GBM-AT 1.058557, persistence 1.417184.
- Model mean ranking is unchanged. Paired PP–DLinear/GBM intervals include zero.
- Score changes from archived-versus-snapshot values are tiny; input availability accounts for the larger differences in this interval.

## Verification

- 40 frozen neural checkpoints reproduced on the original GPU FP32 settings; maximum absolute SD-scaled prediction discrepancy 1.5602e-6.
- GBM recreated from saved parameters and train-only data; reference predictions reproduced within tolerance.
- Source PDF hashes and all 44 cover-page observation date ranges checked.
- Complete 20-member ensembles, exact common targets/keys, source cutoff checks and independent score recomputation passed.
- Future-observation/later-release perturbations leave admissible earlier-origin tensors unchanged (1e-12 tolerance for CSV round-trip precision); original full-weather positive control changes.
- CPU reproduction probe was rejected at the specified tolerance; final results use GPU reproduction, not relaxed tolerances.

## Limits

Posting dates lack verified times; same-day scenarios are not performance bounds. Bulletin posting does not establish earliest publication across all other channels. Attachment first-release immutability is unverified. Weather/FluNet vintages and training histories remain retrospective. This selected interval was already used in development. No new hyperparameter or calibration selection was performed.

## Reproduction

Use <venv>/bin/python. Scripts: source/collect.py, parse_releases.py, replay.py (GPU), summarize.py, verify.py, present.py. Raw official HTML/PDF/text and JSON metadata are retained under raw/. All numeric outputs are under results/. PROTOCOL.md was fixed before error scoring.
