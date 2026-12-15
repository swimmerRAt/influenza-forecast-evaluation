# influenza-forecast-evaluation

Code, locked configurations, archived predictions and result files for the manuscript

> **Reporting Delays, Information Cutoffs, and Evaluation of Short-Term Influenza Forecasts, South Korea**
> Suyeong Yun, Yewon Kwon, Jaehyuk Cho (Jeonbuk National University).
> Submitted to *Emerging Infectious Diseases*; under review. Table, figure and appendix numbers in
> this repository refer to the submitted version.

The repository contains the model and experiment code and the archived forecasts and result files
behind the paper's evaluation of weekly, age-specific influenza-like-illness (ILI) forecasts in
South Korea and five external surveillance systems: the evaluation-bias experiments (L1–L5),
archived-release replay, strictly chronological refitting, high-activity and peak forecasting,
ablations, epidemic-timing analysis and alert simulation. The proposed model is **PP-Former**
(Pretrained Patch Transformer).

**No surveillance or weather input data are redistributed.** They belong to their providers and
must be obtained from them; `DATA_LICENSES.md` lists every source, its terms and how the input
files were built. The archived forecast files (point predictions with the observed value of each
forecast target) are included, so the reported numbers can be checked without the input data.

## Overview

* **Task.** 1–4-week-ahead forecasts of weekly ILI per 1,000 outpatients for 7 Korean age groups
  (KDCA) from a 16-week input window; external evaluation on Taiwan, Switzerland, England,
  France and mainland Portugal.
* **Methods compared (12).** PP-Former; five neural comparators run from their official
  implementations (PatchTST, TimeMixer, TimeBridge, ModernTCN, iTransformer); six statistical
  baselines (persistence, seasonal naive, historical seasonal mean, log-scale AR, seasonal AR,
  method of analogues).
* **Metric.** sMAE = |forecast − observed| / training-period SD of the fold × age group,
  averaged over (age group × horizon) cells and then over seasons. Uncertainty: paired
  moving-block bootstrap over forecast-origin weeks (2,000 replicates, 4- and 8-week blocks).
* **Main results (re-computed by `reproduce/verify_paper_numbers.py`).**

| Result | Value |
|---|---|
| Korea, 4 test seasons, PP-Former sMAE (Table 3) | 0.5464 (next best: log-scale AR 0.5844) |
| Five external regions, mean sMAE (Table 3) | PP-Former 0.2903; seasonal AR 0.2713 |
| Strictly chronological refitting, PP-Former sMAE (Table 4) | 0.5240 (rank 1 of 12) |
| Archived-release replay, Korea 2024–25, PP-Former sMAE (Table 4): fixed 1-week delay → archived ILI and positivity release timing, completed-week weather in both | 0.8300 → 1.0077 |

## Where the files are: repository and release asset

The code and documentation are in the git repository. The archived prediction and result files of
the experiments are attached to the GitHub release as one archive, because together they are
about 200 MB:

| Part | Content | How to get it |
|---|---|---|
| Repository | all code (`*.py`, `*.sh`), documentation, configurations, experiment records (`*.json`, `*.md`, `*.txt`), `results/` (tables, figure data, verification outputs), `reproduce/` | `git clone` |
| Release asset `influenza-forecast-evaluation_v2_results-data.zip` | every `*.csv` and `*.csv.gz` under `experiments/` (archived forecasts with observed values, per-experiment result tables) | download from the release page and unpack at the repository root: `unzip influenza-forecast-evaluation_v2_results-data.zip -d .` |

`MANIFEST.sha256` covers both parts; after unpacking the asset, `sha256sum -c MANIFEST.sha256`
checks every file. Model weights are not distributed (see [Model weights](#model-weights)).

## Repository structure

```
README.md                 this file
REPRODUCIBILITY.md        paper table/figure -> code -> output file, with commands
DATA_LICENSES.md          every data source: provider, URL, terms, how the inputs were built; nothing redistributed
EXCLUDED_DATA.csv         input-data files used in the paper but not distributed (path, size, SHA-256, provider)
PAPER_RESULT_MAPPING.csv  each checked number of the manuscript -> source file, code and verification result
MISSING_DEPENDENCIES.md   files that some scripts need but that are not distributed (input data, weights)
docs/HASH_MISMATCHES.md   7 recorded hashes inside experiment records that differ from the files, explained
requirements.txt          Python dependencies (versions used in the paper)
MANIFEST.sha256           sha256sum-compatible checksum list of repository + release asset
models/                   entry points that load the original model code (no re-implementation)
evaluation/               entry points to the original sMAE aggregation and block bootstrap
configs/                  folds, candidate grids, hyperparameters, locked ensembles, environment
results/tables|figures    copies of the result files behind the paper's tables and figures
                          (results/figures/README.md: data and code of Figures 1A, 1B and 2)
reproduce/                verification scripts (CPU, no weights and no input data needed)
results/verification/     outputs and logs of the reproduce/ scripts
experiments/              the experiment folders of the runs reported in the paper
checkpoints/              where a weights archive would be unpacked (not distributed)
```

`experiments/` keeps the **original folder names and layout** because the scripts address each
other by relative sibling paths (for example `strict_chrono_20261213/engine.py` loads the engine
in `korea_six_models_20261123/`). Input data, weights, per-job training folders, logs, caches and
internal notes are not included. The top-level `models/`, `evaluation/`, `configs/` and
`results/` folders are convenience entry points to that code and those files.

## Requirements

| Item | Paper runs |
|---|---|
| OS | Linux (Ubuntu, kernel 6.8) |
| Python | 3.12.3 |
| PyTorch | 2.10.0+cu128 (CUDA 12.8) |
| GPU | NVIDIA L40S (CPU suffices for verification) |
| Seeds | 0–4 |
| Optimiser / batch | AdamW, batch size 64 |

Determinism: the original training runs set `cudnn.benchmark=False` and disabled TF32 but did
**not** force deterministic cuDNN kernels, so re-training reproduces the results statistically,
not bit-for-bit (Conv1d backward is non-deterministic on GPU). The strictly chronological
refitting (`strict_chrono_20261213`) set `torch.backends.cudnn.deterministic = True`.

## Installation

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# GPU: install the PyTorch wheel that matches your driver, e.g.
# pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
unzip influenza-forecast-evaluation_v2_results-data.zip -d .   # release asset, see above
```

The vendored official implementations and their small pure-Python dependencies are already in
`experiments/*/vendor/` and `experiments/*/dependencies/`.

## Quick check: reproduce the reported numbers

All four scripts run on CPU from the files of the repository and the release asset; they need
neither input data nor weights.

```bash
python reproduce/verify_paper_numbers.py     # < 1 min
python reproduce/reproduce_table2.py         # < 1 min
python reproduce/reproduce_korea_figure1.py  # ~1-4 min
python reproduce/make_result_mapping.py      # writes PAPER_RESULT_MAPPING.csv from the two CSVs above
```

* `verify_paper_numbers.py` checks 247 numbers of the submitted manuscript: all values of Tables 3
  and 4 and the numbers in the Results text on the Korean and external comparisons, strictly
  chronological refitting, high-activity weeks and peaks (Figure 1) and the archived-release
  replay. 174 are recomputed from the archived point predictions; 73 (mostly bootstrap confidence
  limits) are read from the archived result files, and each row of the output names its source.
  Expected output: `247/247 values match the manuscript`.
* `reproduce_table2.py` recomputes the Table 2 and Appendix A3 values (L1–L5) from the archived
  point forecasts — persistence and neural forecasts, matched L2 forecasts, L3 single-seed and
  ensemble forecasts, L4 alarm thresholds and calibration, L5 evaluation-set masks — including the
  paired block-bootstrap intervals with the original seeds, and compares each value with the
  manuscript and with the archived result file. Expected output: 112 of 115 values equal the
  manuscript at its rounding; the other 3 are confidence limits whose unrounded value lies on a
  rounding boundary (for example 0.145467, reported as 0.146 after rounding first to 4 and then to
  3 decimals). They are listed, not adjusted. All recomputed values equal the archived result
  files (largest difference < 1e-14).
* `reproduce_korea_figure1.py` re-runs the original analysis behind Table 3 (Korea) and Figure 1,
  including the paired block bootstrap and the 28-peak bootstrap, and compares the re-computed
  files with the archived ones (expected: `10/10 archived files reproduced`, differences 0).

The scripts write CSV files to `results/verification/` and the console output to
`results/verification/logs/`; they do not overwrite archived files. The copies shipped in this
repository were produced by these scripts in a clean environment installed from
`requirements.txt`.

## Input data

The models read weekly panels built from public surveillance and weather data (Korea: KDCA ILI by
7 age groups, WHO FluNet positivity, KMA ASOS Seoul station 108 weather; external regions: the
national ILI series; pretraining: a corpus of 69 surveillance systems). **These files are not
part of the repository.** `DATA_LICENSES.md` gives, for every source, the provider, URL, the terms
found, and the code and steps that build the panels; `EXCLUDED_DATA.csv` lists each file used in
the paper with its path, size and SHA-256, so a rebuilt file can be compared with the original.
Scripts that need input data are marked in `REPRODUCIBILITY.md` and `MISSING_DEPENDENCIES.md`.

## Model architecture

PP-Former (`models/pp_former.py` → `experiments/korea_six_models_20261123/source/models.py`,
class `PeakAwarePatchTST`) splits the 16-week multivariate input into overlapping 4-week patches
(stride 1, 13 patches), applies a convolutional embedding inside each patch, mixes the patch tokens
with token-convolution blocks and a 3-layer Transformer encoder (width 64), and pools them with
**peak-preserving pooling**: attention pooling mixed with the top-k patches ranked by the ILI
change feature (`PeakPreservingPool`). Age-group embeddings and seasonal-phase features are added
before the MLP head, whose output passes through a learnable scaled tanh. In the paper
configuration forecasts are anchored to the last observed level, and both RevIN and the
cross-variable attention module are switched off (`use_revin=False`, `use_cross_var_attn=False`;
the `ModelConfig` defaults are `True`, so they must be set explicitly). Training details
(pinball/MAE loss, joint fine-tuning with source windows, early stopping) are in `source/train.py`
and `run_job.py`; `configs/hyperparameters/` lists every setting.

The example below builds the same network as `build_model()` in
`experiments/korea_six_models_20261123/source/train.py` with the settings that `run_job.py`
passes for the Korean runs (candidate width 64, depth 3, dropout 0.3; 106,146 trainable
parameters). Feature indices refer to the 15 Korean input channels in `train.FEATURES`:
`ili`=0, `delta_ili`=1, and `week_sin`, `week_cos`, `days_since_peak`=5, 6, 7. For the external
regions (8 channels) `build_model()` derives the indices from the column names; use it rather
than hard-coding them. Run from the repository root:

```python
import torch
from models.pp_former import ModelConfig, PPFormer, patchify
mc = ModelConfig(in_features=15, seq_len=16, patch_len=4, stride=1, pred_len=4,
                 d_model=64, n_layers=3, dropout=0.3,
                 ili_idx=0, delta_ili_idx=1, revin_target_idx=0, phase_feat_indices=[5, 6, 7],
                 n_age_groups=7, use_revin=False, use_cross_var_attn=False)
model = PPFormer(mc).eval()
x = torch.randn(2, 16, 15)                      # (batch, 16 weeks, 15 channels), scaled inputs
age = torch.tensor([0, 3])                      # age-group index 0-6
y = model(patchify(x, mc.patch_len, mc.stride), age)   # patches (2, 13, 4, 15) -> y (2, 4)
```

The scaling of inputs and targets and the anchoring of the output to the last observed level
are done outside the network, in `run_job.py` (`tensors()` and the export step).

## Training

Training needs the input data (rebuilt as in `DATA_LICENSES.md`) and a GPU. Each experiment
folder has its own launcher. The main runs:

```bash
cd experiments/korea_six_models_20261123
python launch.py --slots 0,1         # queue all tuning + seed jobs on the listed GPUs
python run_job.py --help             # one job: pretrain on the multinational corpus, fine-tune on Korea
python summarize.py                  # validation-based ensemble selection (locked) and test scoring
```

* Pretraining uses only source-country rows dated before the fold's first test origin
  (strict-chronological runs: before the first validation origin); Korean labels are rejected.
* For each model × fold, 8 candidates are trained with seed 0, the top two are re-run with seeds
  1–4, and the ensemble (top-1 ×5, top-2 ×5 or both ×10) with the lowest validation sMAE is locked
  in `selection_locked.json` **before** test scores are computed.
* The completed-week weather runs that produce Table 3 were launched by
  `experiments/prof_feedback_20261210/round2/gpu/launch.py` (arm `lagw_pretrain`).
* Launchers call `python` from `PATH` (shell scripts: `$PY`, default `python`); activate the
  environment first. The interpreter path of the original server has been removed from the code.

## Evaluation

`evaluation/` exposes the original aggregation and bootstrap
(`experiments/prof_feedback_20261210/bootlib.py`): `macro()` implements the season → cell
average, `boot()` the paired moving/circular block bootstrap over forecast-origin weeks.
Confidence intervals are nominal 95% percentile intervals without multiplicity adjustment.

## Reproducing paper results

See **`REPRODUCIBILITY.md`** for the full map from each table, figure and appendix section to the
script, input and output file, and for which commands run from the distributed files.
`PAPER_RESULT_MAPPING.csv` maps each checked number of the manuscript to its source file, code
and verification result.

## Model weights

**The trained weights are not distributed.** This repository contains no `model.pt` files and no
per-job `jobs/` folders. Everything in `reproduce/` and the result tables runs from the archived
ensemble predictions. Scripts that re-aggregate ensembles from individual members, or that run
inference with trained weights, cannot run without them; they are listed in
`MISSING_DEPENDENCIES.md`.

## Data availability

The surveillance and weather data belong to their providers (KDCA, KMA, WHO, ECDC, US CDC,
Taiwan CDC, Swiss FOPH, UKHSA, Réseau Sentinelles, SNS Portugal, Hong Kong CHP, JIHS Japan) and
are not redistributed here. `DATA_LICENSES.md` lists the sources, the terms found on each
provider's official pages, and how to obtain the data and rebuild the input files. The archived
forecast files contain, for each forecast, the observed value of the target week, because the
error metrics are computed from them.

## Citation

The citation will be updated when the article is published. Until then:

```
Yun S, Kwon Y, Cho J. Reporting delays, information cutoffs, and evaluation of short-term
influenza forecasts, South Korea. Manuscript submitted to Emerging Infectious Diseases.
```

## License

Code: **the licence has not been decided yet.** The MIT License is proposed for the authors' own
code and awaits the approval of the rights holders; until a `LICENSE` file is added, no reuse
rights are granted for the authors' own code. Vendored third-party code keeps its own licence
(`experiments/*/vendor/*/LICENSE`: PatchTST and TimeMixer Apache-2.0; iTransformer, TimeBridge and
ModernTCN MIT). Data: not redistributed; see `DATA_LICENSES.md`.
