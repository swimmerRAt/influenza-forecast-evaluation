# Recorded hashes that differ from the files: 7 cases

The experiment folders contain records (`manifest.json` and similar) that list the SHA-256 of the
files an experiment used. We compared every (path, SHA-256) pair recorded in these JSON files with
the file the path points to. In the authors' complete project, 7 recorded hashes differ from the
file at the recorded path. All 7 are explained below; none of them concerns a file that a reported
number is computed from. In this repository the 2 cases of section 2 can be checked directly; the 5
cases of section 1 refer to input files that are not distributed. The records are kept **unchanged**, as they were written at run time.

Hashes are shortened to 12 characters; full values are in the files named. Values are those of the
files in this repository.

## 1. `forecast_2026_27_20261209/data/ext/<code>/manifest.json` (5 cases: CH, FR, PT, TW, UK)

| Region | Recorded hash of `kr_weekly_panel.csv` | Panel in `forecast_2026_27_20261209/data/ext/<code>/` | Panel in `external_six_models_20261123/inputs/<code>/` |
|---|---|---|---|
| CH | `a79093bd385c` | `09b2892cadaf` | `a79093bd385c` |
| FR | `1a6dd1a29564` | `797491c3c6b0` | `1a6dd1a29564` |
| PT | `3e4f18196571` | `5cca53667159` | `3e4f18196571` |
| TW | `c0efd58b1058` | `c067065e57af` | `c0efd58b1058` |
| UK | `6cd4303f64d8` | `3c5193c5d7be` | `6cd4303f64d8` |

Cause: `forecast_2026_27_20261209/tools/build_external_panels.py` extends each external panel with
the weeks published after the main experiment (the frozen rows are checked to be identical) and
writes the extended panel, but it copies the region's `manifest.json` **verbatim** from
`external_six_models_20261123/inputs/<code>/` (line `(d / 'manifest.json').write_text((EXT / code /
'manifest.json').read_text())`). The copied manifest therefore still records the hash of the
original panel, and that hash equals the panel used by `external_six_models_20261123` in all 5
regions. The manifest describes the source panel, not the extended one.

Effect on results: none. The extended panels are used only by the prospective forecasts of
`forecast_2026_27_20261209`; no number in the manuscript is computed from them. In this repository
the panels themselves are not distributed (input data, see `DATA_LICENSES.md`); their SHA-256 are
listed in `EXCLUDED_DATA.csv`.

## 2. `matched_protocol_20261205/preflight_attempt1/manifest.json` (2 cases)

| Recorded path | Recorded hash | Current file at that path | Archived copy in `preflight_attempt1/` |
|---|---|---|---|
| `matched_protocol_20261205/run.py` | `a12c928d4369` | `f3fb3969c70e` | `preflight_attempt1/run.py`: `a12c928d4369` (equal) |
| `matched_protocol_20261205/PROTOCOL_KO.md` | `5882f7701a39` | `63b055de2b66` | `preflight_attempt1/PROTOCOL_KO.md`: `5882f7701a39` (equal) |

Cause: the first preflight attempt of the matched-protocol experiment was superseded; its manifest,
`run.py` and protocol were archived together in `preflight_attempt1/`. The manifest records the
attempt-1 versions, which equal the archived copies next to it. The experiment's main
`manifest.json` records the current `run.py` (`f3fb3969c70e`) and protocol, and both match.

Effect on results: none; the reported matched-protocol results come from the current run.

## 3. Hashes changed by this release

Files edited for the release (for example, server paths removed and labels corrected) have new hashes. Every hash of such a file recorded elsewhere in the repository
was updated to the new value, so these edits do not produce mismatches; the list of edited files
with old and new hashes is kept by the authors. Records that list input-data files, per-job
outputs or weights show those files as missing, because they are not distributed.
