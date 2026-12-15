# Checkpoints

**The trained weights are not distributed.** This folder is a placeholder; it contains no
`model.pt` files.

In the authors' records the weights and per-job outputs are stored as
`experiments/<experiment>/jobs/<job id>/` for every member of the locked ensembles reported in the
paper (PP-Former and the five neural comparators): `model.pt`, `pretrained.pt` where applicable,
`predictions.csv`, `validation.csv`, training histories and completion records. Job ids read
`<model>_<fold>_<candidate>_s<seed>`; candidates are defined in
`configs/hyperparameters/candidate_grid_korea.json`. The scripts that read these folders are
listed in `MISSING_DEPENDENCIES.md` (section 1). The ensemble forecasts built from them are
included in `experiments/` and are what the reported numbers are computed from.
