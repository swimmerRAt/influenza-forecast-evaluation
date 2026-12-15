# Figures of the manuscript: data, code and status

Figure numbers follow the submitted manuscript (EID manuscript v53).

| Figure | Content (manuscript caption) | Data behind the figure (in this repository) | Code that computes the data | Final drawing code / image in this repository |
|---|---|---|---|---|
| **1A** | The 4 lowest sMAEs among 12 methods at 536 high-activity points, South Korea 2022–23 to 2025–26; neural models with completed-week weather | `figure1a_high_activity_results.csv` (paired contrasts, 4 bootstrap variants); sMAE per method in `../tables/table3_korea_smae_by_subset.csv` (`subset = high_activity_testq90_ge`, `horizon = all`) | `experiments/eid_v30_audit_20261211/scripts/korea_latest12.py` | **Not included.** The script that drew the final panel and the final image were not found in the project records. The plotted values are the four lowest rows of the sMAE file above: PP-Former 1.615, historical seasonal mean 1.628, TimeMixer 1.636, seasonal AR 1.679. |
| **1B** | Mean standardized absolute error at 28 observed age group–season peaks, 12 methods, by forecast horizon | `figure1b_peak_results.csv`, `figure1b_peak_definition_28.csv`, `figure1b_peak_paired.csv` (paired peak contrasts, i.i.d. and season-stratified, 2,000 resamples, seed 20261211) | `korea_latest12.py` (section "28 peaks") | `experiments/eid_v30_audit_20261211/scripts/figure_1b.py` → `figure1b.png`, `figure1b.pdf` (identical to `experiments/eid_v30_audit_20261211/figures/updated_figure_1b.*`). Panel layout and lettering in the submitted figure file may differ. |
| **2** | Effect of archived ILI release availability on PP-Former sMAE in South Korea (C, C_same vs. fixed 1-week delay B) and England (D, D_same; all origins and October–May), 4-week moving-block 95% CIs | `experiments/prof_feedback_20261210/exp3/results/korea_contrasts.csv`, `korea_contrasts_pp_vs_others.csv`, `korea_arm_scores.csv`, `uk_contrasts.csv`, `uk_arm_scores.csv` | `experiments/prof_feedback_20261210/exp3/{replay_korea,score_korea,replay_uk,score_uk}.py` | **Not included.** The script that drew the final figure and the final image were not found in the project records. |

## Reproducing the figure data

```bash
python reproduce/reproduce_korea_figure1.py
```

re-runs `korea_latest12.py` unchanged (output redirected, origin-week side column skipped because it
needs the trained weights, which are not distributed) and `figure_1b.py`, and compares every re-computed file with the archived
files in this folder. The archived files are not overwritten. Results:
`results/verification/reproduce_korea_figure1.csv`, re-computed files and the redrawn Figure 1B in
`results/verification/rerun_korea_latest12/`, console log in `results/verification/logs/`.

The peak confidence intervals in `figure1b_peak_paired.csv` come from one set of resampling indices
drawn before the comparator loop (`numpy.random.default_rng(20261211)`: i.i.d. indices 2,000 × 28,
then season-stratified indices per season) and reused for every comparator, so each interval does
not depend on which other comparators are in the table.
