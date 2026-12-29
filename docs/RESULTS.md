# RESULTS — provenance of every number in the manuscript

Paper: *Open-World Network Intrusion Detection with Conformal Novelty Detection and Drift-Adaptive Learning* .
All numbers come from real runs on CPU machines. None is synthetic.
Seeds: **0, 1, 2, 3, 4** for every experiment. Mean ± SD in the paper = SD across the 5 seeds of the per-seed
mean over held-out families (`scripts/paper_tables.py`); `results/tables/summary.json` instead gives SD over all runs.

## 1. Raw result sources (run outputs)

| Experiment | Result branch (tip) | Code commit recorded in outputs | Files |
|---|---|---|---|
| CIC-IDS2017 (Engelen 2021) LOFO k=1 (6 fam.) and k=2 | `r/cic17-lofo` (f7435ce) | `57dd737` (field `commit`, 60 JSON) | `results/lofo/cic2017/k{1,2}/<fam>_s<seed>.json`, `results/diag/cic2017_overlap.json` |
| CSE-CIC-IDS2018 (Liu 2022) LOFO k=1 (7 fam.) | `r/cic18` (3d7ea9d) | JSON says `f17284a`, but the machine ran `git pull` to **`395cbe7`** before LOFO started (the results commit message records 395cbe7); LOFO code is identical in both | `results/lofo/cic2018/k1/*.json`, `results/diag/cic2018_overlap.json` |
| UNSW-NB15 LOFO k=1 (9 fam.) and k=2 | `r/unsw` (cb0381f) | `395cbe7` (75 JSON) | `results/lofo/unsw/k{1,2}/*.json`, `results/npz/`, `results/diag/unsw_overlap.json` |
| Stream, CIC-IDS2017 | `r/stream` (b0c9ab0) | `83e7873` (= code `4f8ccbb`) | `results/stream/cic2017/<strategy>_s<seed>.csv`, `summary_s<seed>.json` |
| Stream, CSE-CIC-IDS2018 | `r/stream18` (20660ba) | `479e564` (= code `bb11232`) | `results/stream/cic2018/*` |

Branches and commits refer to the development repository; the aggregated tables are in `results/tables/`.
Large outputs (zips of each branch's results, md5-checked) are in the Zenodo record 25410313 (DOI 10.5281/zenodo.25410313):
`cic17-lofo.zip`, `cic18.zip`, `unsw.zip`, `stream.zip`, `stream18.zip`.

## 2. Aggregation

`python scripts/aggregate.py` → `results/tables/*.csv`, `summary.json`; `python scripts/paper_tables.py` → `paper/tables/table{1..5}*.csv`;
`scripts/fig_*.py` → `paper/figures/fig{1..8}*.{png,pdf}`.

## 3. Headline numbers → file

| Manuscript claim | Value | File (row/column) |
|---|---|---|
| Closed-set macro-F1 LightGBM, CIC17/CIC18/UNSW | 0.997±0.003 / 0.993±0.001 / 0.626±0.002 | `paper/tables/table2_detection.csv` last rows (from `lofo/*/k1/*.json` → `closed`) |
| Closed-set macro-F1 MLP | 0.934±0.019 / 0.864±0.011 / 0.522±0.002 | same |
| Combo-max AUROC / TPR@α=0.05 (Mondrian) CIC17 | 0.995±0.001 / 0.999±0.001 | `table2_detection.csv`, row Combo-max |
| Combo-max CIC18 | 0.982±0.002 / 0.907±0.015 | same |
| Combo-max UNSW | 0.790±0.002 / 0.187±0.007 | same |
| Best UNSW score LGB-energy AUROC | 0.843±0.001 | same, row LGB-energy |
| All 10 scores × 3 datasets AUROC/TPR (Table 2) | — | `paper/tables/table2_detection.csv`; per family `results/tables/auroc_per_family.csv`, `tpr05_per_family.csv` |
| Friedman test over 22 units (families), χ²=59.8, p=1.5e-9; mean ranks; Holm p vs best (Table 3) | Combo-max rank 3.68 | `paper/tables/table3_stats.csv`, `results/tables/stats_auroc.csv`, `stats_tpr05.csv` |
| k=1 vs k=2 (Table 4) | — | `paper/tables/table4_k1_k2.csv`, `results/tables/k1_vs_k2_auroc.csv`, `detection_k2.csv` |
| Empirical FPR vs α (validity, Fig. 4a) | mean 0.0498–0.0500 at α=0.05; single runs 0.043–0.056 | `results/tables/validity.csv` (fpr_mean, fpr_min, fpr_max) |
| Benign FPR of Combo-max, marginal vs Mondrian at α=0.05, CIC17/CIC18/UNSW (k=1) | 0.066/0.072/0.028 vs 0.0497/0.0495/0.0473 | `results/tables/lofo_all_runs.csv`, rows k=1, score=combo_max, mean of fprben_marginal_0.05 / fprben_mondrian_0.05 (all scores pooled: `validity.csv` fpr_benign_mean) |
| Per-predicted-class FPR (Fig. 4b) | — | `results/tables/mondrian_group_fpr.csv`, `mondrian_vs_marginal.csv` |
| UNSW exact-vector overlap Analysis / Backdoor | 77.9% / 81.4% (CIC ≤0.006%) | `results/unsw/results/diag/unsw_overlap.json` → `shared_with_other_family`; `cic201{7,8}_overlap.json` |
| UNSW unknown alarm rate closed-set vs open (mean over families) | 88.5% / 90.6% | `results/tables/alarms_k1.csv` (unk_closed_alarm, unk_open_alarm; score combo_max, dataset unsw) |
| Stream macro-F1 (Table 5), all strategies, both datasets | e.g. conformal 0.900±0.005 (CIC17), 0.904±0.008 (CIC18) | `paper/tables/table5_stream.csv`; per run `results/tables/stream_all_runs.csv`; raw `results/stream*/results/stream/<ds>/<strategy>_s<seed>.csv` |
| Detection delay conformal 1.2 / 1.8 windows vs 8.6–15.2 baselines | — | `table5_stream.csv`, column Delay |
| Holm-corrected paired t-tests, conformal vs random macro-F1 | p=0.014 (CIC17), 0.026 (CIC18) | `results/tables/stats_stream.csv` (p_holm) |
| Pseudo-label error of propagation | 2.8% / 2.5% | `results/stream*/results/stream/<ds>/summary_s*.json` → aggregated in `results/tables/stream_means.csv` |
| Dataset sizes (Table 1) | — | `paper/tables/table1_datasets.csv` (from `results/*/results/lofo/*` `n` fields and data loader logs) |

## 4. Known caveats

- The CIC18 JSON `commit` field (f17284a) predates the pull to 395cbe7; see §1.
- Only k=1 was run for CSE-CIC-IDS2018 (time); Table 4 covers CIC17 and UNSW.
