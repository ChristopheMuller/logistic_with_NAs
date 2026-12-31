# When Pattern-by-Pattern Works: Theoretical and Empirical Insights for Logistic Models with Missing Values

Code and precomputed results accompanying the paper by **Christophe Muller**, **Erwan Scornet**, and **Julie Josse**.

The repository combines R and Python to evaluate Pattern-by-Pattern logistic regression (`PbP`), Hybrid Pattern-by-Pattern logistic regression (`PbP.Hybrid`, falling back to pooled `Mean.IMP` when pattern support $n_m / p_m < k$, default $k = 3$), SAEM, constant imputation, and MICE (PMM and Random Forest, with/without outcome $Y$ and missingness indicators $M$) across:

- **5 synthetic scenarios** (`SimMCAR`, `SimMAR`, `SimMNAR`, `SimNL`, `SimNLMNAR`) over $n \in \{100, 500, 1000, 5000, 10000, 50000\}$ and 10 replicates.
- **35 real-world binary classification datasets** (19 benchmark + 16 TabZilla/OpenML datasets) × 15 unregularized logistic methods × 15 random 80/20 Monte Carlo splits.

---

## Repository Structure

```text
.
├── methods_in_R.R                      # R6 method implementations (PbP, PbP.Hybrid, SAEM, MICE, IMP, CC)
├── methods.py                          # Python method implementations (including RegLogPatByPatHybrid)
├── setups_design.py                    # Plot styling and metric metadata for synthetic figures
├── utils.py                            # Shared Python utilities
│
├── 1_Sim*_generate_data.py             # Synthetic data generation & Bayes probabilities (5 scenarios)
├── 2_train_methods.py                  # Python synthetic training runner
├── 3_train_methods_in_R.R              # R synthetic training runner (takes a config file from configs/)
├── run_synthetic_hybrid.R              # Append-only runner for PbP.Hybrid / PbP.Hybrid.k<k> across synthetic scenarios
├── run_synthetic_hybrid_k_grid.R       # Synthetic k-sensitivity grid runner across all 5 scenarios
├── 4_adjust_results.py                 # Merge simulation outputs with setup metadata
├── 5_param_estimation_scores.py        # Compute beta MSE / angular error and timing summaries
├── 6A_build_score_matrix.py            # Compile aggregate prediction scores into score_matrix.csv
├── 6B_build_calibration_score.R        # Compute CORP-MCB calibration scores via reliabilitydiag
├── 6C_score_per_patterns.py            # Compute per-pattern MAE scores
├── configs/                            # Method and training-size configs for 3_train_methods_in_R.R
├── data/Sim*/                          # Precomputed synthetic CSVs (simulation*.csv, score_matrix.csv)
│
├── real_datasets/
│   ├── benchmark/                      # 19 active benchmark datasets (.RDS)
│   │   └── unused/                     # 2 excluded datasets (NHANES.RDS, riskfactors.RDS)
│   └── tabzilla/                       # 16 active OpenML/TabZilla datasets (.rds)
│       └── unused/                     # 2 excluded duplicates (Wisconsin, cleveland)
├── real_datasets_run.R                 # Unified, checkpointed 35-dataset × 15-method benchmark runner
├── real_datasets_coverage.R            # Missingness and top-k pattern coverage stats (Table 6)
├── real_datasets_results/              # Precomputed real-dataset aggregate CSVs and run manifest
│
└── tables_and_figures/
    ├── generate_synthetic_figures.py   # All 10 synthetic PDFs (Figs. 2, 3, 6–10, 12–14)
    ├── hybrid_k_sensitivity_synthetic.py # Synthetic PbP.Hybrid k-sensitivity plots (pooled & by n)
    ├── generate_summary_tables.R       # LaTeX rows for Appendix Tables 2–5 (all 4 metrics)
    ├── table_running_time.R            # LaTeX runtime table for SimMCAR (Table 1)
    ├── figure_nonlinear_features.py    # Non-linear covariate distribution plot (SimNL)
    ├── hybrid_k_sensitivity_real.py    # Real-data PbP.Hybrid k-sensitivity plots across k and N/M
    ├── real_data_ranks_and_hybrid.py   # Real-data method ranks & PbP/Hybrid/Mean comparisons
    ├── generate_appendix_real_data.py  # Appendix per-dataset metric panels (35 datasets)
    └── real_datasets/                  # Summary CSVs backing the real-dataset figures
```

---

## Environment Setup

### Python (≥ 3.13)

Using [`uv`](https://docs.astral.sh/uv/) (recommended, matches `pyproject.toml` and `uv.lock`):

```sh
uv sync
```

Or with `pip`:

```sh
python -m pip install -r requirements.txt
```

### R

Open `logistic_with_NAs.Rproj` or run from the repository root:

```r
install.packages("renv")
renv::restore()
```

---

## Reproducing Figures and Tables from Precomputed Results

All summary CSVs required for the real-dataset figures and synthetic tables are committed under `real_datasets_results/` and `data/Sim*/`.

### Real-Dataset Figures

```sh
python tables_and_figures/hybrid_k_sensitivity_real.py
python tables_and_figures/real_data_ranks_and_hybrid.py
python tables_and_figures/generate_appendix_real_data.py
```

Outputs are written to `tables_and_figures/real_datasets/` (`.pdf` and `.png` files are gitignored; summary CSVs are tracked).

- `hybrid_k_sensitivity_real.py` defaults to `--split N_per_pat` (median split on observations per pattern $N/M = 76$, highlighting $k = 5$); `--split N` and `--split 2x2` are also supported.
- `real_data_ranks_and_hybrid.py` computes within-dataset ROC-AUC and Brier ranks across all 35 datasets and the well-supported subset ($N/M \ge 76$), plus direct `PbP` / `PbP.Hybrid` / `Mean.IMP` comparisons.

### Synthetic Summary Tables (Table 1 and Appendix Tables 2–5)

```sh
Rscript --vanilla tables_and_figures/generate_summary_tables.R --hybrid-method=PbP.Hybrid.k5
Rscript --vanilla tables_and_figures/table_running_time.R
```

### Synthetic Figures (Figures 2, 3, 6–10, 12–14, Synthetic $k$-Sensitivity, and Non-Linear Covariates)

```sh
python tables_and_figures/generate_synthetic_figures.py --hybrid-method PbP.Hybrid.k5
python tables_and_figures/hybrid_k_sensitivity_synthetic.py
python tables_and_figures/figure_nonlinear_features.py
```

Pass `--hybrid-method PbP.Hybrid` (or `--hybrid-method=PbP.Hybrid` in R) to filter back to the $k = 3$ synthetic runs.

> **Note:** Aggregate figures (Figs. 2, 3, 6, 8, 9, 13, 14) read directly from `data/Sim*/score_matrix.csv`. The three per-pattern figures (Figs. 7, 10, 12) additionally read raw prediction archives (`data/Sim*/{test_data,bayes_data,pred_data}/*.npz`), which are gitignored due to size and are produced when running the synthetic pipeline below.

---

## Reproducing Experiments from Scratch

### 1. Real-World Benchmark (35 Datasets × 15 Methods × 15 Folds)

`real_datasets_run.R` runs the complete benchmark using shared deterministic 80/20 splits (`real_datasets_results/splits/`), per-`(dataset, method)` checkpoints (`real_datasets_results/checkpoints/`), alphabetical factor-level ordering, exact duplicate-mask deduplication, fixed-direction ROC-AUC (`levels = c(0, 1), direction = "<"`), and CORP-MCB calibration (`reliabilitydiag(..., region.level = NA)`).

Full run:

```sh
Rscript --vanilla real_datasets_run.R --folds=15 --k=3 --workers=8
```

Modular subset runs (checkpoints are reused automatically unless `--overwrite=true`):

```sh
Rscript --vanilla real_datasets_run.R --datasets=small10 --methods=fast --workers=4
Rscript --vanilla real_datasets_run.R --datasets=all --methods=mice_pmm --workers=8
Rscript --vanilla real_datasets_run.R --aggregate-only=true
```

Available presets:
- `--datasets`: `all`, `small10`, `medium16`, `large9`, `remaining25`, `real19`, `tabzilla16`, or comma-separated dataset names.
- `--methods`: `all`, `fast` (`Mean.IMP*`, `05.IMP*`, `PbP`, `PbP.Hybrid`), `saem`, `non_mice`, `mice_pmm`, `mice_rf`, `mice`, or comma-separated method names.

Excluded datasets (kept in `unused/` for provenance):
- `real_datasets/benchmark/unused/NHANES.RDS` & `riskfactors.RDS`: hierarchical survey skip-patterns gated on target/structural variables.
- `real_datasets/tabzilla/unused/openml__Wisconsin-breast-cancer-cytology-features__361003.rds` & `openml__cleveland__2285.rds`: OpenML duplicates of `breast-w` and `heart-c`.

### 2. Synthetic Experiments (`SimMCAR`, `SimMAR`, `SimMNAR`, `SimNL`, `SimNLMNAR`)

To regenerate a scenario from scratch (example: `SimMCAR`), move or clear the existing `data/SimMCAR/` folder, then run:

```sh
python 1_SimMCAR_generate_data.py
Rscript 3_train_methods_in_R.R configs/config_MCAR.txt
```

Set `exp = "SimMCAR"` inside the post-processing scripts and run:

```sh
python 4_adjust_results.py
python 5_param_estimation_scores.py
python 6A_build_score_matrix.py
Rscript 6B_build_calibration_score.R
python 6C_score_per_patterns.py
```

To run `PbP.Hybrid.k5` ($k = 5$, saved alongside `PbP.Hybrid` at $k = 3$) and append it safely to an existing synthetic scenario with SHA-256 prefix verification:

```sh
Rscript --vanilla run_synthetic_hybrid.R --exp=SimMCAR --k=5 --name=PbP.Hybrid.k5 --apply=false
Rscript --vanilla run_synthetic_hybrid.R --exp=SimMCAR --k=5 --name=PbP.Hybrid.k5 --apply=true
```
