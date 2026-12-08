# EventFlow: Temporal Event Prediction

AI2210 Deep Learning & Neural Networks, group project.

Given the observed history of a system, predict a probability distribution over the 14 possible
**next events**. The metric is multiclass **Log Loss** (lower is better).

## Setup

Requires Python 3.13. Recommended: [uv](https://docs.astral.sh/uv/).

```bash
uv sync                      # creates .venv and installs everything from uv.lock
# or, with plain pip:
pip install -r requirements.txt
pip install -e .             # the project's own code (src/eventflow), imported by the notebooks
```

Put the three course CSVs in [data/](data/) (see [data/README.md](data/README.md)).

## Reproducing the results

Every number, table and figure in the report comes from the notebooks below, run in this order. Each notebook
reads the CSVs in `data/`, saves figures to `reports/figures/` and out-of-fold predictions to `outputs/oof/`, and
appends its runs to `experiments/results.csv` (notebooks use the last row of each `run_id`, so re-running is safe).
Out-of-fold predictions, trained models and rollouts are git-ignored because of their size; the steps below
regenerate them. The seed is fixed (2210); deep-model scores can differ by about 0.001 between GPUs.

Run a notebook from the command line (or open it and "Run All"):

    uv run jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/03_baselines.ipynb

| Step | Notebook(s) | Produces | Hardware |
| --- | --- | --- | --- |
| 0 | `00_baseline_template` | the course's template baseline (current-row logistic regression), for reference only | CPU |
| 1 | `01_eda` | data analysis and `eda_*` figures | CPU |
| 2 | `02_validation` | practice questions (cuts 90-220), the 5 folds, metric checks | CPU |
| 3 | `03_baselines` | the 6 baselines | CPU |
| 4 | `05_gen_metrics_check`, `06_features_check`, `11_sequences_check` | checks of the generation metrics, the features and the event windows | CPU |
| 5 | `07_lightgbm` | LightGBM tuning, feature-group ablation, final LightGBM (`lgbm_4groups`) | CPU |
| 6 | `12_gru`, `13_transformer` | tuning and 5-fold runs of the deep models | GPU |
| 7 | `14_deep_ablations` | Transformer ablations; the report's ablation figure for both models (Section 3b, CPU, needs step 5) | GPU |
| 8 | `08_model_comparison`, `09_error_analysis`, `15_prefix_length` | comparison table, error analysis, calibration figure, loss by prefix length (needs steps 3, 5, 6) | CPU |
| 9 | `16_generator` | reduced Transformer generator and its rollouts (`outputs/generation/`) | GPU |
| 10 | `10_generation` | generation diagnostics for the lookup tables and the Transformer (needs step 9) | CPU |
| 11 | `17_test_eval` | final test scores (`experiments/test_results.csv`), run once at the end | Part A CPU, Part B GPU |

## Repository layout

```
data/                   course CSVs (git-ignored)
notebooks/              the pipeline, numbered (run order in "Reproducing the results")
src/eventflow/          code imported by the notebooks
  config.py             paths, seed, column names
  data.py               loading the CSVs, making the prediction examples
  validation.py         folds by machine, one evaluation function, cross-validation loop
  metrics.py            log loss (shared by every model)
  tracking.py           appends runs to experiments/results.csv
  baselines.py          uniform, lookup tables (n-grams), current-row logistic regression
  features.py, lgbm.py  history features and the LightGBM model
  sequences.py, deep.py history windows, GRU and Transformer, rollouts
  tuning.py             fold-0 tuning runs for the deep models
  gen_metrics.py        checks for generated event sequences
experiments/
  results.csv           experiment log: every reported number must trace back here
  test_results.csv      final test scores (notebook 17)
  test_predictions/     test-set predictions of each final model
reports/figures/        figures used in the report and slides
outputs/                caches, checkpoints, predictions, rollouts (git-ignored, regenerated)
```

## Ground rules

- Validation split is **by `sequence_id`**. No system may appear in both train and validation.
- Anything fitted on data (scalers, encoders, imputers, vocabularies) is fitted on the local
  training split only.
- **Test labels are for the final evaluation only.** Never use them for tuning or model selection.
- No pretrained models or external data.
- Log every run you might report with `eventflow.tracking.log_experiment(...)`.
- Fixed seed: `RANDOM_STATE = 2210` in `config.py`.

See [TASKS.md](TASKS.md) for who does what.

## AI use

As the course policy allows, we used Claude (Anthropic) and ChatGPT during the project. We read, ran and checked everything
we submit, and every reported experiment was run by us.

- **Truong Gia Nam:** Claude and ChatGPT, for brainstorming methods; reviewing, suggesting and debugging code; reviewing pull requests; and fixing/editing the wording of the report (`src/eventflow/baselines.py`, `src/eventflow/features.py`, `src/eventflow/lgbm.py`, `src/eventflow/gen_metrics.py`, notebooks `03`, `07`, `08`, `09`, `10`, `17`).
- **Nguyen Canh Duong:** Claude (Claude Code), for planning experiments; writing, reviewing and debugging code; building and checking notebooks; and editing the wording of notebook text and the report (`src/eventflow/data.py`, `src/eventflow/validation.py`, `src/eventflow/sequences.py`, `src/eventflow/deep.py`, notebooks `01`, `02`, `11`–`16`, and Part B of `17`).