# Task split

**A** = me, **B** = teammate. Tick items off as they are done.

A builds the data/validation foundations, the deep sequence models and the generation model.
B builds the baselines, the feature-based models and the generation diagnostics, runs the final
comparison and analysis, and leads the slides and report editing.

## Phase 1: Foundations

These define the shared interface for everything after, so they should be **reusable modules in
`src/eventflow/`**, not only notebook cells.

### A
- [x] **EDA** (`notebooks/01_eda.ipynb`): event classes and class balance, sequence lengths,
      time gaps and bursts, missingness, correlated or redundant sensors, per-system differences,
      transition matrix. Key figures in `reports/figures/`.
- [x] **Sample construction** (`src/eventflow/data.py`): (sequence, cut point) examples at the
      test-like prefix lengths 90–220.
- [x] **Validation strategy** (`src/eventflow/validation.py`, `notebooks/02_validation.ipynb`):
      frozen 5 folds grouped by `sequence_id`, unweighted primary metric + test-mimic check.
- [x] **Shared model interface** (`src/eventflow/validation.py`, usage in `02_validation` Section 5):
      every model implements `fit(data, examples)` and `predict_proba(data, examples)`;
      `cross_validate(make_model, data, examples, folds=None, name=None)` runs the folds, checks the
      output, saves out-of-fold predictions to `outputs/oof/<name>.parquet` (`load_oof`), and
      `.log(...)` writes mean / std / mimic / per-fold scores to `experiments/results.csv`.
      `holdout_sequences` = shared early-stopping split. Prediction files are not in git (size):
      share the final models' files via Drive for the error analysis.

### B
- [x] **Baselines** (`notebooks/03_baselines.ipynb`, through the shared interface): uniform,
      class prior, transition table (smoothing tuned on fold 0), template LR (current row only),
      last-3-events n-gram. Experiment: transition table trained on all events vs. on test-like
      cuts only. All on the 5 folds, logged to `experiments/results.csv`. No test labels.
      (Brief's test scores for reference: uniform ~2.64, transition ~1.81, template LR ~1.75.)
- [x] **Generation diagnostics** (`src/eventflow/gen_metrics.py`): event-frequency JS divergence,
      bigram/trigram comparison, diversity (unique n-gram ratio, duplicate rate,
      nearest-neighbour similarity to training), and optionally inter-arrival/burst statistics.
      Test them by comparing real sequences against shuffled ones.
- [ ] Read `01_eda` and `02_validation` (decisions in their Notes cells and EDA Section 9).

**Handover:** A shares the model interface; everyone runs from the same folds and the same
`evaluate`.

## Phase 2: Features and models

| | A | B |
|---|---|---|
| Representation | Per-step input encoding for sequences: event and categorical embeddings, normalised time gaps, sensors. Deep data loader (padding/truncation) | History features: recent events and n-grams, counts in windows, time since each event type, time-gap statistics, sensor trends/deltas, missingness flags |
| Models | **Deep #1:** GRU/LSTM. **Deep #2:** Transformer or TCN | **Classical:** LightGBM (and/or LR) on engineered features |
| Ablations | Context length, no sensors, no time gaps, architectural component off | Remove feature groups one at a time (sensors, time gaps, history window, ...) |

- [ ] Each model is tuned on fold 0, compared on all 5 folds, and every run is logged with its
      out-of-fold predictions saved.
- [x] **B:** LightGBM + feature-group ablation (`src/eventflow/lgbm.py`, `07_lightgbm`). Final
      LightGBM uses counts + since + timing + sensors: 1.4801 ± 0.0026 (5 folds).
- [x] **A, step 1:** sequence data pipeline (`src/eventflow/sequences.py`, `11_sequences_check`):
      windows of the last L events up to `last_row`, per-step inputs, scalers fitted on training
      folds only, no-future and hand checks.
- [x] **A, step 2:** GRU (`src/eventflow/deep.py`, `12_gru`): tuned on fold 0, 5 folds, logged,
      predictions saved. Final GRU (hidden 64, 2 layers) 1.4508 ± 0.0034 (5 folds), better than
      LightGBM on all 5 folds (mean −0.029). Trained on an A100; predictions in `outputs/oof/gru.parquet`.
- [x] **A, step 3:** Transformer (`TransformerModel` in `src/eventflow/deep.py`, `13_transformer`): same
      procedure. Final Transformer (d_model 128, 4 layers) 1.4228 ± 0.0021 (5 folds), better than the GRU
      on all 5 folds (mean −0.028) and than LightGBM (mean −0.057). Trained on an A100; predictions in
      `outputs/oof/transformer.parquet`.
- [x] **A, step 4:** deep ablations (`14_deep_ablations`, on the final Transformer, 5 folds each): order of
      the history +0.218, window 16 +0.077 (32 +0.005, 64 ≈ 128), time gaps +0.016, sensors +0.011.
      Logged as `transformer_<ablation>`; predictions in `outputs/oof/`.
- [ ] **A, step 5:** hand the log rows and saved predictions to B (Drive) for the comparison.
- [ ] End of Phase 2: walk each other through your models and features (oral-exam prep).

## Phase 3: Analysis and generation

### A
- [x] Train a reduced event (+ time-gap) model for rollouts. (`16_generator`): the final Transformer with only
      event + position as inputs (events only, no gaps), trained on folds 2–4 like `10_generation`. Next-event log
      loss on fold 0: 1.4601 (last-3 table 1.6462, full Transformer 1.4206). Saved as `outputs/models/generator.pt`
      (`eventflow.deep.load_model`, also on a CPU).
- [x] Sample several continuations per held-out prefix (temperature/top-k sampling, not greedy).
      Use the same signature as B's n-gram generator, `rollout(data, examples, n_steps, n_samples,
      greedy, seed)` -> event codes of shape (len(examples) * n_samples, n_steps), so B's
      diagnostics in `10_generation` compare both generators without changes.
      (`SequenceModel.rollout`, plus `temperature`): 1,300 fold-0 prefixes × 3 × 30 events at T=1, T=0.7 and
      greedy, in `outputs/generation/*.parquet`. T=1 is at the real-vs-real level on event mix, pairs and triples
      (0.0005 / 0.0037 / 0.0434), with copy rate and nearest-neighbour similarity close to real, and it keeps the
      spacing of maintenance checks (hazard rising after ~20 events), which the last-3 table cannot.
- [x] Re-check "loss by prefix length" (02_validation, Section 3) for the long-context deep models:
      if they improve with longer prefixes, compare the primary metric with the length-matched one.
      (`15_prefix_length`): no trend. Against the last-3 table, the Transformer's gain changes by −0.004 from
      prefixes 90–120 to 180–220 (fold std about 0.004), the GRU's by −0.001; length-matched minus primary is
      −0.0005 (Transformer) and −0.0003 (GRU). The unweighted primary metric stays.

### B
- [x] Generation diagnostics with an n-gram reference generator (`NGram.rollout`, `10_generation`).
- [x] Re-run `10_generation` with A's deep rollouts; summary table, example rollouts, failure
      modes and memorisation.
- [x] Comparison table and error analysis for the baselines and LightGBM (`08`, `09`).
- [x] Add the deep models to the comparison (`08`) and make the final model selection
      (validation only); redo the error analysis (`09`) if the final model changes.
- [ ] Final test-set evaluation (once, after the deep models are in): the final model and all
      baselines.

## Shared (both)
- [x] README "Reproducing" section: the numbered notebooks are the entry points (no `scripts/`).
- [ ] Report (5–8 pages): each person drafts their own sections, the other reviews them;
      B leads the structure and final editing.
- [ ] Slides (B leads): include at least one rollout and the generation diagnostics.
- [ ] **Oral-exam prep (40%)**: walk each other through your half. Each must be able to explain
      the *whole* pipeline.
