"""Fold-0 tuning runs for the deep models, cached in a JSON file.

    log = TuningLog(OUTPUTS_DIR / "tuning" / "transformer_fold0.json", TransformerModel, train, examples)
    log.tune(d_model=128, layers=4)     # trains on fold 0 once; later calls reuse the cached result
    log.table(by="logloss")             # one row per setting

Each run goes through cross_validate on TUNING_FOLD only (nothing saved, no test data). The cache key is
the model's full settings (model.params), so changing any setting trains a new run. Delete the JSON file
to retrain everything.
"""

import json
from pathlib import Path

import pandas as pd

from eventflow.config import TUNING_FOLD
from eventflow.deep import n_parameters
from eventflow.validation import cross_validate

RESULT_COLS = ["n_params", "logloss", "mimic", "best_epoch", "epochs", "s_per_epoch", "minutes",
               "train_at_best", "held_back_at_best", "hit_cap"]


class TuningLog:
    """Cached fold-0 results for one model class (e.g. GRUModel or TransformerModel)."""

    def __init__(self, path, model_class, data: pd.DataFrame, examples: pd.DataFrame,
                 fold: int = TUNING_FOLD, log_file=None):
        self.path, self.model_class = Path(path), model_class
        self.data, self.examples, self.fold, self.log_file = data, examples, fold, log_file
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.results = json.loads(self.path.read_text()) if self.path.exists() else {}

    @staticmethod
    def key(model) -> str:
        return json.dumps(model.params, sort_keys=True)

    def record(self, model, cv) -> dict:
        """The settings, the fold scores and how training went, for one fitted model."""
        h, best = model.history_, model.best_epoch_
        return {**model.params, "n_params": n_parameters(model.net_),
                "logloss": cv.per_fold.loc[self.fold, "logloss"], "mimic": cv.per_fold.loc[self.fold, "logloss_mimic"],
                "best_epoch": best, "epochs": len(h), "s_per_epoch": h["seconds"].mean(),
                "minutes": model.seconds_ / 60, "train_at_best": h.loc[best, "train_loss"],
                "held_back_at_best": h.loc[best, "holdout_loss"],
                "hit_cap": len(h) == model.train_params["max_epochs"]}

    def add(self, model, cv) -> dict:
        """Store a run that was trained elsewhere (e.g. the default run of Section 2)."""
        self.results[self.key(model)] = self.record(model, cv)
        self.path.write_text(json.dumps(self.results, indent=1))
        return self.results[self.key(model)]

    def tune(self, verbose: bool = True, **settings) -> dict:
        """Train model_class(**settings) on the tuning fold, or reuse the cached result."""
        key = self.key(self.model_class(**settings))
        if key not in self.results:
            fitted = []

            def make():
                fitted.append(self.model_class(verbose=False, log_file=self.log_file, **settings))
                return fitted[-1]

            cv = cross_validate(make, self.data, self.examples, folds=[self.fold], verbose=False)
            self.add(fitted[-1], cv)
        r = self.results[key]
        if verbose:
            print(f"{settings or 'default'}: logloss {r['logloss']:.4f}  mimic {r['mimic']:.4f}  "
                  f"best epoch {r['best_epoch']}/{r['epochs']}  {r['minutes']:.1f} min")
        return r

    def table(self, records=None, by: str | None = None) -> pd.DataFrame:
        """Results as a table: the main settings, then RESULT_COLS."""
        df = pd.DataFrame(list(self.results.values()) if records is None else records)
        shown = ["hidden", "d_model", "layers", "heads", "ff", "dropout", "lr", "seed", "window"]
        df = df[[c for c in shown if c in df.columns] + [c for c in RESULT_COLS if c in df.columns]]
        return (df.sort_values(by) if by else df).reset_index(drop=True)
