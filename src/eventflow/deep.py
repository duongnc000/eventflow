"""Deep sequence models (GRUModel, TransformerModel) and their shared training loop.

Every model here follows the shared model interface (validation.py):
    fit(data, examples)            learn from the training examples, return the model itself
    predict_proba(data, examples)  array (n_examples, 14), columns in config.EVENT_CLASSES order
so cross_validate, the saved out-of-fold predictions and experiments/results.csv work unchanged.

How a model is trained (SequenceModel.fit):
  1. StepEncoder is fitted on the training examples' sequences and builds the step table (sequences.py).
  2. holdout_sequences holds back 10% of the TRAINING machines for early stopping (as LightGBM does),
     so the validation fold is only used for the final score.
  3. train_net minimises cross-entropy (= the log loss we are scored on) with AdamW on shuffled
     windows, halves the learning rate when the held-back loss stalls, stops after `patience` epochs
     without improvement and keeps the weights of the best epoch.
"""

import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from eventflow.config import N_CLASSES, RANDOM_STATE
from eventflow.sequences import (DEFAULT_WINDOW, MAX_SEQ_LEN, N_NUMERIC, NUMERIC_INPUTS, PAD_EVENT,
                                 StepEncoder, StepTable, default_device, gather_windows, iterate_batches)
from eventflow.validation import holdout_sequences

N_EVENT_INPUTS = N_CLASSES + 1          # event inputs 0..14: 0 = padding, 1..14 = the event classes
GENERATION_INPUTS = ["position"]        # the only numeric input still known for generated events (rollout)
POSITION = NUMERIC_INPUTS.index("position")


# ---------------------------------------------------------------------------------------- networks

class GRUNet(nn.Module):
    """Reads a window step by step and predicts the next event from the state after the last step.

    per step: [event embedding (emb), numeric inputs (11)] -> GRU (hidden, layers)
    output:   hidden state after the last step (= the event at last_row) -> dropout -> linear -> 14 logits

    Windows are padded on the LEFT, so the last step is always a real event. The padded steps at the
    front have zero inputs (padding embedding fixed at 0, numeric 0); the GRU reads them as "no history
    yet". The mask is therefore not needed here (it is for the Transformer).
    """

    def __init__(self, hidden: int = 128, layers: int = 1, emb: int = 32, dropout: float = 0.1):
        super().__init__()
        self.embed = nn.Embedding(N_EVENT_INPUTS, emb, padding_idx=PAD_EVENT)
        self.gru = nn.GRU(emb + N_NUMERIC, hidden, num_layers=layers, batch_first=True,
                          dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, N_CLASSES)

    def forward(self, events, numeric, mask):
        x = torch.cat([self.embed(events), numeric], dim=-1)       # (B, L, emb + 11)
        out, _ = self.gru(x)                                         # (B, L, hidden)
        return self.head(self.drop(out[:, -1]))                      # (B, 14) logits


class TransformerNet(nn.Module):
    """Lets the current event attend to every step of its window, then predicts the next event.

    per step:  [event embedding (emb), numeric inputs (11)] -> linear -> d_model
               + learned slot embedding (slot = place in the window; the last slot is always last_row)
    encoder:   `layers` pre-norm Transformer encoder layers (heads, feed-forward ff, dropout);
               padded steps are excluded from attention with the mask
    output:    the encoded last slot -> layer norm -> dropout -> linear -> 14 logits

    No causal mask is needed: every step of a window is at or before last_row, and only the last
    slot is read out. `window` is the longest window the slot embedding covers; shorter windows use
    its last slots, so the current event always has the same slot.

    slot=False (ablation) leaves out the slot embedding. Attention then cannot tell the steps apart by
    place: apart from the current event (the read-out slot), the window is an unordered set of steps,
    unless an input such as `position` still carries the order.
    """

    def __init__(self, d_model: int = 64, layers: int = 2, heads: int = 4, ff: int = 128, emb: int = 32,
                 dropout: float = 0.1, window: int = DEFAULT_WINDOW, slot: bool = True):
        super().__init__()
        self.embed = nn.Embedding(N_EVENT_INPUTS, emb, padding_idx=PAD_EVENT)
        self.inp = nn.Linear(emb + N_NUMERIC, d_model)
        self.slot = nn.Embedding(window, d_model) if slot else None
        layer = nn.TransformerEncoderLayer(d_model, heads, dim_feedforward=ff, dropout=dropout,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(d_model, N_CLASSES)

    def forward(self, events, numeric, mask):
        x = self.inp(torch.cat([self.embed(events), numeric], dim=-1))          # (B, L, d_model)
        if self.slot is not None:
            x = x + self.slot.weight[-events.shape[1]:]                          # last slot = last_row
        x = self.encoder(x, src_key_padding_mask=~mask)                          # True = ignore (padding)
        return self.head(self.drop(self.norm(x[:, -1])))                         # (B, 14) logits


def n_parameters(net: nn.Module) -> int:
    return sum(p.numel() for p in net.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------------- training loop

@torch.no_grad()
def predict_logits(net: nn.Module, table: StepTable, examples: pd.DataFrame,
                   window: int = DEFAULT_WINDOW, batch_size: int = 512) -> torch.Tensor:
    """Logits (n_examples, 14) in the order of `examples`, on the table's device.

    batch_size 512: the GRU's GPU memory grows with the batch, and larger evaluation batches used
    most of the laptop's 4 GB (measured in notebooks/12_gru.ipynb, Section 1).
    """
    was_training = net.training
    net.eval()
    out = [net(e, n, m) for e, n, m, _ in iterate_batches(table, examples, window, batch_size)]
    net.train(was_training)
    return torch.cat(out) if out else torch.empty(0, N_CLASSES, device=table.device)


def mean_log_loss(net: nn.Module, table: StepTable, examples: pd.DataFrame,
                  window: int = DEFAULT_WINDOW) -> float:
    """Mean cross-entropy (log loss in nats) of the network on `examples`."""
    logits = predict_logits(net, table, examples, window)
    target = torch.tensor(examples["target"].to_numpy(), dtype=torch.int64, device=logits.device)
    return F.cross_entropy(logits, target).item()


def train_net(net: nn.Module, table: StepTable, fit_part: pd.DataFrame, stop_part: pd.DataFrame, *,
              window: int = DEFAULT_WINDOW, lr: float = 1e-3, weight_decay: float = 0.01,
              batch_size: int = 512, max_epochs: int = 60, patience: int = 3, clip_grad: float = 1.0,
              seed: int = RANDOM_STATE, verbose: bool = True, log_file=None) -> pd.DataFrame:
    """Train `net` in place; it ends with the weights of its best epoch on `stop_part`.

    Returns the history: one row per epoch with the training loss (mean over the epoch's batches),
    the held-back loss, the learning rate and the seconds taken. max_epochs is only a safety cap:
    runs normally end by early stopping (`patience` epochs without improvement).
    log_file: if given, every epoch's line is also appended to this file, to follow a long run
    while it is still going.
    """
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=1)
    best_loss, best_state, since_best, rows = float("inf"), None, 0, []
    for epoch in range(1, max_epochs + 1):
        start = time.perf_counter()
        net.train()
        total, n = torch.zeros((), device=table.device), 0
        for events, numeric, mask, target in iterate_batches(table, fit_part, window, batch_size,
                                                             shuffle=True, seed=seed + epoch):
            loss = F.cross_entropy(net(events, numeric, mask), target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if clip_grad:
                nn.utils.clip_grad_norm_(net.parameters(), clip_grad)
            opt.step()
            total += loss.detach() * len(target)
            n += len(target)
        stop_loss = mean_log_loss(net, table, stop_part, window)
        rows.append({"epoch": epoch, "train_loss": total.item() / n, "holdout_loss": stop_loss,
                     "lr": opt.param_groups[0]["lr"], "seconds": time.perf_counter() - start})
        improved = stop_loss < best_loss - 1e-5
        if improved:
            best_loss, since_best = stop_loss, 0
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in net.state_dict().items()}
        else:
            since_best += 1
        r = rows[-1]
        line = (f"  epoch {epoch:2d}  train {r['train_loss']:.4f}  held-back {stop_loss:.4f}"
                f"{' *' if improved else '  '}  lr {r['lr']:.1e}  {r['seconds']:.0f} s")
        if verbose:
            print(line)
        if log_file:
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        if since_best >= patience:
            break
        sched.step(stop_loss)
    net.load_state_dict(best_state)
    return pd.DataFrame(rows).set_index("epoch")


# ------------------------------------------------------------------------------- model interface

def _release_gpu_memory(device: torch.device) -> None:
    """Hand memory PyTorch keeps reserved back to the GPU (see SequenceModel)."""
    if device.type == "cuda":
        torch.cuda.empty_cache()


class SequenceModel:
    """Wraps a network factory into the shared fit / predict_proba interface.

    make_net     () -> nn.Module taking (events, numeric, mask) and returning 14 logits
    window       number of past events the network sees (L)
    drop_inputs  numeric inputs to switch off (ablations), names from sequences.NUMERIC_INPUTS, e.g.
                 SENSOR_INPUTS or ["log_gap"]. They are set to 0 for every step (0 = the scaled
                 typical value, also used for missing values), so they carry no information; the
                 network keeps its shape.
    log_file     optional file that receives one line per epoch (progress of long runs)
    the rest     training settings, passed to train_net

    GPU memory is released after fit and predict_proba: PyTorch otherwise keeps it reserved, and on a
    4 GB card it built up over a tuning loop until it spilled into (much slower) system memory.

    After fit: encoder_ (scaling statistics), net_ (best weights), history_ (per epoch),
    best_epoch_, seconds_.

    Generation (Phase 3): rollout writes continuations like NGram.rollout, for a reduced model whose
    numeric inputs are only GENERATION_INPUTS (everything else in drop_inputs). save / load_model
    keep a fitted model in one file.
    """

    def __init__(self, make_net, window: int = DEFAULT_WINDOW, lr: float = 1e-3,
                 weight_decay: float = 0.01, batch_size: int = 512, max_epochs: int = 60,
                 patience: int = 3, seed: int = RANDOM_STATE, drop_inputs=(), device=None,
                 verbose: bool = True, log_file=None):
        unknown = set(drop_inputs) - set(NUMERIC_INPUTS)
        if unknown:
            raise ValueError(f"unknown inputs {sorted(unknown)}; choose from {NUMERIC_INPUTS}")
        self.make_net, self.window = make_net, window
        self.drop_inputs = [c for c in NUMERIC_INPUTS if c in set(drop_inputs)]
        self.train_params = {"lr": lr, "weight_decay": weight_decay, "batch_size": batch_size,
                             "max_epochs": max_epochs, "patience": patience, "seed": seed}
        self.device = torch.device(device) if device is not None else default_device()
        self.verbose, self.log_file = verbose, log_file

    @property
    def params(self) -> dict:
        """Settings to log with cv.log(params=...). drop_inputs only appears when it is used, so the
        settings (and tuning-cache keys) of the full models are unchanged."""
        dropped = {"drop_inputs": self.drop_inputs} if self.drop_inputs else {}
        return {"window": self.window, **self.train_params, **dropped}

    def step_table(self, data: pd.DataFrame) -> StepTable:
        """The step table with the fitted scaling (encoder_), and drop_inputs set to 0."""
        table = self.encoder_.transform(data, self.device)
        if self.drop_inputs:
            table.numeric[:, [NUMERIC_INPUTS.index(c) for c in self.drop_inputs]] = 0.0
        return table

    def fit(self, data: pd.DataFrame, examples: pd.DataFrame) -> "SequenceModel":
        start = time.perf_counter()
        torch.manual_seed(self.train_params["seed"])                # same initial weights and dropout
        self.encoder_ = StepEncoder().fit(data, examples)           # training-fold machines only
        table = self.step_table(data)
        fit_part, stop_part = holdout_sequences(examples)            # early stopping: 10% of training machines
        self.net_ = self.make_net().to(self.device)
        if self.log_file:
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  start {type(self).__name__} {self.params}\n")
        self.history_ = train_net(self.net_, table, fit_part, stop_part, window=self.window,
                                  verbose=self.verbose, log_file=self.log_file, **self.train_params)
        del table
        _release_gpu_memory(self.device)
        self.best_epoch_ = int(self.history_["holdout_loss"].idxmin())
        self.seconds_ = time.perf_counter() - start
        if self.verbose:
            print(f"  best epoch {self.best_epoch_} (held-back {self.history_['holdout_loss'].min():.4f}), "
                  f"{self.seconds_ / 60:.1f} min")
        return self

    def predict_proba(self, data: pd.DataFrame, examples: pd.DataFrame) -> np.ndarray:
        table = self.step_table(data)                               # the training statistics, also for test
        logits = predict_logits(self.net_, table, examples, self.window)
        proba = torch.softmax(logits.double(), dim=1).cpu().numpy()
        del table, logits
        _release_gpu_memory(self.device)
        return proba

    # ------------------------------------------------------------------------------- generation

    @torch.no_grad()
    def rollout(self, data: pd.DataFrame, examples: pd.DataFrame, n_steps: int = 20, n_samples: int = 1,
                greedy: bool = False, seed: int = RANDOM_STATE, temperature: float = 1.0,
                batch_size: int = 4096) -> np.ndarray:
        """Write the next `n_steps` events after each example's history, one at a time.

        Same call and output as NGram.rollout (baselines.py): event codes, shape
        (len(examples) * n_samples, n_steps); the n_samples continuations of one example are next to
        each other. Each step: the network predicts the next event from the current window, one event
        is drawn from softmax(logits / temperature) (or the most likely one if greedy=True), and the
        window moves one step: the oldest step drops out, the drawn event comes in (append_step).

        Only for a model whose inputs are all known for an event it wrote itself: the event and its
        position (GENERATION_INPUTS). Severity, time gap and sensors of a generated event are unknown,
        so they must be in drop_inputs (the reduced generation model); otherwise this raises.
        """
        needed = [c for c in NUMERIC_INPUTS if c not in self.drop_inputs and c not in GENERATION_INPUTS]
        if needed:
            raise ValueError(f"rollout needs a model without the inputs {needed}: they are unknown for "
                             f"generated events (pass them in drop_inputs)")
        if not greedy and temperature <= 0:
            raise ValueError("temperature must be > 0 (or use greedy=True)")
        table = self.step_table(data)
        rows = torch.as_tensor(np.repeat(examples["last_row"].to_numpy(), n_samples), dtype=torch.int64,
                               device=self.device)
        gen = torch.Generator(device=self.device).manual_seed(seed)
        out = torch.empty(len(rows), n_steps, dtype=torch.int64, device=self.device)
        was_training = self.net_.training
        self.net_.eval()
        for start in range(0, len(rows), batch_size):
            last = rows[start:start + batch_size]
            events, numeric, mask = gather_windows(table, last, self.window)
            index = last - table.seq_start[last]                      # event_index of each last_row
            for step in range(n_steps):
                logits = self.net_(events, numeric, mask)
                if greedy:
                    nxt = logits.argmax(dim=1)
                else:
                    proba = torch.softmax(logits.double() / temperature, dim=1)
                    nxt = torch.multinomial(proba, 1, generator=gen).squeeze(1)
                out[start:start + len(last), step] = nxt
                events, numeric, mask = append_step(events, numeric, mask, nxt, index + step + 1)
        self.net_.train(was_training)
        del table
        _release_gpu_memory(self.device)
        return out.cpu().numpy()

    # ------------------------------------------------------------------------------ save / load

    def save(self, path) -> None:
        """Save a fitted model (settings, scaling statistics, network weights) to one file; load_model
        reads it back, also on a machine without a GPU."""
        torch.save({"class": type(self).__name__, "params": self.params,
                    "center": {k: float(v) for k, v in self.encoder_.center_.items()},
                    "scale": {k: float(v) for k, v in self.encoder_.scale_.items()},
                    "clip": float(self.encoder_.clip), "best_epoch": self.best_epoch_,
                    "state_dict": {k: v.detach().cpu() for k, v in self.net_.state_dict().items()}}, path)


def append_step(events: torch.Tensor, numeric: torch.Tensor, mask: torch.Tensor, codes: torch.Tensor,
                event_index: torch.Tensor):
    """Move windows one step on: drop the oldest step and add one new last step per window.

    codes        class codes (0..13) of the new events
    event_index  their place in the sequence; the new step gets the inputs a real event there would
                 have in a reduced model's step table: position = event_index / MAX_SEQ_LEN, every
                 other numeric input 0 (switched off)
    """
    new_numeric = torch.zeros(len(codes), 1, numeric.shape[2], dtype=numeric.dtype, device=numeric.device)
    new_numeric[:, 0, POSITION] = (event_index.double() / MAX_SEQ_LEN).to(numeric.dtype)
    return (torch.cat([events[:, 1:], (codes + 1)[:, None]], dim=1),
            torch.cat([numeric[:, 1:], new_numeric], dim=1),
            torch.cat([mask[:, 1:], torch.ones_like(mask[:, :1])], dim=1))


def load_model(path, device=None, verbose: bool = False) -> SequenceModel:
    """Read back a model written by SequenceModel.save, ready for predict_proba and rollout."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    cls = {"GRUModel": GRUModel, "TransformerModel": TransformerModel}[saved["class"]]
    model = cls(**saved["params"], device=device, verbose=verbose)
    model.encoder_ = StepEncoder(clip=saved["clip"])
    model.encoder_.center_ = pd.Series(saved["center"])[NUMERIC_INPUTS]
    model.encoder_.scale_ = pd.Series(saved["scale"])[NUMERIC_INPUTS]
    model.net_ = model.make_net().to(model.device)
    model.net_.load_state_dict(saved["state_dict"])
    model.net_.eval()
    model.best_epoch_ = saved["best_epoch"]
    return model


class GRUModel(SequenceModel):
    """GRU over the last `window` events (GRUNet), e.g. GRUModel(hidden=128, layers=1)."""

    def __init__(self, hidden: int = 128, layers: int = 1, emb: int = 32, dropout: float = 0.1, **train):
        self.net_params = {"hidden": hidden, "layers": layers, "emb": emb, "dropout": dropout}
        super().__init__(lambda: GRUNet(**self.net_params), **train)

    @property
    def params(self) -> dict:
        return {**self.net_params, **super().params}


class TransformerModel(SequenceModel):
    """Transformer encoder over the last `window` events (TransformerNet), e.g. TransformerModel(d_model=64).

    slot=False (ablation) leaves out the slot embedding; it only appears in params when switched off.
    """

    def __init__(self, d_model: int = 64, layers: int = 2, heads: int = 4, ff: int = 128, emb: int = 32,
                 dropout: float = 0.1, slot: bool = True, **train):
        self.net_params = {"d_model": d_model, "layers": layers, "heads": heads, "ff": ff, "emb": emb,
                           "dropout": dropout, **({} if slot else {"slot": False})}
        super().__init__(lambda: TransformerNet(window=self.window, **self.net_params), **train)

    @property
    def params(self) -> dict:
        return {**self.net_params, **super().params}
