"""Per-step inputs and history windows for the deep sequence models (GRU, Transformer).

An example cut at `last_row` is shown to a sequence model as a WINDOW: the last L events of the same
sequence, ending at `last_row`, padded on the left when the prefix is shorter than L.

Windows are never copied out (480k examples x 128 steps would be gigabytes). Instead:
  1. StepEncoder turns every row of the frame into its per-step inputs ONCE (a StepTable, ~60 MB,
     kept on the GPU): an event code and NUMERIC_INPUTS.
  2. gather_windows builds a batch of windows by row index, last_row - L + 1 ... last_row, and masks
     the steps that fall before the start of the example's sequence.
Each window only reads rows up to its `last_row` (checked in notebooks/11_sequences_check.ipynb).

Per-step inputs (EDA Section 9, rows 7-10):
  event      event code + 1 (0 = padding), for an embedding layer
  severity   0-3, divided by 3
  log_gap    log(time since the previous event), standardised; 0 for the first event of a sequence
  sensors    the 8 signals of features.py (duplicate probes averaged), robust-scaled with the median
             and IQR, clipped to +-CLIP, missing -> 0 (= the median)
  position   event_index / MAX_SEQ_LEN (where the event is in its sequence: warm-up phase or later)
Scaling statistics are fitted in StepEncoder.fit on the rows of the TRAINING examples' sequences
only, never on the validation fold.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from eventflow.config import EVENT_COL, ID_COL, ORDER_COL, TIME_COL
from eventflow.data import _check_layout, encode_events
from eventflow.features import SENSOR_PAIRS, SENSORS

SENSOR_INPUTS = list(SENSOR_PAIRS) + SENSORS            # temp, vib, coolant_flow, ... (8 signals)
NUMERIC_INPUTS = ["severity", "log_gap"] + SENSOR_INPUTS + ["position"]
N_NUMERIC = len(NUMERIC_INPUTS)                          # 11
PAD_EVENT = 0                                            # event input 0 = padding, real events are 1..14
CLIP = 5.0                                               # scaled sensors are clipped to [-CLIP, CLIP]
MAX_SEQ_LEN = 250                                        # longest sequence in the data (for `position`)
DEFAULT_WINDOW = 128


def default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ------------------------------------------------------------------------------- raw per-row inputs

def raw_inputs(data: pd.DataFrame) -> pd.DataFrame:
    """Unscaled per-row inputs, one row per row of `data` (NaN = missing / no previous event).

    Every value uses only its own row and, for log_gap, the row before it in the same sequence.
    """
    _check_layout(data)
    first = data[ORDER_COL].to_numpy() == 0
    t = data[TIME_COL].to_numpy(dtype=float)
    gap = np.empty(len(data))
    gap[1:] = t[1:] - t[:-1]
    gap[first] = np.nan                                  # first event of a sequence: no previous event
    out = {
        "severity": data["severity"].to_numpy(dtype=float) / 3.0,
        "log_gap": np.log(np.maximum(gap, 1e-6)),
    }
    for name, cols in SENSOR_PAIRS.items():              # duplicate probes averaged (one may be missing)
        out[name] = data[cols].mean(axis=1).to_numpy(dtype=float)
    for c in SENSORS:
        out[c] = data[c].to_numpy(dtype=float)
    out["position"] = data[ORDER_COL].to_numpy(dtype=float) / MAX_SEQ_LEN
    return pd.DataFrame(out, index=data.index)[NUMERIC_INPUTS]


_raw_cache = {"data": None, "raw": None}


def _cached_raw(data: pd.DataFrame) -> pd.DataFrame:
    """raw_inputs(data), computed once per frame (it is the same in every fold)."""
    if _raw_cache["data"] is not data:
        _raw_cache["data"], _raw_cache["raw"] = data, raw_inputs(data)
    return _raw_cache["raw"]


# ------------------------------------------------------------------------------------ step table

@dataclass
class StepTable:
    """Per-step inputs for every row of one frame, as tensors on one device.

    events     (n_rows,)             event code + 1 (1..14)
    numeric    (n_rows, N_NUMERIC)   scaled numeric inputs, no NaN
    seq_start  (n_rows,)             row index of the first event of each row's sequence
    """
    events: torch.Tensor
    numeric: torch.Tensor
    seq_start: torch.Tensor

    @property
    def device(self) -> torch.device:
        return self.events.device

    def nbytes(self) -> int:
        return sum(t.element_size() * t.nelement() for t in (self.events, self.numeric, self.seq_start))


class StepEncoder:
    """Learns the scaling statistics on training-fold sequences and builds StepTables.

    center_, scale_   pd.Series over NUMERIC_INPUTS: x_scaled = (x - center) / scale
                      sensors: median / IQR (robust to spikes); log_gap: mean / std;
                      severity and position are already on a 0-1 scale (center 0, scale 1)
    """

    def __init__(self, clip: float = CLIP):
        self.clip = clip

    def fit(self, data: pd.DataFrame, examples: pd.DataFrame) -> "StepEncoder":
        rows = data[ID_COL].isin(examples[ID_COL].unique()).to_numpy()   # training-fold systems only
        raw = _cached_raw(data)[rows]
        center = pd.Series(0.0, index=NUMERIC_INPUTS)
        scale = pd.Series(1.0, index=NUMERIC_INPUTS)
        for c in SENSOR_INPUTS:
            q25, q50, q75 = np.nanpercentile(raw[c].to_numpy(), [25, 50, 75])
            center[c], scale[c] = q50, (q75 - q25) or 1.0
        center["log_gap"], scale["log_gap"] = raw["log_gap"].mean(), raw["log_gap"].std() or 1.0
        self.center_, self.scale_ = center, scale
        self.n_fit_rows_ = int(rows.sum())
        return self

    def scale(self, raw: pd.DataFrame) -> np.ndarray:
        """Scaled inputs: standardise, clip the sensors, fill missing with 0 (= the center)."""
        x = (raw - self.center_) / self.scale_
        x[SENSOR_INPUTS] = x[SENSOR_INPUTS].clip(-self.clip, self.clip)
        return x.fillna(0.0).to_numpy(dtype=np.float32)

    def transform(self, data: pd.DataFrame, device: torch.device | None = None) -> StepTable:
        device = device or default_device()
        pos = data[ORDER_COL].to_numpy()
        return StepTable(
            events=torch.as_tensor(encode_events(data[EVENT_COL]).astype(np.int64) + 1, device=device),
            numeric=torch.as_tensor(self.scale(_cached_raw(data)), device=device),
            seq_start=torch.as_tensor(np.arange(len(data)) - pos, dtype=torch.int64, device=device),
        )


# --------------------------------------------------------------------------------------- windows

def gather_windows(table: StepTable, last_rows: torch.Tensor, window: int = DEFAULT_WINDOW):
    """Windows of the last `window` steps up to each last_row.

    Returns events (B, window) int64, numeric (B, window, N_NUMERIC) float32 and mask (B, window)
    bool (True = real step). Steps before the start of the sequence are padding: event PAD_EVENT,
    numeric 0, mask False. The last column is always the step at last_row.
    """
    last_rows = last_rows.to(table.device)
    offsets = torch.arange(-window + 1, 1, device=table.device)
    rows = last_rows[:, None] + offsets[None, :]
    mask = rows >= table.seq_start[last_rows][:, None]
    rows = rows.clamp(min=0)
    events = torch.where(mask, table.events[rows], torch.full_like(rows, PAD_EVENT))
    numeric = table.numeric[rows] * mask[..., None]
    return events, numeric, mask


def iterate_batches(table: StepTable, examples: pd.DataFrame, window: int = DEFAULT_WINDOW,
                    batch_size: int = 512, shuffle: bool = False, seed: int | None = None):
    """Yield (events, numeric, mask, target) batches for `examples` (target is None without labels).

    shuffle=False keeps the order of `examples`, so predictions line up with them.
    """
    last_rows = torch.tensor(examples["last_row"].to_numpy(), dtype=torch.int64, device=table.device)
    targets = (torch.tensor(examples["target"].to_numpy(), dtype=torch.int64, device=table.device)
               if "target" in examples.columns else None)
    if shuffle:
        gen = torch.Generator(device="cpu")
        if seed is not None:
            gen.manual_seed(seed)
        order = torch.randperm(len(last_rows), generator=gen).to(table.device)
    else:
        order = torch.arange(len(last_rows), device=table.device)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        events, numeric, mask = gather_windows(table, last_rows[idx], window)
        yield events, numeric, mask, (None if targets is None else targets[idx])
