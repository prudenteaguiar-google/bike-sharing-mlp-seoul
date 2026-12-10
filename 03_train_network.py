"""
Step 3: training and evaluation of the MLP on the Bike Sharing dataset.

Adapted from the author's earlier course project (projeto_rede_neural/rede_tdnn.py),
with the same network (mlp.py), the same parameter file and the same walk-forward
validation.

What changes with respect to the earlier project
------------------------------------------------
1. Normalization PER FOLD. The preprocessing writes the inputs without normalizing;
   here, in each fold, mean and deviation (Z-score of the inputs) and minimum and maximum
   (min-max of the target to [0.1 ; 0.9]) are computed only with the training set of
   that fold. So no fold knows the scale of the stretch it is going to validate.

2. Two reference predictors, also fitted only with the training set of the fold:
       mean      mean cnt per (hour of day x working day or not)
       seasonal  cnt of the same hour yesterday ("tomorrow = today" for hourly data)
   U = RMSE of the network / RMSE of the reference. U < 1 means the network wins.

3. Metrics: RMSE, MAE and R², in the original unit (bicycles per hour).
   The MAPE of the earlier project was removed: there are hours with 1 to 5 rentals, in
   which missing by 3 bicycles becomes an error of 100% or more, and the mean is dominated
   by the early-morning hours, which are the least important hours.

4. The prediction is clipped at zero: the sigmoid range reaches negative values
   (headroom below the training minimum), but a count cannot be negative.

Walk-forward validation
-----------------------
    fold  1: trains [0 .. i0]        validates [i0+1 .. b1]
    fold  2: trains [0 .. b1]        validates [b1+1 .. b2]
    ...
The training set grows with each fold and never includes hours later than the validation.

Final test
----------
Once the validation is over, `runs` models train with ALL the training set and predict
the held-out final test. Each model is reported, along with the mean of the set and the
deviation between them.

Usage
-----
    python 03_train_network.py --params params_exp01_A.txt
    python 03_train_network.py --params params_exp01_B.txt
    python 03_train_network.py --params params_exp01_A.txt --k 2 --runs 1 --epochs 5
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

import params as P
from elman import Elman
from mlp import build, train_with_stopping
from closed_form import ELM, RBF
from src.data import recent_mean

ROOT = Path(__file__).parent

METRIC_LABELS = {
    "rmse": ("RMSE", 3),
    "mae": ("MAE", 3),
    "r2": ("R2", 4),
    "u_mean": ("U vs hour mean", 4),
    "u_seasonal": ("U vs yesterday", 4),
}
METRIC_KEYS = list(METRIC_LABELS)

TRAINING_LABELS = {
    "training_time": ("Training time (s)", 2),
    "ms_per_epoch": ("Time per epoch (ms)", 2),
    "epochs_run": ("Epochs run", 1),
    "best_epoch": ("Best epoch (monitor)", 1),
    "final_error": ("Final training error", 6),
    "n_train": ("Training samples", 0),
    "n_test": ("Validation samples", 0),
}
TRAINING_KEYS = list(TRAINING_LABELS)


# ============================================================================
# PARAMETERS
# ============================================================================
def get_params() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="MLP for the Bike Sharing dataset, with walk-forward validation.",
        epilog="Precedence: command line > parameter file > default.",
    )
    P.add_arguments(p)
    p.add_argument("--initial-fraction", type=float, default=0.40,
                   dest="initial_fraction",
                   help="fraction of the training set used as training of the first fold")
    cli = vars(p.parse_args())

    fraction = cli.pop("initial_fraction")
    params_file = P.file_path(cli.pop("params"))
    try:
        values, origin = P.resolve(cli, params_file)
    except (FileNotFoundError, ValueError) as e:
        p.error(str(e))
    if not 0.05 <= fraction <= 0.9:
        p.error("--initial-fraction must be between 0.05 and 0.9")

    a = argparse.Namespace(**values)
    a.initial_fraction = fraction
    a.params_file = params_file
    a.origin = origin
    if a.network == "elman" and a.output_activation != "sigmoid":
        p.error("the Elman network of the earlier project has a sigmoid output; use output_activation = sigmoid")
    if a.network in ("elm", "rbf") and a.output_activation != "linear":
        p.error("ELM and RBF have a linear output (least squares); use output_activation = linear")
    if a.network == "lstm" and (a.output_activation != "sigmoid" or a.experts != "no"):
        p.error("the LSTM has a sigmoid output and a single network; use output_activation = sigmoid, experts = no")
    return a


# ============================================================================
# DATA
# ============================================================================
def read_key_value(file: Path) -> dict:
    """scale.txt: 'key value' per line; 'var name mean deviation' becomes a list."""
    sc = {"variables": []}
    for line in file.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split()
        if parts[0] == "var":
            sc["variables"].append((parts[1], float(parts[2]), float(parts[3])))
        else:
            try:
                sc[parts[0]] = float(parts[1])
            except ValueError:
                sc[parts[0]] = parts[1]
    return sc


def read_series(file: Path) -> dict:
    """series.txt: datetime cnt hr workingday cnt_yesterday split."""
    lines = [l.split() for l in file.read_text(encoding="utf-8").splitlines()
             if l.strip() and not l.startswith("#")]
    return {
        "datetime": [l[0] for l in lines],
        "cnt": np.array([float(l[1]) for l in lines]),
        "hr": np.array([int(l[2]) for l in lines]),
        "working_day": np.array([int(l[3]) for l in lines]),
        "yesterday": np.array([float(l[4]) for l in lines]),
    }


def load(folder: Path):
    X_tr = np.loadtxt(folder / "train_inputs.txt", ndmin=2)
    y_tr = np.loadtxt(folder / "train_outputs.txt", ndmin=1)
    X_te = np.loadtxt(folder / "test_inputs.txt", ndmin=2)
    y_te = np.loadtxt(folder / "test_outputs.txt", ndmin=1)
    if X_tr.shape[0] != y_tr.shape[0] or X_te.shape[0] != y_te.shape[0]:
        raise ValueError("inputs and outputs with different sizes")
    columns = [l.split() for l in (folder / "columns.txt").read_text(
        encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
    names = [c[1] for c in columns]
    zscore = np.array([c[2] == "1" for c in columns])
    return X_tr, y_tr, X_te, y_te, names, zscore


def clock_windows(datetimes: list[str], window: int) -> np.ndarray:
    """For each row of the series, the rows of the `window` hours ending at it (exp19).

    The window is built by the clock, like the lags: hour t-j becomes the last
    existing row with hour <= t-j. A missing hour (gap in the dataset, hour outside
    the lag filter, Nov-Dec/2011 in Xin, the held-out week) repeats the
    last available hour; before the start of the series it repeats the first row.
    The last position is always the row itself, and no position points to the
    future.
    """
    hours = np.array([np.datetime64(d, "h") for d in datetimes]).astype(np.int64)
    if np.any(np.diff(hours) <= 0):
        raise ValueError("series out of time order")
    target = hours[:, None] - np.arange(window - 1, -1, -1)[None, :]
    idx = np.searchsorted(hours, target, side="right") - 1
    idx = np.maximum(idx, 0)
    assert (idx[:, -1] == np.arange(len(hours))).all() and (idx <= idx[:, -1:]).all()
    return idx


def network_inputs(sc, X_all: np.ndarray, rows: np.ndarray,
                   windows: np.ndarray | None) -> np.ndarray:
    """Normalized inputs of the requested rows: matrix (MLP etc.) or sequences (LSTM).

    X_all is training and final test stacked, in series order. In the LSTM the
    normalization is still that of the fold's training set (sc); it is only applied to
    earlier hours, which leaks nothing.
    """
    if windows is None:
        return sc.inputs(X_all[rows])
    win = windows[rows]
    Xn = sc.inputs(X_all[: int(win.max()) + 1]).astype(np.float32)
    return Xn[win]


# ============================================================================
# INPUT SELECTION (exp18: ablation by group)
# ============================================================================
# Each group gathers the columns that encode ONE piece of information (e.g. the 24
# one-hot columns of the hour). Removing the whole group measures how much the network
# depends on that information; removing only part of a one-hot would make no sense.
INPUT_GROUPS = {
    "recent_demand":      ("cnt_lag_1h", "cnt_lag_2h", "cnt_lag_3h"),
    "lagged_demand":      ("cnt_lag_24h", "cnt_lag_168h"),
    "demand":             ("cnt_lag_1h", "cnt_lag_2h", "cnt_lag_3h",
                           "cnt_lag_24h", "cnt_lag_168h"),
    "weather":            ("temp", "atemp", "hum", "windspeed"),
    "weather_situation":  ("weather_1", "weather_2", "weather_3", "weather_4"),
    "hour":               tuple(f"hour_{h}" for h in range(24)),
    "weekday":            tuple(f"weekday_{d}" for d in range(7)),
    "day_type":           ("holiday", "working_day"),
    "annual_seasonality": ("month_sin", "month_cos", "season_1", "season_2", "season_3", "season_4"),
    "year":               ("year_2012",),
}


def kept_columns(a, names: list[str]) -> np.ndarray:
    """Mask of the columns that stay, according to the 'remove' parameter.

    Accepts group names (INPUT_GROUPS) or column names, comma-separated.
    Columns of a group absent from the data (e.g. year_2012 in the Xin protocol) are
    ignored, but a group with no column present is an error.
    """
    keep = np.ones(len(names), dtype=bool)
    if a.remove.strip().lower() == "none":
        return keep
    for item in (s.strip() for s in a.remove.split(",") if s.strip()):
        columns = INPUT_GROUPS.get(item, (item,))
        present = [c for c in columns if c in names]
        if not present:
            sys.exit(f"remove: {item!r} is neither a known group nor a data column "
                     f"(groups: {', '.join(INPUT_GROUPS)})")
        for c in present:
            keep[names.index(c)] = False
    return keep


# ============================================================================
# NORMALIZATION (fitted only with the training set of each fold)
# ============================================================================
class Scale:
    """Z-score on the marked inputs and min-max of the target to [a_min, a_max].

    The target can be the level (cnt) or, since exp04, the CHANGE with respect to
    a known past hour (base_idx = column of cnt_lag_168h):

        r = log(1 + cnt) - log(1 + cnt of the same hour last week)

    The log turns the ratio between the two hours into a difference: growing 30% is
    r = +0.26 with base 100 or 900. The level comes from the input through arithmetic, and the
    network only needs to learn the change, which stays in the range seen in training
    even when the system grows. To go back to bicycles:

        cnt = (1 + cnt of last week) x e^r - 1

    X is always the ORIGINAL input (not normalized), from which the base comes.

    Since exp15 the base can come from outside the inputs (target relative_168h:
    mean of the previous 168 hours). In that case target() and inverse() receive,
    in place of X, the one-column matrix B with that mean (base_idx = 0);
    fit(X, y, B) uses X for the Z-score and B for the target. See target_bases().
    """

    def __init__(self, zscore: np.ndarray, a_min: float, a_max: float,
                 base_idx: int | None = None):
        self.zscore = zscore
        self.a_min, self.a_max = a_min, a_max
        self.base_idx = base_idx

    def _raw_target(self, y: np.ndarray, X: np.ndarray | None) -> np.ndarray:
        if self.base_idx is None:
            return y
        return np.log1p(y) - np.log1p(X[:, self.base_idx])

    def fit(self, X: np.ndarray, y: np.ndarray,
            B: np.ndarray | None = None) -> "Scale":
        self.mean = X[:, self.zscore].mean(axis=0)
        self.std = X[:, self.zscore].std(axis=0)
        self.std[self.std == 0] = 1.0
        z = self._raw_target(y, X if B is None else B)
        self.lo, self.hi = float(z.min()), float(z.max())
        return self

    def inputs(self, X: np.ndarray) -> np.ndarray:
        Xn = X.copy()
        Xn[:, self.zscore] = (X[:, self.zscore] - self.mean) / self.std
        return Xn

    def target(self, y: np.ndarray, X: np.ndarray | None = None) -> np.ndarray:
        z = self._raw_target(y, X)
        return (self.a_min + (z - self.lo) / (self.hi - self.lo)
                * (self.a_max - self.a_min)).reshape(-1, 1)

    def inverse(self, v: np.ndarray, X: np.ndarray | None = None) -> np.ndarray:
        """Sigmoid output -> bicycles per hour, clipped at zero."""
        z = self.lo + (np.ravel(v) - self.a_min) / (self.a_max - self.a_min) \
            * (self.hi - self.lo)
        cnt = z if self.base_idx is None else np.expm1(z + np.log1p(X[:, self.base_idx]))
        return np.maximum(cnt, 0.0)


def target_max(a, sc_file: dict) -> float:
    """Normalized value of the largest training target (exp16).

    The sigmoid ceiling (1.0) corresponds to lo + (1 - a_min)/(a_max - a_min) x
    (hi - lo): with [0.1; 0.9] the network predicts at most 1.125 x the largest training
    target; with a_max = 0.6, up to 1.8 x. 'auto' keeps the value from scale.txt.
    """
    if a.target_max == "auto":
        return sc_file["target_max"]
    if a.target_max <= sc_file["target_min"]:
        sys.exit(f"target_max = {a.target_max} must be greater than target_min = {sc_file['target_min']}")
    return a.target_max


def target_bases(a, names: list[str], X: np.ndarray, datetimes) -> tuple:
    """(B, base_idx): where the target base comes from, row by row with X.

    level          (X, None)    no base
    change_168h    (X, column)  cnt of the same hour 168 h earlier, which is already an input
    relative_168h  (m, 0)       m = mean cnt over the previous 168 hours,
                                computed from hour.csv by the clock; it is NOT
                                a network input, it only defines the target
    """
    if a.target != "relative_168h":
        return X, base_index(a, names)
    return recent_mean(list(datetimes))[:, None], 0


def base_index(a, names: list[str]) -> int | None:
    """Column of the base of the change target (None when the target is the level)."""
    if a.target == "level":
        return None
    column = "cnt_lag_168h"
    if column not in names:
        sys.exit(f"target = {a.target} requires the input {column} (scenario B)")
    return names.index(column)


# ============================================================================
# REFERENCE PREDICTORS
# ============================================================================
def mean_reference(series: dict, train_idx: np.ndarray,
                   target_idx: np.ndarray) -> np.ndarray:
    """Mean cnt per (hour, working day) in training, applied to the target hours."""
    table = np.zeros((24, 2))
    for h in range(24):
        for d in (0, 1):
            sel = train_idx[(series["hr"][train_idx] == h)
                            & (series["working_day"][train_idx] == d)]
            table[h, d] = series["cnt"][sel].mean() if len(sel) else \
                series["cnt"][train_idx].mean()
    return table[series["hr"][target_idx], series["working_day"][target_idx]]


# ============================================================================
# REGRESSION METRICS
# ============================================================================
def metrics(actual, predicted, ref_mean=None, ref_seasonal=None) -> dict:
    """RMSE, MAE, R2 and the two U, all in bicycles per hour."""
    actual, predicted = np.ravel(actual), np.ravel(predicted)
    error = actual - predicted
    rmse = float(np.sqrt((error ** 2).mean()))
    mae = float(np.abs(error).mean())
    ss_tot = float(((actual - actual.mean()) ** 2).sum())
    r2 = 1.0 - float((error ** 2).sum()) / ss_tot if ss_tot > 0 else float("nan")

    def u(ref):
        if ref is None:
            return float("nan")
        r = float(np.sqrt(((actual - np.ravel(ref)) ** 2).mean()))
        return rmse / r if r > 0 else float("nan")

    return {"rmse": rmse, "mae": mae, "r2": r2,
            "u_mean": u(ref_mean), "u_seasonal": u(ref_seasonal)}


def statistics(values) -> dict:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return {"mean": float("nan"), "std": float("nan"),
                "min": float("nan"), "max": float("nan")}
    return {"mean": float(v.mean()),
            "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            "min": float(v.min()), "max": float(v.max())}


# ============================================================================
# NETWORKS
# ============================================================================
def build_network(a, n_in: int, n_hid: int, n_out: int, seed: int):
    """MLP (sigmoid or linear output), Elman, ELM or RBF, according to the parameter file."""
    if a.network == "elman":
        return Elman(n_in, n_hid, n_out, seed)
    if a.network == "elm":
        return ELM(n_in, n_hid, n_out, seed, a.ridge)
    if a.network == "rbf":
        return RBF(n_in, n_hid, n_out, seed, a.ridge)
    if a.network == "lstm":
        from lstm import LSTMNetwork       # only imports PyTorch when used
        return LSTMNetwork(n_in, n_hid, n_out, seed)
    return build(a.output_activation, n_in, n_hid, n_out, seed, a.hidden2)


def train_network(a, n_in: int, n_hid: int, n_out: int, seed: int,
                  X: np.ndarray, Y: np.ndarray) -> tuple:
    """Builds and trains the network according to the 'early_stopping' parameter.

    no       fixed 'epochs' epochs with the whole training set (exp01 to exp10)
    weights  the final stretch of the training set (monitor_frac, the MOST RECENT hours)
             becomes the monitor; trains with the rest and keeps the weights of the best epoch
    epochs   finds the best epoch as in 'weights' and retrains, with the same
             seed, ALL the training set for that number of epochs -- so the most
             recent hours, which carry the growth in demand, are not left out

    Returns (network, training curve, stopped before the maximum, best epoch).
    """
    net = build_network(a, n_in, n_hid, n_out, seed)
    if a.early_stopping == "no":
        curve, stopped = net.train(X, Y, a.epochs, a.rate, a.momentum, a.batch, a.min_error)
        return net, curve, stopped, len(curve)
    if a.network not in ("mlp", "lstm"):
        sys.exit("early stopping implemented only for the MLP and the LSTM")
    cut = len(X) - int(round(len(X) * a.monitor_frac))
    if a.network == "lstm":
        curve, best, stopped = net.train_with_stopping(
            X[:cut], Y[:cut], X[cut:], Y[cut:], a.epochs, a.rate, a.batch, a.patience)
    else:
        curve, _, best, stopped = train_with_stopping(
            net, X[:cut], Y[:cut], X[cut:], Y[cut:], a.epochs,
            a.rate, a.momentum, a.batch, a.patience)
    if a.early_stopping == "epochs":
        net = build_network(a, n_in, n_hid, n_out, seed)
        curve, _ = net.train(X, Y, best, a.rate, a.momentum, a.batch, 0.0)
    return net, curve, stopped, best


class Committee:
    """Committee of experts: one MLP per day type (exp12).

    Working days have two peaks (commute to and from work, 8h and 17-18h); weekends
    and holidays have a single peak, in the afternoon. A single network needs to learn
    both profiles at the same time; here each expert learns its own, and the
    working_day column (0/1, known in advance from the calendar) decides
    which of them answers for each hour. The normalization is the same for both
    (fitted with the whole training set of the fold).
    """

    def __init__(self, networks: dict, day_idx: int):
        self.networks, self.day_idx = networks, day_idx

    def forward(self, X: np.ndarray) -> tuple[None, np.ndarray]:
        output = np.empty((len(X), 1))
        for d, net in self.networks.items():
            sel = X[:, self.day_idx] == d
            if sel.any():
                output[sel] = net.forward(X[sel])[1]
        return None, output


def train_model(a, n_in: int, n_hid: int, n_out: int, seed: int,
                X: np.ndarray, Y: np.ndarray, day_idx: int | None) -> tuple:
    """Single network (train_network) or committee of experts by day type.

    In the committee, each expert trains only with the hours of its day type, in
    time order (early stopping, if switched on, monitors the most recent hours of
    each one). The expert for non-working days uses seed + 500,
    which does not collide with any other seed of the experiment.
    Returns (model, curve of the working-day expert, stopped, mean best epoch).
    """
    if a.experts == "no":
        return train_network(a, n_in, n_hid, n_out, seed, X, Y)
    if a.network != "mlp":
        sys.exit("committee of experts implemented only for the MLP")
    networks, curves, stops, bests = {}, {}, [], []
    for d in (1, 0):
        sel = X[:, day_idx] == d
        networks[d], curves[d], stopped, best = train_network(
            a, n_in, n_hid, n_out, seed + (0 if d else 500), X[sel], Y[sel])
        stops.append(stopped)
        bests.append(best)
    return Committee(networks, day_idx), curves[1], any(stops), float(np.mean(bests))


def predict(net, X_target: np.ndarray, X_context: np.ndarray | None = None) -> np.ndarray:
    """Network output (normalized scale) for X_target.

    In the Elman network the prediction depends on the internal state: the immediately
    preceding hours (X_context, typically the training set itself) are run through first
    to warm up the memory, as in rede_tdnn.py. Evaluating with a zeroed context
    would waste precisely what the recurrence offers.
    """
    if not isinstance(net, Elman):
        return net.forward(X_target)[1]
    ctx = None
    if X_context is not None and len(X_context):
        _, ctx = net.forward(X_context)
    return net.forward(X_target, ctx)[0]


# ============================================================================
# WALK-FORWARD
# ============================================================================
def walk_forward_blocks(n: int, k: int, initial_fraction: float
                        ) -> list[tuple[np.ndarray, np.ndarray]]:
    """(training indices, validation indices) of each fold, in time order."""
    start = int(n * initial_fraction)
    if start < 1 or n - start < k:
        raise ValueError(f"series of {n} samples cannot hold {k} folds with "
                         f"initial fraction {initial_fraction}")
    blocks = np.array_split(np.arange(start, n), k)
    return [(np.arange(0, block[0]), block) for block in blocks]


# ============================================================================
# EXPERIMENT
# ============================================================================
def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    a = get_params()
    t_start = time.perf_counter()

    folder = Path(a.data)
    if not folder.is_absolute():
        folder = ROOT / folder
    dest = (ROOT / ("results_" + folder.name) if a.output == "auto"
            else Path(a.output) if Path(a.output).is_absolute() else ROOT / a.output)

    X_tr, y_tr, X_te, y_te, names, zscore = load(folder)
    keep = kept_columns(a, names)
    removed = [n for n, f in zip(names, keep) if not f]
    X_tr, X_te, zscore = X_tr[:, keep], X_te[:, keep], zscore[keep]
    names = [n for n, f in zip(names, keep) if f]
    sc_file = read_key_value(folder / "scale.txt")
    a_min, a_max = sc_file["target_min"], target_max(a, sc_file)
    series = read_series(folder / "series.txt")
    n_tr = X_tr.shape[0]
    te_series_idx = np.arange(n_tr, n_tr + X_te.shape[0])
    dates = series["datetime"]
    if len(dates) != n_tr + X_te.shape[0]:
        sys.exit("series.txt does not match training + final test")
    X_all = np.vstack([X_tr, X_te])
    is_lstm = a.network == "lstm"
    windows = clock_windows(dates, a.window) if is_lstm else None

    n_inputs, n_outputs = X_tr.shape[1], 1
    # target base, row by row (B = X, except for the relative_168h target)
    B_tr, base_idx = target_bases(a, names, X_tr, series["datetime"][:n_tr])
    B_te, _ = target_bases(a, names, X_te, series["datetime"][n_tr:])
    day_idx = names.index("working_day") if "working_day" in names else None
    if day_idx is None and a.experts != "no":
        sys.exit("experts = working_day requires the input working_day (do not remove it)")
    n_hidden = (-(-(n_inputs + n_outputs) // 2) if a.hidden == "auto"
                else int(a.hidden))
    n_hid2 = a.hidden2
    layers = [n_inputs, n_hidden] + ([n_hid2] if n_hid2 else []) + [n_outputs]
    n_params = sum(c1 * c2 + c2 for c1, c2 in zip(layers, layers[1:]))
    hid_txt = f"{n_hidden}-{n_hid2}" if n_hid2 else f"{n_hidden}"
    is_elman = a.network == "elman"
    if is_elman:
        n_params += n_hidden * n_hidden        # matrix Wc, from the context to the hidden layer
    closed = a.network in ("elm", "rbf")
    if closed:
        n_params = n_hidden * n_outputs + n_outputs   # only the output is fitted
    if is_lstm:   # 4 gates, each with input weights, recurrent weights and 2 biases (PyTorch)
        n_params = 4 * (n_hidden * (n_inputs + n_hidden) + 2 * n_hidden) \
            + n_hidden * n_outputs + n_outputs
    scenario = sc_file.get("scenario", "?")
    net_name = ("ELM (Extreme Learning Machine)" if a.network == "elm"
                else "RBF (radial basis functions)" if a.network == "rbf"
                else "ELMAN (recurrent)" if is_elman
                else f"LSTM (recurrent, {a.window} h window, PyTorch)" if is_lstm
                else ("DEEP " if n_hid2 else "")
                + ("SLIDING-WINDOW" if scenario == "B" else "STATIC") + " MLP")
    topo = (f"{n_inputs}-{n_hidden}(+{n_hidden} ctx)-{n_outputs}" if is_elman
            else f"{a.window}x{n_inputs}-LSTM{n_hidden}-{n_outputs}" if is_lstm
            else f"{n_inputs}-{hid_txt}-{n_outputs}")

    print("=" * 80)
    print(f"{net_name} (scenario {scenario}) -- Bike Sharing  |  {topo}")
    print("=" * 80)
    print(f"\nData...................: {folder.name}")
    print(f"Inputs.................: {n_inputs}  ({int(zscore.sum())} with Z-score, "
          f"{n_inputs - int(zscore.sum())} in 0/1 or sine/cosine)")
    if removed:
        print(f"Removed columns........: {len(removed)}  ({', '.join(removed)})")
    print(f"Trainable parameters...: {n_params}")
    print(f"Training hours.........: {n_tr}  ({dates[0]} to {dates[n_tr - 1]})")
    print(f"Held-out final test....: {X_te.shape[0]}  "
          f"({dates[n_tr]} to {dates[-1]})")

    print("\nTRAINING PARAMETERS")
    print("-" * 80)
    for line in P.summary_lines(vars(a), a.origin, a.params_file):
        print(line)
    print(f"Initial fraction.......: {a.initial_fraction:.2f}")
    print(f"Trainings..............: {a.k * a.runs} (validation) + "
          f"{a.runs} (final models)")

    # ------------------------------------------------------------------
    # Walk-forward validation
    # ------------------------------------------------------------------
    folds = walk_forward_blocks(n_tr, a.k, a.initial_fraction)
    print(f"\nWALK-FORWARD VALIDATION ({a.k} folds)")
    print("-" * 80)
    print(f"{'Fold':>5} {'train':>7} {'valid':>6}   {'validation period':<29}"
          f"{'RMSE mean':>11}{'RMSE yest':>11}")
    for i, (tr, va) in enumerate(folds, 1):
        r_mean = metrics(series["cnt"][va], mean_reference(series, tr, va))["rmse"]
        r_seas = metrics(series["cnt"][va], series["yesterday"][va])["rmse"]
        print(f"{i:>5} {len(tr):>7} {len(va):>6}   {dates[va[0]]} to {dates[va[-1]]:<14}"
              f"{r_mean:>11.2f}{r_seas:>11.2f}")
    print("  each fold trains only with hours before its validation, and the")
    print("  normalization and the references are fitted only with that training set")

    print("\n" + "-" * 80)
    print("TRAINING")
    print("-" * 80)
    print(f"{'Fold':>5} {'Run':>5} {'Seed':>8} {'Epochs':>7} {'FinalErr':>9} "
          f"{'RMSE':>8} {'MAE':>8} {'R2':>7} {'U mean':>7} {'U yest':>7} {'Time(s)':>9}")
    print("-" * 80)

    records: list[dict] = []
    val_predictions: list[tuple] = []     # (fold, run, indices, prediction)
    for n_fold, (train_idx, valid_idx) in enumerate(folds, start=1):
        # normalization and references of this fold: only with its training set
        sc = Scale(zscore, a_min, a_max, base_idx).fit(X_tr[train_idx], y_tr[train_idx],
                                                       B_tr[train_idx])
        Xf_tr = network_inputs(sc, X_all, train_idx, windows)
        Yf_tr = sc.target(y_tr[train_idx], B_tr[train_idx])
        Xf_va = network_inputs(sc, X_all, valid_idx, windows)
        actual_f = y_tr[valid_idx]
        ref_mean = mean_reference(series, train_idx, valid_idx)
        ref_seas = series["yesterday"][valid_idx]

        for run in range(1, a.runs + 1):
            seed = a.seed + n_fold * 1000 + run
            start = time.perf_counter()
            net, curve, stopped, best = train_model(a, n_inputs, n_hidden, n_outputs,
                                                    seed, Xf_tr, Yf_tr, day_idx)
            elapsed = time.perf_counter() - start

            pred = sc.inverse(predict(net, Xf_va, Xf_tr), B_tr[valid_idx])
            val_predictions.append((n_fold, run, valid_idx, pred))
            m = metrics(actual_f, pred, ref_mean, ref_seas)
            records.append({
                "fold": n_fold, "run": run, "seed": seed,
                "epochs_run": len(curve), "early_stopped": int(stopped),
                "best_epoch": best,
                "final_error": curve[-1], "training_time": elapsed,
                "ms_per_epoch": elapsed / len(curve) * 1000,
                "n_train": len(train_idx), "n_test": len(valid_idx),
                **{c: m[c] for c in METRIC_KEYS},
            })
            print(f"{n_fold:>5} {run:>5} {seed:>8} {len(curve):>7} "
                  f"{curve[-1]:>9.5f} {m['rmse']:>8.2f} {m['mae']:>8.2f} "
                  f"{m['r2']:>7.3f} {m['u_mean']:>7.3f} {m['u_seasonal']:>7.3f} "
                  f"{elapsed:>9.2f}", flush=True)

    # ------------------------------------------------------------------
    # Summaries
    # ------------------------------------------------------------------
    fold_summary = []
    print("\n" + "=" * 80)
    print(f"SUMMARY BY FOLD (mean of the {a.runs} runs)")
    print("=" * 80)
    print(f"{'Fold':>5} {'train':>7} {'RMSE':>9} {'STD':>8} {'MAE':>9} {'R2':>8} "
          f"{'U mean':>8} {'U yest':>8}")
    print("-" * 80)
    for n_fold in range(1, a.k + 1):
        regs = [r for r in records if r["fold"] == n_fold]
        row = {"fold": n_fold, "n_train": regs[0]["n_train"],
               "n_test": regs[0]["n_test"]}
        for c in METRIC_KEYS:
            e = statistics([r[c] for r in regs])
            row[c], row[f"{c}_std"] = e["mean"], e["std"]
        fold_summary.append(row)
        print(f"{n_fold:>5} {row['n_train']:>7} {row['rmse']:>9.2f} "
              f"{row['rmse_std']:>8.2f} {row['mae']:>9.2f} {row['r2']:>8.3f} "
              f"{row['u_mean']:>8.3f} {row['u_seasonal']:>8.3f}")

    print("\n" + "=" * 80)
    print(f"GLOBAL SUMMARY ({len(records)} validation runs)")
    print("=" * 80)
    print(f"{'Metric':<20} {'Mean':>12} {'STD':>12} {'Min':>12} {'Max':>12}")
    print("-" * 80)
    global_summary = {c: statistics([r[c] for r in records]) for c in METRIC_KEYS}
    for c in METRIC_KEYS:
        lab, places = METRIC_LABELS[c]
        e = global_summary[c]
        print(f"{lab:<20} {e['mean']:>12.{places}f} {e['std']:>12.{places}f} "
              f"{e['min']:>12.{places}f} {e['max']:>12.{places}f}")
    for c, name in (("u_mean", "hour x working-day mean"), ("u_seasonal", "same hour yesterday")):
        n_better = sum(1 for r in records if r[c] < 1)
        print(f"Runs that beat '{name}': {n_better} of {len(records)}")

    training_summary = {c: statistics([r[c] for r in records]) for c in TRAINING_KEYS}
    total_time = sum(r["training_time"] for r in records)
    print("\n" + "=" * 80)
    print(f"TRAINING PERFORMANCE ({len(records)} runs)")
    print("=" * 80)
    print(f"{'Quantity':<28} {'Mean':>12} {'STD':>12} {'Min':>12} {'Max':>12}")
    print("-" * 80)
    for c in TRAINING_KEYS:
        lab, places = TRAINING_LABELS[c]
        e = training_summary[c]
        print(f"{lab:<28} {e['mean']:>12.{places}f} {e['std']:>12.{places}f} "
              f"{e['min']:>12.{places}f} {e['max']:>12.{places}f}")
    print(f"Sum of the {len(records)} validation trainings: {total_time:.1f} s")

    # ------------------------------------------------------------------
    # Final models and final test
    # ------------------------------------------------------------------
    print("\n" + "=" * 80)
    print(f"FINAL TEST -- {X_te.shape[0]} held-out hours")
    print("=" * 80)
    sc = Scale(zscore, a_min, a_max, base_idx).fit(X_tr, y_tr, B_tr)
    # checks against the scale.txt written by the preprocessing (which scales the level)
    if base_idx is None:
        assert abs(sc.lo - sc_file["target_lo"]) < 1e-6 and abs(sc.hi - sc_file["target_hi"]) < 1e-6
    tr_series_idx = np.arange(n_tr)
    Xn_tr, Yn_tr = network_inputs(sc, X_all, tr_series_idx, windows), sc.target(y_tr, B_tr)
    Xn_te = network_inputs(sc, X_all, te_series_idx, windows)
    ref_mean_te = mean_reference(series, tr_series_idx, te_series_idx)
    ref_seas_te = series["yesterday"][te_series_idx]
    m_ref_mean = metrics(y_te, ref_mean_te)
    m_ref_seas = metrics(y_te, ref_seas_te)
    print(f"{a.runs} models trained with the full {n_tr} training hours.\n")

    finals, predictions, curves = [], [], []
    print(f"{'Run':>5} {'Seed':>8} {'Epochs':>7} {'RMSE':>9} {'MAE':>9} {'R2':>8} "
          f"{'U mean':>8} {'U yest':>8} {'Time(s)':>9}")
    print("-" * 80)
    for run in range(1, a.runs + 1):
        seed = a.seed + 900000 + run
        start = time.perf_counter()
        net, curve, _, best = train_model(a, n_inputs, n_hidden, n_outputs,
                                          seed, Xn_tr, Yn_tr, day_idx)
        elapsed = time.perf_counter() - start
        pred = sc.inverse(predict(net, Xn_te, Xn_tr), B_te)
        m = metrics(y_te, pred, ref_mean_te, ref_seas_te)
        predictions.append(pred)
        curves.append(curve)
        finals.append({"run": run, "seed": seed,
                       "epochs_run": len(curve), "best_epoch": best,
                       "final_error": curve[-1],
                       "training_time": elapsed, **m})
        print(f"{run:>5} {seed:>8} {len(curve):>7} {m['rmse']:>9.2f} "
              f"{m['mae']:>9.2f} {m['r2']:>8.3f} {m['u_mean']:>8.3f} "
              f"{m['u_seasonal']:>8.3f} {elapsed:>9.2f}", flush=True)

    predictions = np.asarray(predictions)
    mean_pred = predictions.mean(axis=0)
    std_pred = predictions.std(axis=0, ddof=1) if a.runs > 1 else np.zeros_like(mean_pred)
    m_ens = metrics(y_te, mean_pred, ref_mean_te, ref_seas_te)
    final_stats = {c: statistics([f[c] for f in finals]) for c in METRIC_KEYS}

    print("-" * 80)
    print(f"\n{'Predictor':<34}{'RMSE':>9}{'MAE':>9}{'R2':>8}")
    for name, m in [(f"network, mean of the {a.runs} models", m_ens),
                    ("network, individual model (mean)", {c: final_stats[c]["mean"]
                                                          for c in METRIC_KEYS}),
                    ("reference: hour x working-day mean", m_ref_mean),
                    ("reference: same hour yesterday", m_ref_seas)]:
        print(f"{name:<34}{m['rmse']:>9.2f}{m['mae']:>9.2f}{m['r2']:>8.3f}")
    print(f"\nU vs hour x working-day mean: {m_ens['u_mean']:.3f}   "
          f"U vs same hour yesterday: {m_ens['u_seasonal']:.3f}")

    # predicted x actual examples: the 24 hours of the first complete working day of the test
    days = np.array([d[:10] for d in np.array(dates)[te_series_idx]])
    day_ex = next(d for d in dict.fromkeys(days)
                  if (days == d).sum() == 24
                  and series["working_day"][te_series_idx][days == d][0] == 1)
    sel = np.flatnonzero(days == day_ex)
    print(f"\nExample predicted x actual -- {day_ex} (working day):")
    print(f"{'Hour':>5}{'Actual':>8}{'Predicted':>10}{'STD':>8}{'Error':>8}"
          f"{'Hour mean':>12}{'Yest':>8}")
    for i in sel:
        print(f"{series['hr'][te_series_idx][i]:>5}{y_te[i]:>8.0f}{mean_pred[i]:>10.1f}"
              f"{std_pred[i]:>8.1f}{mean_pred[i] - y_te[i]:>+8.1f}"
              f"{ref_mean_te[i]:>12.1f}{ref_seas_te[i]:>8.0f}")

    experiment_time = time.perf_counter() - t_start

    # ------------------------------------------------------------------
    # WRITING
    # ------------------------------------------------------------------
    dest.mkdir(parents=True, exist_ok=True)

    with open(dest / "network_report.txt", "w", encoding="utf-8") as f:
        f.write(f"NEURAL NETWORK REPORT -- {net_name}, scenario {scenario}\n")
        f.write("=" * 72 + "\n\n")
        f.write(f"Data...: {folder.name}\nTarget.: cnt (bicycles per hour)\n")
        f.write(f"Date...: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("TRAINING PARAMETERS\n" + "-" * 72 + "\n")
        for line in P.summary_lines(vars(a), a.origin, a.params_file):
            f.write(line + "\n")
        f.write(f"Initial fraction.......: {a.initial_fraction}\n\n")
        f.write("NETWORK CONFIGURATION\n" + "-" * 72 + "\n")
        f.write(f"Network type.........................: {net_name}\n")
        f.write(f"Number of network inputs.............: {n_inputs}\n")
        f.write(f"Number of network outputs............: {n_outputs}\n")
        f.write(f"Number of network layers.............: "
                f"{'4 (input, 2 hidden, output)' if n_hid2 else '3 (input, hidden, output)'}\n")
        if is_elman:
            f.write(f"Context units........................: {n_hidden}"
                    f"  (copy of the hidden layer at the previous hour)\n")
        f.write(f"Neurons in the hidden layer..........: {hid_txt}\n")
        if closed:
            hidden_act = ("sigmoid with fixed random weights" if a.network == "elm"
                          else "gaussian (centres by k-means, Haykin width)")
            f.write(f"Activation function..................: {hidden_act} in the hidden layer, "
                    f"linear in the output\n")
            f.write(f"Training function....................: regularized least "
                    f"squares (ridge, lambda = {a.ridge}); no epochs, "
                    f"rate, momentum or batch\n")
        elif is_lstm:
            f.write(f"Activation function..................: LSTM cell (sigmoid gates, "
                    f"tanh), sigmoid in the output\n")
            f.write(f"Training function....................: Adam (PyTorch {__import__('torch').__version__}), "
                    f"mean squared error; momentum from the file does not apply\n")
            f.write(f"Input window.........................: {a.window} h by the clock "
                    f"(a missing hour repeats the last available one)\n")
        else:
            f.write(f"Activation function..................: sigmoid in the hidden layer, "
                    f"{a.output_activation} in the output\n")
            f.write(f"Training function....................: Backpropagation "
                    f"(gradient descent with momentum)\n")
        f.write(f"Learning rate........................: {a.rate}\n")
        f.write(f"Momentum.............................: {a.momentum}\n")
        f.write(f"Batch size...........................: "
                f"{'1 (Elman updates every hour; batch from the file ignored)' if is_elman else a.batch}\n")
        f.write(f"Number of epochs.....................: {a.epochs}\n")
        f.write(f"Number of epochs run.................: "
                f"{training_summary['epochs_run']['mean']:.1f} (mean)\n")
        if a.early_stopping != "no":
            f.write(f"Best epoch on the monitor............: "
                    f"{training_summary['best_epoch']['mean']:.1f} (mean; "
                    f"min {training_summary['best_epoch']['min']:.0f}, "
                    f"max {training_summary['best_epoch']['max']:.0f})\n")
        f.write(f"Trainable parameters.................: {n_params}\n\n")
        f.write(f"WALK-FORWARD VALIDATION ({a.k} folds x {a.runs} runs "
                f"= {len(records)} trainings)\n" + "-" * 72 + "\n")
        f.write(f"{'Metric':<20}{'Mean':>12}{'STD':>12}{'Min':>12}{'Max':>12}\n")
        for c in METRIC_KEYS:
            lab, places = METRIC_LABELS[c]
            e = global_summary[c]
            f.write(f"{lab:<20}{e['mean']:>12.{places}f}{e['std']:>12.{places}f}"
                    f"{e['min']:>12.{places}f}{e['max']:>12.{places}f}\n")
        f.write(f"\nTotal summed time: {total_time:.1f} s\n\n")
        f.write(f"FINAL TEST -- {X_te.shape[0]} held-out hours "
                f"({dates[n_tr]} to {dates[-1]})\n" + "-" * 72 + "\n")
        f.write(f"{'Predictor':<34}{'RMSE':>9}{'MAE':>9}{'R2':>8}\n")
        f.write(f"{'network (mean of the models)':<34}{m_ens['rmse']:>9.2f}"
                f"{m_ens['mae']:>9.2f}{m_ens['r2']:>8.3f}\n")
        f.write(f"{'network (individual model)':<34}{final_stats['rmse']['mean']:>9.2f}"
                f"{final_stats['mae']['mean']:>9.2f}{final_stats['r2']['mean']:>8.3f}"
                f"   (+/- {final_stats['rmse']['std']:.2f} in the RMSE)\n")
        f.write(f"{'hour x working-day mean':<34}{m_ref_mean['rmse']:>9.2f}"
                f"{m_ref_mean['mae']:>9.2f}{m_ref_mean['r2']:>8.3f}\n")
        f.write(f"{'same hour yesterday':<34}{m_ref_seas['rmse']:>9.2f}"
                f"{m_ref_seas['mae']:>9.2f}{m_ref_seas['r2']:>8.3f}\n")
        f.write(f"\nU vs hour x working-day mean: {m_ens['u_mean']:.3f}\n")
        f.write(f"U vs same hour yesterday....: {m_ens['u_seasonal']:.3f}\n")
        f.write("U < 1 = the network beats the reference.\n")

    columns = ["fold", "run", "seed", "epochs_run", "early_stopped",
               "best_epoch", "final_error", "training_time", "ms_per_epoch", "n_train", "n_test",
               *METRIC_KEYS]
    with open(dest / "runs.csv", "w", encoding="utf-8") as f:
        f.write(",".join(columns) + "\n")
        for r in records:
            f.write(",".join(str(r[c]) if isinstance(r[c], int) else f"{r[c]:.8f}"
                             for c in columns) + "\n")

    with open(dest / "walkforward_summary.txt", "w", encoding="utf-8") as f:
        f.write(f"WALK-FORWARD VALIDATION -- {a.k} folds x {a.runs} runs\n")
        f.write("=" * 72 + "\n\n")
        f.write(f"Topology: {topo}\n\n")
        f.write(f"{'Fold':>5}{'train':>8}{'valid':>7}{'RMSE':>9}{'STD':>8}{'MAE':>9}"
                f"{'R2':>8}{'U mean':>8}{'U yest':>8}\n")
        for l in fold_summary:
            f.write(f"{l['fold']:>5}{l['n_train']:>8}{l['n_test']:>7}{l['rmse']:>9.2f}"
                    f"{l['rmse_std']:>8.2f}{l['mae']:>9.2f}{l['r2']:>8.3f}"
                    f"{l['u_mean']:>8.3f}{l['u_seasonal']:>8.3f}\n")
        f.write("\nGLOBAL\n")
        for c in METRIC_KEYS:
            lab, places = METRIC_LABELS[c]
            e = global_summary[c]
            f.write(f"{lab:<20}{e['mean']:>12.{places}f} +/- {e['std']:.{places}f}\n")

    # hour-by-hour validation predictions (since exp05: they allow combining networks
    # and recomputing metrics without training again)
    with open(dest / "validation_predictions.csv", "w", encoding="utf-8") as f:
        f.write("fold,run,index,datetime,actual,predicted\n")
        for n_fold, run, idx, pred in val_predictions:
            for i, p in zip(idx, pred):
                f.write(f"{n_fold},{run},{i},{dates[i]},{y_tr[i]:.0f},{p:.3f}\n")

    with open(dest / "test_predictions.csv", "w", encoding="utf-8") as f:
        f.write("datetime,actual,predicted,std_models,ref_hour_mean,ref_yesterday,"
                + ",".join(f"model_{i + 1}" for i in range(a.runs)) + "\n")
        for i, j in enumerate(te_series_idx):
            f.write(f"{dates[j]},{y_te[i]:.0f},{mean_pred[i]:.3f},{std_pred[i]:.3f},"
                    f"{ref_mean_te[i]:.3f},{ref_seas_te[i]:.0f},"
                    + ",".join(f"{p[i]:.3f}" for p in predictions) + "\n")

    with open(dest / "error_curves.csv", "w", encoding="utf-8") as f:
        f.write("epoch," + ",".join(f"model_{i + 1}" for i in range(len(curves))) + "\n")
        for ep in range(max(len(c) for c in curves)):
            f.write(f"{ep + 1}," + ",".join(f"{c[ep]:.8f}" if ep < len(c) else ""
                                            for c in curves) + "\n")

    print(f"\nTotal experiment time: {experiment_time:.1f} s")
    print(f"\nResults written to {dest}:")
    for file in sorted(dest.iterdir()):
        print(f"  {file.name:28s} {file.stat().st_size / 1024:8.1f} KB")


if __name__ == "__main__":
    main()
