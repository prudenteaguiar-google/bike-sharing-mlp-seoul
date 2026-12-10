"""
Reading and validation of the training parameter file.

Why a file
----------
Before, the parameters lived as constants in the code and as command-line
arguments. Changing the configuration required editing the script or typing a
long line. With the file, the experiment configuration is declared in a
single place, readable and versionable -- and the report can record where each
value came from.

Precedence (from weakest to strongest)
--------------------------------------
    1. default defined here, in SPEC
    2. value read from the parameter file
    3. command-line argument

So the file is the normal configuration of the experiment, and the command line
serves to vary one value on the spot without editing anything -- useful for sweeps
of the kind "run again, only changing the rate".

File format
-----------
One assignment per line, with # starting a comment:

    # comment
    epochs = 500
    rate = 0.10
    hidden = auto       # auto = ceiling of (inputs+outputs)/2

Unknown keys and invalid values stop the run with an explicit
message, instead of being silently ignored -- a parameter with a typo
that slipped through would produce a different experiment from the one the
file appears to describe.
"""

from pathlib import Path
from typing import Any, Callable, NamedTuple

ROOT = Path(__file__).parent
DEFAULT_FILE = "params_exp01_A.txt"


class Param(NamedTuple):
    """Specification of a parameter: how to convert, validate and describe it."""
    type: Callable[[str], Any]
    default: Any
    help: str
    check: Callable[[Any], bool] = lambda v: True
    error: str = "invalid value"


def _int_or_auto(v: str) -> Any:
    """Accepts an integer or the word 'auto'."""
    s = str(v).strip().lower()
    if s in ("auto", "automatic", ""):
        return "auto"
    return int(s)


def _float_or_auto(v: str) -> Any:
    """Accepts a real number or the word 'auto'."""
    s = str(v).strip().lower()
    return "auto" if s in ("auto", "") else float(s)


def _text_or_auto(v: str) -> Any:
    s = str(v).strip()
    return "auto" if s.lower() in ("auto", "") else s


# ============================================================================
# SPEC -- single source of truth for the training parameters
# ============================================================================
SPEC: dict[str, Param] = {
    "data": Param(
        str, "processed_data",
        "folder with the preprocessing files"),
    "output": Param(
        _text_or_auto, "auto",
        "results folder (auto = derived from 'data')"),

    "k": Param(
        int, 10, "number of cross-validation folds",
        lambda v: v >= 2, "must be >= 2"),
    "runs": Param(
        int, 10, "independent runs per fold",
        lambda v: v >= 1, "must be >= 1"),

    "hidden": Param(
        _int_or_auto, "auto",
        "neurons in the hidden layer (auto = ceiling of (inputs+outputs)/2)",
        lambda v: v == "auto" or v >= 1, "must be 'auto' or an integer >= 1"),

    "epochs": Param(
        int, 500, "maximum number of epochs per run",
        lambda v: v >= 1, "must be >= 1"),
    "rate": Param(
        float, 0.10, "learning rate",
        lambda v: v > 0, "must be > 0"),
    "momentum": Param(
        float, 0.90, "momentum rate (0 = no momentum)",
        lambda v: 0.0 <= v < 1.0, "must be in [0, 1)"),
    "min_error": Param(
        float, 0.001, "stops training when the training error reaches this value",
        lambda v: v >= 0, "must be >= 0"),
    "batch": Param(
        int, 16, "mini-batch size (1 = pure stochastic)",
        lambda v: v >= 1, "must be >= 1"),

    "seed": Param(
        int, 100, "base seed; run i of fold f uses seed + f*1000 + i"),

    # added in this work (exp13); without the key, a single hidden layer
    "hidden2": Param(
        int, 0, "neurons in the SECOND hidden layer (0 = network with one hidden layer)",
        lambda v: v >= 0, "must be >= 0"),

    # added in this work (exp12); without the key, a single network for all hours
    "experts": Param(
        str, "no", "committee of experts: no, or working_day (one network for working "
                   "days and another for weekends and holidays)",
        lambda v: v in ("no", "working_day"), "must be 'no' or 'working_day'"),

    # added in this work (exp11); without the key, trains a fixed 'epochs' epochs
    "early_stopping": Param(
        str, "no", "early stopping: no, weights (keeps the weights of the best "
                   "epoch on the monitor) or epochs (retrains with everything up to the best epoch)",
        lambda v: v in ("no", "weights", "epochs"), "must be 'no', 'weights' or 'epochs'"),
    "patience": Param(
        int, 100, "epochs without improvement on the monitor before stopping",
        lambda v: v >= 1, "must be >= 1"),
    "monitor_frac": Param(
        float, 0.10, "final (most recent) fraction of the training set used as monitor",
        lambda v: 0.0 < v < 0.5, "must be in (0; 0.5)"),

    # added in this work (exp04); without the key, the network predicts the level
    "target": Param(
        str, "level", "what the network predicts: level (cnt), change_168h "
                      "(log(1+cnt) - log(1+cnt 168 h earlier)) or relative_168h "
                      "(log(1+cnt) - log(1+mean of the previous 168 h), exp15)",
        lambda v: v in ("level", "change_168h", "relative_168h"),
        "must be 'level', 'change_168h' or 'relative_168h'"),

    # added in this work (exp16); without the key, the scale.txt value applies (0.9)
    "target_max": Param(
        _float_or_auto, "auto", "normalized value of the LARGEST training target (auto = "
                                "the one in scale.txt, 0.9); smaller = more headroom under the sigmoid ceiling",
        lambda v: v == "auto" or 0.1 < v < 1.0, "must be 'auto' or a real number in (0.1; 1)"),

    # added in this work (exp18); without the key, uses all inputs
    "remove": Param(
        str, "none", "input groups (or columns) removed before training, "
                     "comma-separated; groups in 03_train_network.INPUT_GROUPS",
        lambda v: bool(v.strip()), "cannot be empty (use 'none')"),

    # added in this work (exp03); without the key, the MLP applies
    "network": Param(
        str, "mlp", "network type: mlp, elman (recurrent, context layer), "
                    "elm or rbf (closed form, exp14) or lstm (PyTorch, exp19)",
        lambda v: v in ("mlp", "elman", "elm", "rbf", "lstm"),
        "must be 'mlp', 'elman', 'elm', 'rbf' or 'lstm'"),

    # added in this work (exp19); only used by the lstm
    "window": Param(
        int, 24, "hours of the LSTM input sequence (ending at the predicted hour)",
        lambda v: v >= 1, "must be >= 1"),

    # added in this work (exp14); only used by elm and rbf
    "ridge": Param(
        float, 0.001, "lambda of the ridge regression in the output of the ELM and the RBF",
        lambda v: v >= 0, "must be >= 0"),

    # added in this work (exp02); without the key, the original network applies
    "output_activation": Param(
        str, "sigmoid", "activation of the output neuron: sigmoid or linear",
        lambda v: v in ("sigmoid", "linear"), "must be 'sigmoid' or 'linear'"),
}

# accepts the hyphenated name in the file, as on the command line
ALIASES = {"min-error": "min_error"}


# ============================================================================
# READING
# ============================================================================
def read_file(path: Path) -> dict[str, Any]:
    """Reads the parameter file. Raises an error on an invalid key or value."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Parameter file not found: {path}\n"
            f"  Create it (see {DEFAULT_FILE} in the project) or point to another "
            f"with --params.")

    values: dict[str, Any] = {}
    problems: list[str] = []

    for line_no, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1):
        # removes comment and spaces; an empty line is ignored
        text = line.split("#", 1)[0].strip()
        if not text:
            continue

        if "=" not in text:
            problems.append(f"line {line_no}: expected 'key = value', "
                            f"found {text!r}")
            continue

        key, raw = (p.strip() for p in text.split("=", 1))
        key = ALIASES.get(key.lower(), key.lower())

        if key not in SPEC:
            known = ", ".join(sorted(SPEC))
            problems.append(f"line {line_no}: unknown parameter "
                            f"{key!r}\n    known: {known}")
            continue
        if key in values:
            problems.append(f"line {line_no}: {key!r} defined more than once")
            continue

        spec = SPEC[key]
        try:
            value = spec.type(raw)
        except (ValueError, TypeError):
            problems.append(f"line {line_no}: {key} = {raw!r} is not a "
                            f"valid {spec.type.__name__}")
            continue

        if not spec.check(value):
            problems.append(f"line {line_no}: {key} = {raw!r} -- {spec.error}")
            continue

        values[key] = value

    if problems:
        raise ValueError(
            f"Errors in {path.name}:\n  " + "\n  ".join(problems))

    return values


def resolve(cli: dict[str, Any], path: Path
            ) -> tuple[dict[str, Any], dict[str, str]]:
    """Combines default, file and command line.

    `cli` must contain None for the parameters the user did not pass.
    Returns (final values, origin of each value).
    """
    from_file = read_file(path)

    values: dict[str, Any] = {}
    origin: dict[str, str] = {}

    for key, spec in SPEC.items():
        if cli.get(key) is not None:
            values[key] = spec.type(cli[key]) if isinstance(cli[key], str) \
                else cli[key]
            origin[key] = "command line"
            if not spec.check(values[key]):
                raise ValueError(f"--{key.replace('_', '-')}: {spec.error}")
        elif key in from_file:
            values[key] = from_file[key]
            origin[key] = "file"
        else:
            values[key] = spec.default
            origin[key] = "default"

    return values, origin


def add_arguments(parser) -> None:
    """Registers one command-line argument for each parameter.

    All with default=None, so that resolve() can tell "not given" apart from
    "given with the value that happens to be the default".
    """
    parser.add_argument(
        "--params", default=DEFAULT_FILE,
        help=f"training parameter file")
    for key, spec in SPEC.items():
        parser.add_argument(
            f"--{key.replace('_', '-')}", dest=key, default=None,
            help=f"{spec.help} (file: {spec.default})")


def file_path(value: str) -> Path:
    """Resolves the path of the parameter file relative to the project root."""
    c = Path(value)
    return c if c.is_absolute() else ROOT / c


# ============================================================================
# PRESENTATION
# ============================================================================
def summary_lines(values: dict[str, Any], origin: dict[str, str],
                  path: Path, width: int = 24) -> list[str]:
    """Parameters and the provenance of each one, for screen and report."""
    labels = {
        "data": "Data folder",
        "output": "Results folder",
        "k": "Folds (k)",
        "runs": "Runs per fold",
        "hidden": "Hidden neurons",
        "epochs": "Epochs (maximum)",
        "rate": "Learning rate",
        "momentum": "Momentum",
        "min_error": "Minimum error (stop)",
        "batch": "Batch size",
        "seed": "Base seed",
        "output_activation": "Output activation",
        "network": "Neural network",
        "window": "LSTM window (h)",
        "target": "Network target",
        "target_max": "Normalized max target",
        "remove": "Removed inputs",
        "hidden2": "2nd hidden neurons",
        "ridge": "Regularization (ridge)",
        "experts": "Experts",
        "early_stopping": "Early stopping",
        "patience": "Patience (epochs)",
        "monitor_frac": "Monitor fraction",
    }
    lines = [f"Parameter file.........: {path.name}"]
    for key in SPEC:
        lab = labels.get(key, key)
        mark = "" if origin[key] == "file" else f"   [{origin[key]}]"
        lines.append(f"{lab + '.' * max(1, width - len(lab))}: "
                     f"{values[key]}{mark}")
    return lines
