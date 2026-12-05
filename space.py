import math, random
from task import TASK, USE_TEST, ANON

SPACE = {
    "max_depth":        {"type": "int",   "low": 3,    "high": 11,  "log": False,
                         "desc": "Max depth of each tree. Higher = more complex model, more overfitting risk."},
    "learning_rate":    {"type": "float", "low": 1e-3, "high": 1.0, "log": True,
                         "desc": "Step size per tree. Small = slow but stable (needs more trees). Large = fast but can overshoot."},
    "min_child_weight": {"type": "int",   "low": 1,    "high": 10,  "log": False,
                         "desc": "Min data weight in a leaf. Higher = more conservative trees."},
    "subsample":        {"type": "float", "low": 0.5,  "high": 1.0, "log": False,
                         "desc": "Fraction of rows used per tree. Lower adds randomness and reduces overfitting."},
    "colsample_bytree": {"type": "float", "low": 0.5,  "high": 1.0, "log": False,
                         "desc": "Fraction of features used per tree. Lower reduces overfitting."},
    "n_estimators":     {"type": "int",   "low": 100,  "high": 500, "log": False,
                         "desc": "Number of trees. More trees fit training data more closely."},
    "gamma":            {"type": "float", "low": 0.0,  "high": 0.5, "log": False,
                         "desc": "Min loss reduction needed to split a node. Higher = simpler trees."},
    "reg_alpha":        {"type": "float", "low": 0.0,  "high": 1.0, "log": False,
                         "desc": "L1 regularization on leaf weights."},
    "reg_lambda":       {"type": "float", "low": 0.0,  "high": 1.0, "log": False,
                         "desc": "L2 regularization on leaf weights."},
}

DEFAULTS = {
    "max_depth": 6, "learning_rate": 0.1, "min_child_weight": 1,
    "subsample": 1.0, "colsample_bytree": 1.0, "n_estimators": 300,
    "gamma": 0.0, "reg_alpha": 0.0, "reg_lambda": 1.0,
}


def clip_to_space(raw):
    """Validate one LLM proposal. Returns (clean_config, notes).
    notes is a list of strings describing every fix (empty list = proposal was fine)."""
    clean, notes = {}, []
    if not isinstance(raw, dict):
        return dict(DEFAULTS), ["proposal was not a dict -> all defaults"]

    for name, s in SPACE.items():
        v = raw.get(name)
        if v is None:
            clean[name] = DEFAULTS[name]
            notes.append(f"{name}: missing -> default {DEFAULTS[name]}")
            continue
        try:
            v = float(v)                      # accepts 6, 6.0, "6"
        except (TypeError, ValueError):
            clean[name] = DEFAULTS[name]
            notes.append(f"{name}: unparseable {v!r} -> default")
            continue
        if math.isnan(v) or math.isinf(v):
            clean[name] = DEFAULTS[name]
            notes.append(f"{name}: nan/inf -> default")
            continue

        c = min(max(v, s["low"]), s["high"])  # clamp into range
        if c != v:
            notes.append(f"{name}: {v} out of range [{s['low']}, {s['high']}] -> {c}")
        if s["type"] == "int":
            c = int(round(c))
        clean[name] = c

    for k in raw:
        if k not in SPACE:
            notes.append(f"{k}: unknown HP ignored")
    return clean, notes


def sample_random(rng=None):
    """Draw one random valid config (log-uniform where marked)."""
    rng = rng or random.Random()
    cfg = {}
    for name, s in SPACE.items():
        if s["log"]:
            v = math.exp(rng.uniform(math.log(s["low"]), math.log(s["high"])))
        else:
            v = rng.uniform(s["low"], s["high"])
        cfg[name] = int(round(v)) if s["type"] == "int" else round(v, 5)
    return cfg


_SPLIT = ("Split: 60% train / 20% validation / 20% test. You only see train and validation results."
          if USE_TEST else "Split: 80% train / 20% validation. You only see train and validation results.")

DATASET_TEXT = {
    "california": """California Housing regression dataset: 20,640 samples, 8 numeric features
(median income, house age, rooms, etc.). Target: median house value.
""" + _SPLIT,
    "housing_price": """Housing Price Prediction regression dataset: 50,000 samples, 5 input columns
(SquareFeet, Bedrooms, Bathrooms, YearBuilt, Neighborhood), which become 7 numeric model inputs after
one-hot encoding Neighborhood (Rural/Suburb/Urban). Target: Price, in units of $100,000.
""" + _SPLIT,
}

# same facts minus anything that names the dataset or its columns
ANON_TEXT = {
    "california": "Tabular regression dataset: 20,640 samples, 8 numeric features. Target: a continuous value.\n" + _SPLIT,
    "housing_price": "Tabular regression dataset: 50,000 samples, 7 numeric features (3 of them are one-hot columns). Target: a continuous value.\n" + _SPLIT,
}


def build_background():
    """The paper's background information B, as plain text for the Creator prompt."""
    hp_lines = "\n".join(
        f"- {n} ({s['type']}, range [{s['low']}, {s['high']}]"
        f"{', log scale' if s['log'] else ''}): {s['desc']}"
        for n, s in SPACE.items()
    )
    return f"""## Dataset information
{(ANON_TEXT if ANON else DATASET_TEXT)[TASK]}

## Model information
XGBoost regressor (gradient-boosted decision trees, hist tree method).
Training curves (train RMSE and validation RMSE) are logged every 10 boosting rounds.

## Optimization goal
Maximize validation R^2 within a budget of 10 trials. Higher is better.

## Hyperparameters you can tune (stay inside these ranges)
{hp_lines}
"""


