import math, os, random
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

# ---------------- sst2 (DistilBERT text classification, paper Table 2) ----------------
SST2_SPACE = {
    "learning_rate":       {"type": "float", "low": 1e-6, "high": 1e-2, "log": True,
                            "desc": "AdamW learning rate."},
    "epochs":              {"type": "int",   "low": 1,    "high": 4,    "log": False,
                            "desc": "Number of training epochs."},
    "dropout":             {"type": "float", "low": 0.0,  "high": 0.5,  "log": False,
                            "desc": "Dropout probability in the DistilBERT transformer layers."},
    "attention_dropout":   {"type": "float", "low": 0.0,  "high": 0.5,  "log": False,
                            "desc": "Dropout probability in the attention layers."},
    "seq_classif_dropout": {"type": "float", "low": 0.0,  "high": 0.5,  "log": False,
                            "desc": "Dropout probability in the classification head."},
    "batch_size":          {"type": "ord",   "choices": [8, 16, 32, 64, 128],
                            "desc": "Training batch size."},
    "activation":          {"type": "cat",   "choices": ["gelu", "relu", "silu"],
                            "desc": "Activation function in the transformer feed-forward layers."},
    "weight_decay":        {"type": "float", "low": 1e-6, "high": 0.1,  "log": True,
                            "desc": "L2 weight decay for AdamW."},
}

SST2_DEFAULTS = {
    "learning_rate": 5e-5, "epochs": 2, "dropout": 0.1, "attention_dropout": 0.1,
    "seq_classif_dropout": 0.2, "batch_size": 32, "activation": "gelu", "weight_decay": 0.01,
}

SPACE_BY_TASK = {"california": SPACE, "housing_price": SPACE, "sst2": SST2_SPACE}
DEFAULTS_BY_TASK = {"california": DEFAULTS, "housing_price": DEFAULTS, "sst2": SST2_DEFAULTS}
SPACE = SPACE_BY_TASK[TASK]
DEFAULTS = DEFAULTS_BY_TASK[TASK]


def clip_to_space(raw):
    """Validate one LLM proposal. Returns (clean_config, notes).
    notes is a list of strings describing every fix (empty list = proposal was fine)."""
    clean, notes = {}, []
    if not isinstance(raw, dict):
        return dict(DEFAULTS), ["proposal was not a dict -> all defaults"]

    for name, s in SPACE.items():
        v = raw.get(name)

        if s["type"] == "cat":
            if v is None:
                clean[name] = DEFAULTS[name]
                notes.append(f"{name}: missing -> default {DEFAULTS[name]}")
                continue
            vs = str(v).strip().lower()
            match = next((c for c in s["choices"] if c.lower() == vs), None)
            if match is None:
                clean[name] = DEFAULTS[name]
                notes.append(f"{name}: unrecognized {v!r} -> default {DEFAULTS[name]}")
            else:
                clean[name] = match
            continue

        if s["type"] == "ord":
            if v is None:
                clean[name] = DEFAULTS[name]
                notes.append(f"{name}: missing -> default {DEFAULTS[name]}")
                continue
            try:
                vf = float(v)
            except (TypeError, ValueError):
                clean[name] = DEFAULTS[name]
                notes.append(f"{name}: unparseable {v!r} -> default")
                continue
            if math.isnan(vf) or math.isinf(vf):
                clean[name] = DEFAULTS[name]
                notes.append(f"{name}: nan/inf -> default")
                continue
            nearest = min(s["choices"], key=lambda c: abs(c - vf))
            if nearest != vf:
                notes.append(f"{name}: {vf} not in allowed set {s['choices']} -> nearest {nearest}")
            clean[name] = type(s["choices"][0])(nearest)
            continue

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
        if s["type"] in ("cat", "ord"):
            cfg[name] = rng.choice(s["choices"])
            continue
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
    "sst2": f"""SST-2 sentiment classification dataset (binary: positive/negative). A fixed random
sample of {os.environ.get("SST2_TRAIN_N", 8000)} training and {os.environ.get("SST2_VAL_N", 2000)}
validation sentences is drawn from the GLUE SST-2 train split (same sample every trial). The official
GLUE validation split (872 sentences) is held out as the test set. You only see train and validation results.""",
}

# same facts minus anything that names the dataset or its columns
ANON_TEXT = {
    "california": "Tabular regression dataset: 20,640 samples, 8 numeric features. Target: a continuous value.\n" + _SPLIT,
    "housing_price": "Tabular regression dataset: 50,000 samples, 7 numeric features (3 of them are one-hot columns). Target: a continuous value.\n" + _SPLIT,
    "sst2": f"""Binary text classification dataset. A fixed random sample of {os.environ.get("SST2_TRAIN_N", 8000)}
training and {os.environ.get("SST2_VAL_N", 2000)} validation examples is drawn from a larger pool (same
sample every trial). A separate held-out test set of 872 examples exists. You only see train and validation results.""",
}

MODEL_INFO = {
    "california": "XGBoost regressor (gradient-boosted decision trees, hist tree method).\n"
                  "Training curves (train RMSE and validation RMSE) are logged every 10 boosting rounds.",
    "housing_price": "XGBoost regressor (gradient-boosted decision trees, hist tree method).\n"
                      "Training curves (train RMSE and validation RMSE) are logged every 10 boosting rounds.",
    "sst2": "DistilBERT (distilbert-base-uncased) fine-tuned for sequence classification.\n"
            "Training loss is logged about 20 times per run; validation loss and accuracy are logged once per epoch.",
}

OPTIM_GOAL = {
    "california": "Maximize validation R^2 within a budget of 10 trials. Higher is better.",
    "housing_price": "Maximize validation R^2 within a budget of 10 trials. Higher is better.",
    "sst2": "Maximize validation accuracy within a budget of 10 trials. Higher is better.",
}


def _hp_line(n, s):
    if s["type"] in ("cat", "ord"):
        kind = "categorical" if s["type"] == "cat" else "ordinal"
        return f"- {n} ({kind}, choices {s['choices']}): {s['desc']}"
    return (f"- {n} ({s['type']}, range [{s['low']}, {s['high']}]"
            f"{', log scale' if s['log'] else ''}): {s['desc']}")


def build_background():
    """The paper's background information B, as plain text for the Creator prompt."""
    hp_lines = "\n".join(_hp_line(n, s) for n, s in SPACE.items())
    return f"""## Dataset information
{(ANON_TEXT if ANON else DATASET_TEXT)[TASK]}

## Model information
{MODEL_INFO[TASK]}

## Optimization goal
{OPTIM_GOAL[TASK]}

## Hyperparameters you can tune (stay inside these ranges)
{hp_lines}
"""
