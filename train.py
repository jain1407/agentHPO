import json, time
import xgboost as xgb
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
import pandas as pd
from task import TASK, USE_TEST

_DATA = None

import os

def _housing_csv():
    if os.path.exists("housing_price_dataset.csv"):      # local copy wins
        return "housing_price_dataset.csv"
    import kagglehub
    folder = kagglehub.dataset_download("muhammadbinimran/housing-price-prediction-data")
    return os.path.join(folder, "housing_price_dataset.csv")

def _load_raw():
    if TASK == "california":
        return fetch_california_housing(return_X_y=True)
    if TASK == "housing_price":
        df = pd.read_csv(_housing_csv())
        y = df["Price"] / 1e5
        X = pd.get_dummies(df.drop(columns=["Price"]), dtype=float)
        return X.values, y.values
    raise ValueError(f"unknown TASK {TASK!r}")

def load_data(split_seed=0):
    global _DATA
    if _DATA is None:
        X, y = _load_raw()
        if USE_TEST:      # 60/20/20
            X_tmp, X_te, y_tmp, y_te = train_test_split(
                X, y, test_size=0.2, random_state=split_seed)
            X_tr, X_val, y_tr, y_val = train_test_split(
                X_tmp, y_tmp, test_size=0.25, random_state=split_seed)
        else:             # 80/20, no test set
            X_tr, X_val, y_tr, y_val = train_test_split(
                X, y, test_size=0.2, random_state=split_seed)
            X_te = y_te = None
        _DATA = (X_tr, y_tr, X_val, y_val, X_te, y_te)
    return _DATA

def run_trial(cfg, seed=0, log_every=10):
    """Train one XGBoost model. Returns a dict of curves and scores.
    val_score is what optimizers see; test_score is for final reporting only."""
    X_tr, y_tr, X_val, y_val, X_te, y_te = load_data()
    start = time.time()
    model = xgb.XGBRegressor(
        n_estimators=int(cfg["n_estimators"]),
        max_depth=int(cfg["max_depth"]),
        learning_rate=float(cfg["learning_rate"]),
        min_child_weight=float(cfg["min_child_weight"]),
        subsample=float(cfg["subsample"]),
        colsample_bytree=float(cfg["colsample_bytree"]),
        gamma=float(cfg["gamma"]),
        reg_alpha=float(cfg["reg_alpha"]),
        reg_lambda=float(cfg["reg_lambda"]),
        eval_metric="rmse",
        tree_method="hist",
        random_state=seed,
        n_jobs=-1,
    )
    model.fit(X_tr, y_tr, eval_set=[(X_tr, y_tr), (X_val, y_val)], verbose=False)
    res = model.evals_result()
    tr_rmse = res["validation_0"]["rmse"]
    val_rmse = res["validation_1"]["rmse"]

    n = len(tr_rmse)
    idx = sorted(set(list(range(0, n, log_every)) + [n - 1]))
    out = {
        "round": idx,
        "train_rmse": [round(tr_rmse[i], 4) for i in idx],
        "val_rmse": [round(val_rmse[i], 4) for i in idx],
        "val_score": round(r2_score(y_val, model.predict(X_val)), 4),
        "total_time_s": round(time.time() - start, 2),
    }
    if X_te is not None:
        out["test_score"] = round(r2_score(y_te, model.predict(X_te)), 4)
    return out

if __name__ == "__main__":
    cfg = json.load(open("config.json"))
    seed = int(os.environ.get("SEED", 0))
    logs = run_trial(cfg, seed=seed)
    test = logs.pop("test_score", None)             # keep out of anything the LLM can read
    json.dump(logs, open("logs.json", "w"), indent=2)
    if test is not None:
        json.dump({"test_score": test}, open("test_score.json", "w"))
    print(f"Training finished. Final validation R2 = {logs['val_score']}")