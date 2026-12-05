import json, random, time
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
    """Train one model for the current TASK. Returns a dict of curves and scores.
    val_score is what optimizers see; test_score is for final reporting only."""
    if TASK == "sst2":
        return _run_trial_sst2(cfg, seed=seed)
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

_SST2_DATA = None
_SST2_SPLIT_SEED = 0          # fixed sample, independent of the trial's seed

def _load_sst2_data():
    global _SST2_DATA
    if _SST2_DATA is None:
        from datasets import load_dataset
        ds = load_dataset("stanfordnlp/sst2")
        train_n = int(os.environ.get("SST2_TRAIN_N", 8000))
        val_n = int(os.environ.get("SST2_VAL_N", 2000))
        train_full = ds["train"]
        idx = list(range(len(train_full)))
        random.Random(_SST2_SPLIT_SEED).shuffle(idx)
        train_split = train_full.select(idx[:train_n])
        val_split = train_full.select(idx[train_n:train_n + val_n])
        test_split = ds["validation"]            # GLUE validation split (872) = our TEST set
        _SST2_DATA = (train_split, val_split, test_split)
    return _SST2_DATA


def _sst2_device():
    import torch
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _sst2_loader(tokenizer, split, batch_size, shuffle, device):
    import torch
    from torch.utils.data import DataLoader

    enc = tokenizer(list(split["sentence"]), truncation=True, max_length=64,
                    padding="max_length", return_tensors="pt")
    labels = torch.tensor(split["label"])

    def collate(items):
        idxs = torch.tensor(items)
        return {"input_ids": enc["input_ids"][idxs].to(device),
                "attention_mask": enc["attention_mask"][idxs].to(device),
                "labels": labels[idxs].to(device)}

    return DataLoader(range(len(split)), batch_size=batch_size, shuffle=shuffle, collate_fn=collate)


def _run_trial_sst2(cfg, seed=0):
    """Fine-tune DistilBERT on a fixed SST-2 sample. Returns curves + scores.
    val_score is what optimizers see; test_score is for final reporting only."""
    # XGBoost (imported above, always) and PyTorch each bring their own OpenMP
    # runtime; sharing one process at batch_size >= 64 segfaults without this.
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import random as _random
    import numpy as np
    import torch
    from transformers import (AutoTokenizer, DistilBertConfig,
                              DistilBertForSequenceClassification, get_scheduler)

    train_split, val_split, test_split = _load_sst2_data()
    start = time.time()

    _random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = _sst2_device()
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    config = DistilBertConfig.from_pretrained(
        "distilbert-base-uncased", num_labels=2,
        dropout=float(cfg["dropout"]), attention_dropout=float(cfg["attention_dropout"]),
        seq_classif_dropout=float(cfg["seq_classif_dropout"]), activation=cfg["activation"])
    model = DistilBertForSequenceClassification.from_pretrained(
        "distilbert-base-uncased", config=config).to(device)

    batch_size = int(cfg["batch_size"])
    epochs = int(cfg["epochs"])
    train_loader = _sst2_loader(tokenizer, train_split, batch_size, True, device)
    val_loader = _sst2_loader(tokenizer, val_split, batch_size, False, device)
    test_loader = _sst2_loader(tokenizer, test_split, batch_size, False, device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["learning_rate"]),
                                  weight_decay=float(cfg["weight_decay"]))
    total_steps = epochs * len(train_loader)
    scheduler = get_scheduler("linear", optimizer=optimizer, num_warmup_steps=0,
                              num_training_steps=total_steps)
    log_every = max(1, total_steps // 20)

    train_steps, train_loss = [], []
    epoch_log, val_loss_log, val_acc_log = [], [], []
    step = 0
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            step += 1
            out = model(**batch)
            out.loss.backward()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            if step % log_every == 0 or step == total_steps:
                train_steps.append(step)
                train_loss.append(round(out.loss.item(), 4))

        model.eval()
        loss_sum, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for batch in val_loader:
                out = model(**batch)
                n = batch["labels"].size(0)
                loss_sum += out.loss.item() * n
                correct += (out.logits.argmax(-1) == batch["labels"]).sum().item()
                total += n
        epoch_log.append(epoch)
        val_loss_log.append(round(loss_sum / total, 4))
        val_acc_log.append(round(correct / total, 4))

    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for batch in test_loader:
            out = model(**batch)
            correct += (out.logits.argmax(-1) == batch["labels"]).sum().item()
            total += batch["labels"].size(0)
    test_acc = round(correct / total, 4)

    return {
        "train_steps": train_steps, "train_loss": train_loss,
        "epoch": epoch_log, "val_loss": val_loss_log, "val_accuracy": val_acc_log,
        "val_score": val_acc_log[-1], "test_score": test_acc,
        "total_time_s": round(time.time() - start, 2),
    }


if __name__ == "__main__":
    cfg = json.load(open("config.json"))
    seed = int(os.environ.get("SEED", 0))
    logs = run_trial(cfg, seed=seed)
    test = logs.pop("test_score", None)             # keep out of anything the LLM can read
    json.dump(logs, open("logs.json", "w"), indent=2)
    if test is not None:
        json.dump({"test_score": test}, open("test_score.json", "w"))
    print(f"Training finished. Final validation R2 = {logs['val_score']}")