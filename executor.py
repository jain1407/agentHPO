import json, os, re, subprocess, sys
from train import run_trial
from space import clip_to_space
from react import run_react
from task import TASK


def _format_curves_sst2(logs):
    lines = [f"step {s}: train_loss={l}" for s, l in zip(logs["train_steps"], logs["train_loss"])]
    lines += [f"epoch {e}: val_loss={vl}, val_accuracy={va}"
              for e, vl, va in zip(logs["epoch"], logs["val_loss"], logs["val_accuracy"])]
    return "\n".join(lines)


def _summarize_rules_sst2(logs):
    """Deterministic analysis of DistilBERT train/val curves."""
    import math
    tl, vl, va = logs["train_loss"], logs["val_loss"], logs["val_accuracy"]
    parts = []

    if any(math.isnan(x) for x in tl + vl) or va[-1] < 0.55:
        parts.append("Divergence detected (NaN loss or accuracy near 50%, close to chance level): "
                      "learning rate likely too high.")

    if tl and vl:
        gap = vl[-1] - tl[-1]
        if gap > 0.15:
            parts.append(f"Large train/val loss gap (final train loss {tl[-1]}, val loss {vl[-1]}): "
                         "model fits training data much better than validation data.")
        elif gap > 0.05:
            parts.append(f"Moderate train/val loss gap (train {tl[-1]}, val {vl[-1]}).")
        else:
            parts.append(f"Small train/val loss gap (train {tl[-1]}, val {vl[-1]}): little overfitting.")

    if len(vl) > 1 and vl[-1] > vl[0]:
        parts.append(f"Validation loss rose over training (from {vl[0]} to {vl[-1]}): overfitting. "
                     "Fewer epochs, lower learning rate, or more dropout may help.")
    elif len(vl) > 1:
        parts.append("Validation loss fell or stayed flat across training: no clear overfitting yet.")

    parts.append(f"Final validation accuracy = {va[-1]}.")
    return " ".join(parts)


def format_curves(logs, step=3):
    """Compact text of the curves for an LLM prompt. Never includes test_score."""
    if TASK == "sst2":
        return _format_curves_sst2(logs)
    r, tr, va = logs["round"], logs["train_rmse"], logs["val_rmse"]
    idx = sorted(set(list(range(0, len(r), step)) + [len(r) - 1]))
    return "\n".join(f"round {r[i]}: train_rmse={tr[i]}, val_rmse={va[i]}" for i in idx)


def summarize_rules(logs):
    """Deterministic analysis of the curves."""
    if TASK == "sst2":
        return _summarize_rules_sst2(logs)
    r, tr, va = logs["round"], logs["train_rmse"], logs["val_rmse"]
    n = len(va)
    best_i = va.index(min(va))
    ratio = va[-1] / max(tr[-1], 1e-9)
    recent = va[-1] - va[max(0, n - 4)]

    parts = []
    if ratio > 1.5:
        parts.append(f"Large train/val gap (final train RMSE {tr[-1]}, val RMSE {va[-1]}, ratio {ratio:.2f}): model fits training data much better than validation data.")
    elif ratio > 1.15:
        parts.append(f"Moderate train/val gap (train {tr[-1]}, val {va[-1]}).")
    else:
        parts.append(f"Small train/val gap (train {tr[-1]}, val {va[-1]}): little overfitting.")

    if best_i < n - 1 and va[-1] - va[best_i] > 0.002:
        parts.append(f"Overfitting: val RMSE was lowest ({va[best_i]}) at round {r[best_i]} and then rose to {va[-1]}. Fewer trees, lower learning rate, or more regularization may help.")
    elif ratio > 2.0 and recent > -0.003:
        parts.append(f"Overfitting: train RMSE keeps falling but val RMSE has stopped improving (best {va[best_i]} at round {r[best_i]}). The model is memorizing the training data. Consider a lower max_depth, lower learning rate, subsample < 1, or more regularization.")
    elif recent < -0.003:
        parts.append(f"Still improving at the end (val RMSE fell {abs(recent):.4f} over the last ~30 rounds): more trees or a higher learning rate may help.")
    else:
        parts.append("Validation RMSE has plateaued by the end of training.")

    parts.append(f"Final validation R^2 = {logs['val_score']}.")
    return " ".join(parts)


def execute(hps, seed=0, llm_fn=None):
    """Rule-based Executor (fixed order of the four tools)."""
    json.dump(hps, open("config.json", "w"), indent=2)
    logs = run_trial(hps, seed=seed)
    json.dump(logs, open("logs.json", "w"), indent=2)
    rule_text = summarize_rules(logs)
    analysis = rule_text
    if llm_fn is not None:
        model_name = "DistilBERT" if TASK == "sst2" else "XGBoost"
        analysis = llm_fn(f"Summarize this {model_name} run in 2-3 sentences.\n"
                          f"Hyperparameters: {json.dumps(hps)}\n"
                          f"Curves:\n{format_curves(logs)}\nNotes: {rule_text}")
    return {"hps": hps, "val_score": logs["val_score"],
            "test_score": logs.get("test_score"),
            "curves": format_curves(logs), "analysis": analysis,
            "rule_analysis": rule_text, "time_s": logs["total_time_s"]}


def execute_llm(hps, seed=0):
    """Paper-style Executor: an LLM chooses tools. Score is read from the file train.py wrote."""
    json.dump(hps, open("config.json", "w"), indent=2)      # starts with the Creator's HPs
    for f in ("logs.json", "test_score.json"):
        if os.path.exists(f):
            os.remove(f)                                    # no stale results
    state = {"trained_cfg": None}

    def load_configs(_):
        return open("config.json").read()

    def write_configs(arg):
        m = re.search(r"\{.*\}", arg, re.S)                 # JSON may be wrapped in text
        if not m:
            return 'Error: input must be a JSON object like {"max_depth": 6}'
        try:
            new = json.loads(m.group(0))
        except Exception as e:
            return f"Error: invalid JSON ({e}). Use double quotes and numbers only."
        new.pop("test_score", None)
        cur = json.load(open("config.json"))
        cur.update(new)
        clean, _ = clip_to_space(cur)
        json.dump(clean, open("config.json", "w"), indent=2)
        return "Config written: " + json.dumps(clean)

    def run_python(_):
        state["trained_cfg"] = json.load(open("config.json"))
        env = dict(os.environ, SEED=str(seed))
        p = subprocess.run([sys.executable, "train.py"], capture_output=True,
                           text=True, env=env, timeout=900)
        return (p.stdout.strip() or p.stderr.strip())[-300:]

    def load_logs(_):
        if not os.path.exists("logs.json"):
            return "No logs yet. Run ExecutePythonFile first."
        logs = json.load(open("logs.json"))
        metric = "accuracy" if TASK == "sst2" else "R^2"
        return format_curves(logs) + f"\nFinal validation {metric} = {logs['val_score']}"

    tools = {
        "LoadConfigs": ("Useful for when you need to loading the model training configs and read the content. The file contains the hyper-parameters that used to define the training details of the model.", load_configs),
        "WriteConfigs": ("Useful for when you need to writing the changed configs into file. Input should be the hyper-parameters that you want to write into the file IN JSON FORMAT. And you should also keep the unchanged Hyperparameter into the file.", write_configs),
        "ExecutePythonFile": ("Useful for when you need to execute the python file to training the model", run_python),
        "LoadTrainingLogs": ("Useful for when you need to loading the model training logs and read the content. The file contains the training logs (loss, accuracy) generated by training.", load_logs),
    }
    task = ("The file config.json already contains the hyperparameters to use, so do NOT rewrite it "
            "unless LoadConfigs shows different values. Steps: 1) LoadConfigs, 2) ExecutePythonFile, "
            "3) LoadTrainingLogs. Then analyze the training trajectory (overfitting or underfitting) "
            "and the final validation result, and give your answer with Final Answer.")

    answer, transcript = run_react(tools, task, seed=seed)

    # verify the model really trained with the intended config; else fall back
    if state["trained_cfg"] != hps or not os.path.exists("logs.json"):
        rec = execute(hps, seed=seed)
        rec["executor_fallback"] = True
        rec["transcript"] = transcript
        return rec

    logs = json.load(open("logs.json"))
    test = (json.load(open("test_score.json"))["test_score"]
            if os.path.exists("test_score.json") else None)
    return {"hps": hps, "val_score": logs["val_score"], "test_score": test,
            "curves": format_curves(logs),
            "analysis": answer if answer else summarize_rules(logs),
            "rule_analysis": summarize_rules(logs),     # ground truth to audit the LLM's analysis against
            "executor_fallback": answer is None,
            "transcript": transcript, "time_s": logs["total_time_s"]}