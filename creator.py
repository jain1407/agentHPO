import json, os, re
from llm import llm
from space import build_background, SPACE
from task import TASK

SYSTEM = ("You are an expert machine learning engineer tuning DistilBERT fine-tuning "
          "hyperparameters. Reply with JSON only."
          if TASK == "sst2" else
          "You are an expert machine learning engineer tuning XGBoost "
          "hyperparameters. Reply with JSON only.")


def format_history(L, mode):
    """What the Creator sees from past trials (methods C/D/E). Never uses test_score."""
    if not L:
        return "No trials yet. Propose a sensible starting configuration."
    blocks = []
    for i, rec in enumerate(L, 1):
        lines = [f"### Trial {i}", f"Hyperparameters: {json.dumps(rec['hps'])}"]
        if mode == "full":
            lines.append(f"Your rationale then: {rec['rationale']}")
        if mode in ("curves", "full"):
            lines.append("Training curves:\n" + rec["curves"])
        if mode == "full":
            lines.append("Analysis: " + rec["analysis"])
        label = "Validation accuracy" if TASK == "sst2" else "Validation R^2"
        lines.append(f"{label}: {rec['val_score']}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def parse_json(text):
    try:
        return json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                pass
    return None


# ---------------- original JSON Creator (default) ----------------
def _avoid_note(avoid):
    if not avoid:
        return ""
    return ("\nNOTE: your previous proposal " + json.dumps(avoid) +
            " was already tested in an earlier trial. Propose a configuration that is clearly different.\n")


def create_json(L, mode="full", seed=0, n_trials=10, attempt=0, avoid=None):
    t = len(L) + 1
    best = max((r["val_score"] for r in L), default=None)
    if TASK == "sst2":
        best_line = f"Best validation accuracy so far: {best}." if best is not None else ""
        prompt = f"""{build_background()}
## History of previous trials
{format_history(L, mode)}

## Your task
This is trial {t} of {n_trials}. {best_line}
Propose the next hyperparameters to maximize validation accuracy. Stay inside the
ranges and try something different from earlier trials.{_avoid_note(avoid)}
Reply with JSON only, in exactly this format (all 8 hyperparameters):
{{"rationale": "Validation loss rose after epoch 1, so I reduce epochs and add dropout.",
  "hyperparameters": {{"learning_rate": 3e-5, "epochs": 2, "dropout": 0.2,
    "attention_dropout": 0.1, "seq_classif_dropout": 0.2, "batch_size": 32,
    "activation": "gelu", "weight_decay": 0.01}}}}
Use your own values, not these."""
    else:
        best_line = f"Best validation R^2 so far: {best}." if best is not None else ""
        prompt = f"""{build_background()}
## History of previous trials
{format_history(L, mode)}

## Your task
This is trial {t} of {n_trials}. {best_line}
Propose the next hyperparameters to maximize validation R^2. Stay inside the
ranges and try something different from earlier trials.{_avoid_note(avoid)}
Reply with JSON only, in exactly this format (all 9 hyperparameters, numeric values):
{{"rationale": "Train/val gap is large, so I reduce depth and add regularization.",
  "hyperparameters": {{"max_depth": 5, "learning_rate": 0.05, "min_child_weight": 3,
    "subsample": 0.8, "colsample_bytree": 0.8, "n_estimators": 400,
    "gamma": 0.1, "reg_alpha": 0.5, "reg_lambda": 0.8}}}}
Use your own values, not these."""
    text = llm(prompt, system=SYSTEM, json_mode=True, temperature=1.0,
               seed=seed * 1000 + t + attempt * 200)
    info = {"saw_history": len(L) > 0, "tool_calls": 0}
    obj = parse_json(text)
    if not isinstance(obj, dict):
        return None, "PARSE FAILURE: " + text[:200], info
    return obj.get("hyperparameters", obj), str(obj.get("rationale", "")), info


# ---------------- paper Creator (Appendix A.5, ReAct) ----------------
A5_TEMPLATE = """You are a task creation AI expert in machine learning that required to optimize the model's hyperparameter settings to accomplish the final objective. To achieve this, you need to check the previous hyperparameter tuning plan and completed tasks results. Based on this information, generate a new sub-task for the task execution agent that can solve the sub-task.
Below is the basic information about the experimental settings:
{background}
To accomplish the task, you have access to the following tools:
Name: "LoadHistoricalTrainingLogs"
Description: "This tool is designed for easily loading and reviewing model training logs. It automatically accesses records of loss and accuracy metrics from different hyper-parameter settings."

Format your response as follows:
Objective: Define the final goal
Thought: Describe your reasoning process
Action: Specify the action to take; valid actions are 'Final Answer' or LoadHistoricalTrainingLogs
Action Input: Input for the action
Observation: Outcome of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: The proposed hyper-parameters for the task

Analyze the completed tasks and their outcomes. Propose a new task focused on unexplored hyperparameter spaces or optimization techniques to methodically reach the final objective. The task executor will adjust hyperparameters and run the training script. Ensure your proposed hyperparameters are distinct from those previously tested, and state your recommendation as the 'Final Answer'.
Objective: {optim_goal}
Thought:"""


def parse_final_answer(text):
    """Final Answer may be JSON or lines like 'max_depth: 6'. Returns dict or None."""
    obj = parse_json(text)
    if isinstance(obj, dict):
        return obj.get("hyperparameters", obj)
    found = {}
    for name, s in SPACE.items():
        if s["type"] == "cat":
            m = re.search(rf"{name}[\"'`*\s]*[:=]\s*[\"']?([A-Za-z_]+)", text)
            if m and m.group(1).lower() in [c.lower() for c in s["choices"]]:
                found[name] = m.group(1)
            continue
        m = re.search(rf"{name}[\"'`*\s]*[:=]\s*[\"']?(-?\d+\.?\d*(?:[eE][-+]?\d+)?)", text)
        if m:
            found[name] = float(m.group(1))
    return found or None


def _final_answer(text):
    """Return the answer part if the model gave one. The 8B model often writes
    'Action: Final Answer' + 'Action Input: {...}' instead of 'Final Answer: {...}'."""
    if "Final Answer:" in text:
        return text.split("Final Answer:", 1)[1].strip()
    m = re.search(r"Action:\s*\**\s*Final Answer\**\s*\nAction Input:\s*(.*)", text, re.S)
    return m.group(1).strip() if m else None


def create_paper(L, mode="full", seed=0, n_trials=10, max_steps=4, attempt=0, avoid=None):
    t = len(L) + 1
    objective = ("Tuning the hyperparameters of a DistilBERT text classification model to maximize the validation accuracy."
                 if TASK == "sst2" else
                 "Tuning the hyperparameters of an XGBoost regression model to maximize the validation R^2.")
    head = A5_TEMPLATE.format(background=build_background() + _avoid_note(avoid), optim_goal=objective)
    scratch, thoughts = "", []          # thoughts = only what the model wrote, no tool output
    info = {"saw_history": False, "tool_calls": 0}
    base = seed * 1000 + t * 10 + attempt * 200
    for step in range(max_steps):
        text = llm(head + scratch, system="", json_mode=False, temperature=1.0,
                   seed=base + step, stop=["Observation:"])
        thoughts.append(text.strip())
        answer = _final_answer(text)
        if answer is not None:
            hps = parse_final_answer(answer)
            if hps is None:
                return None, "PARSE FAILURE: " + answer[:200], info
            return hps, "\n".join(thoughts)[-1500:], info
        m = re.search(r"Action:\s*(.+?)\s*\nAction Input:\s*(.*)", text, re.S)
        if m and "LoadHistoricalTrainingLogs" in m.group(1):
            info["tool_calls"] += 1
            if info["tool_calls"] == 1:
                obs = format_history(L, mode)       # the tool: mode decides what it shows
                info["saw_history"] = len(L) > 0
            else:                                   # it kept calling the tool and never answered
                obs = ("You already loaded the logs above. Do not load them again. "
                       f"Now give your 'Final Answer:' with all {len(SPACE)} hyperparameters as JSON.")
        else:
            obs = ("Use 'Action: LoadHistoricalTrainingLogs' to see past trials, "
                   f"or give your 'Final Answer:' with all {len(SPACE)} hyperparameters.")
        scratch += text.rstrip() + f"\nObservation: {obs}\nThought:"
    # out of steps: force an answer
    text = llm(head + scratch + f" I must now give the Final Answer with all {len(SPACE)} hyperparameters.\nFinal Answer:",
               system="", json_mode=False, temperature=1.0,
               seed=base + 9, stop=["Observation:"])
    thoughts.append("Final Answer: " + text.strip())
    hps = parse_final_answer(text)
    return (hps, "\n".join(thoughts)[-1500:], info) if hps else (None, "PARSE FAILURE: no final answer", info)


def create(L, mode="full", seed=0, n_trials=10, attempt=0, avoid=None):
    """Returns (raw_hps or None, rationale, info)."""
    if os.environ.get("CREATOR", "json") == "paper":
        return create_paper(L, mode, seed, n_trials, attempt=attempt, avoid=avoid)
    return create_json(L, mode, seed, n_trials, attempt=attempt, avoid=avoid)
