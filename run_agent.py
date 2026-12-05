import json, os, sys, time
from llm import PROVIDER, MODEL
from creator import create
from space import clip_to_space
from executor import execute, execute_llm
from task import TASK, RESULTS, ANON

EXEC = os.environ.get("EXECUTOR", "rules")      # "rules" (old) or "llm" (new)
CRE = os.environ.get("CREATOR", "json")
MAX_RETRY = int(os.environ.get("MAX_RETRY", 2))  # extra Creator calls after a parse failure or a repeated config
TAG = os.environ.get("RUN_TAG", "")             # e.g. RUN_TAG=v2 so new runs don't mix with old files
OUT = (f"{RESULTS}/{PROVIDER}_{MODEL.replace(':', '-').replace('/', '-')}"
       + ("_llmexec" if EXEC == "llm" else "")
       + ("_paperA5" if CRE == "paper" else "")
       + ("_anon" if ANON else "")
       + (f"_{TAG}" if TAG else ""))


def run_agent(mode, seed, n_trials=10):
    os.makedirs(OUT, exist_ok=True)
    path = f"{OUT}/agent_{mode}_seed{seed}.json"
    if os.path.exists(path):
        print("skip (exists):", path)
        return json.load(open(path))

    L, trials, seen = [], [], []
    for t in range(1, n_trials + 1):
        t0 = time.time()
        avoid, failed_attempts = None, []
        for attempt in range(MAX_RETRY + 1):
            raw, why, info = create(L, mode=mode, seed=seed, n_trials=n_trials,
                                    attempt=attempt, avoid=avoid)          # Creator
            hps, notes = clip_to_space(raw)                                # validate
            dup = raw is not None and hps in seen
            if raw is not None and not dup:
                break
            failed_attempts.append("parse" if raw is None else "duplicate")
            if dup:
                avoid = hps
        # if every attempt failed we still run what we have (defaults or the repeat), and flag it
        rec = (execute_llm if EXEC == "llm" else execute)(hps, seed=seed)  # Executor
        rec["rationale"] = why
        L.append(rec)                                                      # log L
        seen.append(hps)
        trials.append({
            "trial": t, "hps": hps, "rationale": why,
            "clip_notes": notes, "parse_failed": raw is None, "duplicate": dup,
            "failed_attempts": failed_attempts,
            "saw_history": info["saw_history"], "tool_calls": info["tool_calls"],
            "val_score": rec["val_score"], "test_score": rec.get("test_score"),
            "analysis": rec["analysis"], "rule_analysis": rec.get("rule_analysis"),
            "executor_fallback": rec.get("executor_fallback", False),
            "time_s": round(time.time() - t0, 1),
        })
        best = max(x["val_score"] for x in trials)
        print(f"[{mode} s{seed}] trial {t}/{n_trials} val={rec['val_score']} best={best} "
              f"fixes={len(notes)} retries={len(failed_attempts)} ({time.time()-t0:.0f}s)")

    result = {"mode": mode, "seed": seed, "provider": PROVIDER, "model": MODEL,
              "creator": CRE, "executor": EXEC, "anon": ANON, "task": TASK,
              "trials": trials}
    json.dump(result, open(path, "w"), indent=2)
    return result


if __name__ == "__main__":
    mode = sys.argv[1]                       # scores | curves | full
    seeds = [int(s) for s in sys.argv[2].split(",")]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    for s in seeds:
        run_agent(mode, s, n)
