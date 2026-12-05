"""Non-LLM baselines on the same budget: random search and Optuna TPE.
usage: python baselines.py random|tpe 1,2,3,4,5 [n_trials]
Writes results/<task>/baselines/<method>_seed<s>.json in the same format as run_agent.py,
so evaluate.py can put everything in one table."""
import json, os, random, sys, time
from space import SPACE, sample_random
from train import run_trial
from task import RESULTS

OUT = f"{RESULTS}/baselines"


def run_random(seed, n):
    rng = random.Random(seed)
    for _ in range(n):
        yield sample_random(rng)


def run_tpe(seed, n):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed))
    for _ in range(n):
        trial = study.ask()
        cfg = {}
        for name, s in SPACE.items():
            if s["type"] == "int":
                cfg[name] = trial.suggest_int(name, s["low"], s["high"], log=s["log"])
            elif s["type"] in ("cat", "ord"):
                cfg[name] = trial.suggest_categorical(name, s["choices"])
            else:
                cfg[name] = trial.suggest_float(name, s["low"], s["high"], log=s["log"])
        score = yield cfg
        study.tell(trial, score)


def main(method, seed, n):
    os.makedirs(OUT, exist_ok=True)
    name = method if n == 10 else f"{method}{n}"      # e.g. random100 = the paper's "human best" stand-in
    path = f"{OUT}/{name}_seed{seed}.json"
    if os.path.exists(path):
        print("skip (exists):", path)
        return
    gen = {"random": run_random, "tpe": run_tpe}[method](seed, n)
    trials, cfg = [], next(gen)
    for t in range(1, n + 1):
        t0 = time.time()
        logs = run_trial(cfg, seed=seed)
        trials.append({"trial": t, "hps": cfg, "val_score": logs["val_score"],
                       "test_score": logs.get("test_score"),
                       "time_s": round(time.time() - t0, 1)})
        print(f"[{method} s{seed}] trial {t}/{n} val={logs['val_score']} "
              f"best={max(x['val_score'] for x in trials)}")
        if t < n:
            cfg = gen.send(logs["val_score"]) if method == "tpe" else next(gen)
    json.dump({"mode": name, "seed": seed, "trials": trials}, open(path, "w"), indent=2)


if __name__ == "__main__":
    method = sys.argv[1]
    seeds = [int(s) for s in sys.argv[2].split(",")]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    for s in seeds:
        main(method, s, n)
