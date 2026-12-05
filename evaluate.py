"""Collects every results folder for the current TASK into one table + plot.
Each folder under results/<task>/ is one setup (model / creator / executor / anon),
and each agent_<mode>_seed*.json inside it is one run. Baselines live in results/<task>/baselines.
usage: TASK=housing_price python evaluate.py"""
import json, glob, os
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from task import RESULTS, TASK

MILESTONES = [1, 3, 5, 10]
T = 10                                          # budget compared in the table/plot; longer runs are reported separately
MODE_NAME = {"scores": "C: scores only", "curves": "D: + curves", "full": "E: full log",
             "random": "Random search", "tpe": "Optuna TPE"}
METRIC = "accuracy" if TASK == "sst2" else "R^2"


def load_all():
    methods = {}
    for folder in sorted(glob.glob(f"{RESULTS}/*/")):
        setup = os.path.basename(folder.rstrip("/"))
        for f in glob.glob(f"{folder}*_seed*.json"):
            d = json.load(open(f))
            label = MODE_NAME.get(d["mode"], d["mode"])
            if setup != "baselines":
                label = f"{label} [{setup}]"
            methods.setdefault(label, {})[d["seed"]] = d["trials"]
    return methods


def curve(trials, key):
    """Best-so-far chosen by VALIDATION score; returns `key` of that best trial."""
    best_val, best_key, out = -1e9, None, []
    for t in trials:
        if t["val_score"] > best_val:
            best_val, best_key = t["val_score"], t.get(key)
        out.append(best_key)
    return out


def ci(x):
    """mean and 95% CI half-width (t distribution, seeds are the samples)."""
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return x.mean(), float("nan")
    return x.mean(), stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def fmt(m, h):
    return f"{m:.4f}" if np.isnan(h) else f"{m:.4f} ± {h:.4f}"


data = load_all()
if not data:
    raise SystemExit(f"no result files under {RESULTS}/")

rows, diag, plt_data, long_runs = [], [], {}, []
for m, runs in data.items():
    seeds = sorted(runs)
    full_n = min(len(runs[s]) for s in seeds)
    if full_n > T:
        best = [max(t["val_score"] for t in runs[s]) for s in seeds]
        long_runs.append(f"{m}: best of {full_n} trials = {fmt(*ci(best))} (seeds={len(seeds)})")
        continue
    n = full_n
    val = np.array([curve(runs[s], "val_score")[:n] for s in seeds])
    plt_data[m] = val
    row = [m, str(len(seeds))]
    for k in MILESTONES:
        row.append(fmt(*ci(val[:, k - 1])) if k <= n else "-")
    test = [curve(runs[s], "test_score")[n - 1] for s in seeds]
    row.append("n/a" if test[0] is None else fmt(*ci(test)))
    rows.append(row)

    allt = [t for s in seeds for t in runs[s]]
    if "parse_failed" in allt[0]:
        pct = lambda xs: f"{100 * np.mean(xs):.0f}%" if len(xs) else "n/a"
        repeats = []                      # computed from the configs, so it works for old files too
        for s in seeds:
            seen = []
            for t in runs[s]:
                repeats.append(t["hps"] in seen)
                seen.append(t["hps"])
        diag.append([m,
                     pct([bool(t["parse_failed"]) for t in allt]),
                     pct(repeats),
                     pct([bool(t.get("executor_fallback")) for t in allt]),
                     pct([len(t["clip_notes"]) > 0 for t in allt if not t["parse_failed"]]),
                     pct([t["saw_history"] for t in allt if t["trial"] > 1 and "saw_history" in t])])


def table(hdr, rs):
    w = [max(len(str(r[i])) for r in rs + [hdr]) for i in range(len(hdr))]
    for r in [hdr] + rs:
        print(" | ".join(str(c).ljust(w[i]) for i, c in enumerate(r)))
    print()


print(f"Best-so-far validation {METRIC}, mean ± 95% CI over seeds")
table(["Method", "seeds"] + [f"val@{k}" for k in MILESTONES] + ["test of val-best@T"], rows)
for line in long_runs:
    print("Reference (not in table):", line)
if long_runs:
    print()
if diag:
    print("Agent health (share of trials)")
    table(["Method", "parse fail", "repeat cfg", "exec fallback", "clipped (parsed only)", "saw history (t>1)"], diag)

plt.figure(figsize=(7.5, 4.5))
for m, v in plt_data.items():
    mu = v.mean(0)
    h = np.array([ci(v[:, j])[1] for j in range(v.shape[1])])
    x = np.arange(1, v.shape[1] + 1)
    plt.plot(x, mu, marker="o", label=m)
    if not np.isnan(h).all():
        plt.fill_between(x, mu - h, mu + h, alpha=0.12)
plt.xlabel("Trial")
plt.ylabel(f"Best-so-far validation {METRIC}")
plt.legend(fontsize=7)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f"{RESULTS}/trajectory.png", dpi=200)
print(f"saved {RESULTS}/trajectory.png")
