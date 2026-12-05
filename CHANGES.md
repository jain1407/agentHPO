# Changes to the agentHPO code (Dec 5)

Drop these files over the old ones. Your `llm_cache/` folder keeps working, so nothing you already ran is wasted.
Every change was tested end to end with `LLM_PROVIDER=mock` on a stand-in CSV.
The Claude (anthropic) path has not been run against the live API yet.

## TASK=sst2 added (Dec 5, second patch)

Third task: SST-2 sentiment classification, DistilBERT, paper Table 2 search space (8 HPs:
learning_rate, epochs, dropout, attention_dropout, seq_classif_dropout, batch_size (ordinal),
activation (categorical), weight_decay). `clip_to_space`/`sample_random`/`build_background` and
the Creator/Executor prompts are now per-task; california/housing_price are verified byte-identical
to before (same `build_background()` text, same `llm_cache` hash hits, same `clip_to_space`/
`sample_random` output for a given seed).

**If you hit a segfault (exit code 139 / signal 11) running `TASK=sst2`:** this machine's XGBoost
(via Homebrew `libomp`) and PyTorch each bring their own OpenMP runtime; sharing one process at
`batch_size >= 64` crashes hard. Fixed in `train.py`'s `_run_trial_sst2` with
`os.environ.setdefault("OMP_NUM_THREADS", "1")` before torch is imported. If you still see crashes
on a different machine, try `OMP_NUM_THREADS=1 python run_agent.py ...` explicitly.

Tested with `LLM_PROVIDER=mock SST2_TRAIN_N=200 SST2_VAL_N=100 python run_agent.py full 1 2`
(small sample sizes keep it fast; defaults are 8000/2000). Not yet run against a live LLM.

## Why the first run (agent_full_seed1) looks flat

- **6 of 10 trials were parse failures.** Those trials fell back to XGBoost defaults, so trials 1-6 all trained the same config (0.5559).
  - Llama kept calling `LoadHistoricalTrainingLogs` again and again and never answered: 37 of the 73 cached responses are that tool call.
  - In 8 responses it did write an answer, but as `Action: Final Answer` + `Action Input: {...}`. The parser only looked for `Final Answer:`, so it threw those away. The new parser recovers 7 of the 8.
- **Trials 8 and 9 repeat trial 7 exactly.** So 7 of the 10 trials re-ran a config that had already been tested, and only 4 distinct configs were tried.

## Changes by file

### creator.py
- **Parser:** accepts the `Action: Final Answer` / `Action Input:` style.
- **Repeated tool calls:** the 2nd call to the history tool now gets "you already loaded the logs, answer now" instead of the logs again.
- **Rationale:** the rationale saved for "full" mode is now only what the model wrote. It used to include the tool observations, so every new trial carried old history inside the old rationale, and the prompt grew fast.
- **Return value:** `create()` now returns `(hps, rationale, info)`. `info["saw_history"]` records whether the model actually looked at the log. This matters for the ablation: in paper/A5 mode the log variant only does anything if the model calls the tool.

### run_agent.py
- **Retries:** after a parse failure or a repeated config, the Creator is asked again, up to `MAX_RETRY=2` extra times. A repeat retry tells the Creator which config it repeated.
- **New fields per trial:** `duplicate`, `failed_attempts`, `saw_history`, `tool_calls` and `rule_analysis`, so the report can give failure rates.
- **Output folder:** the name now includes `_anon` and `_<RUN_TAG>`.

### executor.py
- Saves `rule_analysis` (the deterministic curve summary) next to the LLM's analysis, so we can audit whether the LLM's explanation matches the curves.

### llm.py
- **Claude:** new `LLM_PROVIDER=anthropic` (needs `ANTHROPIC_API_KEY` and `LLM_MODEL`, e.g. `claude-haiku-5-5`).
- **Context length:** `num_ctx` goes from 8192 to 16384 (override with `NUM_CTX`).
- **Truncation warning:** prints a warning when Ollama hits the limit, because Ollama silently cuts the start of the prompt.
- **Mock provider:** now also handles the paper Creator and the LLM Executor, so the full pipeline can be tested without a model.

### task.py, space.py
- **Test split:** housing_price now holds out a test set (60/20/20) by default, so we can report test R² for the config picked on validation. `HOUSING_TEST=0` gives back the old 80/20 split, and the prompts are then identical to before, so the old cache hits.
- **ANON=1:** describes the dataset to the LLM without its name or columns. This is the contamination check, and it is most useful on California Housing, which the LLM has surely seen before.

### train.py
- kagglehub is only imported when the housing CSV is not already in the folder.

### evaluate.py (rewritten)
- **Discovery:** picks up every results folder automatically. Before, it pointed at `ollama_llama3.1-8b`, but the runs are in `..._llmexec_paperA5`.
- **Confidence intervals:** reports mean ± 95% CI over seeds (t-distribution) at T = 1/3/5/10, and test R² of the validation-best config.
- **Agent-health table:** parse-fail %, repeated-config %, executor fallback %, clipped %, and saw-history %.
- **Long runs:** runs longer than 10 trials (e.g. `random100`) are printed as a reference line. That is our stand-in for the paper's "Human best".

### New files
- `baselines.py`: random search and Optuna TPE on the same 10-trial budget. `pip install optuna`.
- `headroom.py`: run first. Compares linear regression, XGBoost defaults and the spread of 30 random configs, to tell whether the task leaves anything for a tuner to find.

## Run order

Commands are shown in PowerShell. In bash, use `TASK=housing_price python ...` instead of `$env:TASK=...`.

Before running, move the old `results/housing_price/ollama_llama3.1-8b_llmexec_paperA5` folder out of `results/`. evaluate.py reads every folder under `results/`, and that run used the old 80/20 split.

```
# 0. is there headroom? (minutes, no LLM)
$env:TASK="housing_price"; python headroom.py
$env:TASK="california";    python headroom.py

# 1. baselines, 5 seeds
python baselines.py random 1,2,3,4,5
python baselines.py tpe 1,2,3,4,5
python baselines.py random 1 100        # "human best" stand-in

# 2. main ablation: JSON creator + rule executor, so only the log content changes
$env:RUN_TAG="v2"
python run_agent.py scores 1,2,3,4,5
python run_agent.py curves 1,2,3,4,5
python run_agent.py full   1,2,3,4,5

# 3. stronger model, same grid (AJ runs this with his key)
$env:LLM_PROVIDER="anthropic"; $env:LLM_MODEL="claude-haiku-5-5"; $env:ANTHROPIC_API_KEY="..."
python run_agent.py scores 1,2,3; python run_agent.py full 1,2,3

# 4. paper-faithful arm (A5 Creator + LLM Executor): report its failure rates
$env:CREATOR="paper"; $env:EXECUTOR="llm"
python run_agent.py full 1,2,3; python run_agent.py scores 1,2,3

# 5. results
python evaluate.py
```
