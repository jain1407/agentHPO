# QM 590 final project: AgentHPO replication (Liu, Gao & Li 2025)
- Loop (run_agent.py): Creator LLM proposes hyperparameters + rationale -> clip_to_space -> Executor trains -> record appended to log L.
- Research question: does what the Creator sees in the log matter? mode = scores | curves | full (see creator.format_history).
- Baselines: baselines.py (random, Optuna TPE). Metrics: evaluate.py (best-so-far by VALIDATION at T=1/3/5/10, 95% CI over seeds).
- LLMs: llm.py (ollama | anthropic | mock), cached on disk in llm_cache/. Test everything with LLM_PROVIDER=mock first.
- Rules: test scores must never reach the LLM. Don't change the housing_price prompts (it would break the cache).
  Write plain, simple code like a student would. Short comments, no AI-style docstrings or emoji.
- CHANGES.md lists the recent patch.
