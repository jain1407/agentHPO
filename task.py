import os

TASK = os.environ.get("TASK", "california")
RESULTS = "results" if TASK == "california" else f"results/{TASK}"
# keep a held-out test set for both tasks so we can report test@10 (set HOUSING_TEST=0 for the old 80/20 split)
USE_TEST = TASK == "california" or os.environ.get("HOUSING_TEST", "1") == "1"
# ANON=1 hides the dataset name/columns from the LLM (contamination check)
ANON = os.environ.get("ANON", "0") == "1"
