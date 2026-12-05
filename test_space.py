from space import clip_to_space, sample_random
from train import run_trial

# Bad proposal: out of range, wrong types, missing keys, unknown key
bad = {"max_depth": 15, "learning_rate": "0.05", "n_estimators": 250.7,
       "subsample": 1.5, "foo": 1}
clean, notes = clip_to_space(bad)
print(clean)
for n in notes: print(" -", n)

# A random config must run through train.py
cfg = sample_random()
print(cfg)
print("val R2:", run_trial(cfg)["val_score"])