"""Run this FIRST. Is there anything for a tuner to find on this task?
Compares linear regression, XGBoost defaults, and the spread of 30 random XGBoost configs.
If they are all within ~0.01 R^2 of each other, no HPO method can look better than another."""
import random
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from space import DEFAULTS, sample_random
from train import load_data, run_trial
from task import TASK

X_tr, y_tr, X_val, y_val, _, _ = load_data()
lin = LinearRegression().fit(X_tr, y_tr)
print(f"task={TASK}")
print(f"linear regression   val R2 = {r2_score(y_val, lin.predict(X_val)):.4f}")
print(f"xgboost defaults    val R2 = {run_trial(DEFAULTS)['val_score']:.4f}")
rng = random.Random(0)
scores = sorted(run_trial(sample_random(rng))["val_score"] for _ in range(30))
print(f"30 random configs   min {scores[0]:.4f} | median {np.median(scores):.4f} | max {scores[-1]:.4f}")
print(f"headroom (max - median of random) = {scores[-1] - np.median(scores):.4f}")
