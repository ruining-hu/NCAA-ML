"""Train MLP on all data and plot predicted win-probability as a 3D surface."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from neural_net import MLP, HIDDEN_SIZES, FEATURE_COLS, train_model, predict_proba

ROOT = Path(__file__).resolve().parent

# --- Load & train on all data ---
df = pd.read_csv(ROOT / "forecast_matchups.csv")
df = df.dropna(subset=FEATURE_COLS).reset_index(drop=True)
print(f"{len(df)} rows")

X_all = df[FEATURE_COLS].values
y_all = df["T1_win"].values.astype(float)
model = train_model(X_all, y_all)

# --- Build grid over [0, 1] x [0, 1] ---
n = 200
t1 = np.linspace(0, 1, n)
t2 = np.linspace(0, 1, n)
T1, T2 = np.meshgrid(t1, t2)
grid = np.column_stack([T1.ravel(), T2.ravel()])

Z = predict_proba(model, grid).reshape(n, n)

# --- Plot ---
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection="3d")
ax.plot_surface(T1, T2, Z, cmap="RdBu_r", alpha=0.9, edgecolor="none")
ax.set_xlabel("T1_cond_prob")
ax.set_ylabel("T2_cond_prob")
ax.set_zlabel("P(T1 wins)")
ax.set_title("MLP prediction surface")
ax.view_init(elev=30, azim=225)

out = ROOT / "surface.png"
fig.savefig(out, dpi=150, bbox_inches="tight")
print(f"Saved to {out}")
plt.show()
