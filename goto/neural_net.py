"""MLP trained on conditional forecast probabilities to predict T1 win probability.

Uses T1_cond_prob and T2_cond_prob from goto/forecast_matchups.csv.
Leave-one-season-out CV with log-loss evaluation.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import LeaveOneGroupOut

ROOT = Path(__file__).resolve().parent

FEATURE_COLS = ["T1_cond_prob", "T2_cond_prob"]

# --- Hyperparameters ---
HIDDEN_SIZES = [16, 8]
LEARNING_RATE = 1e-3
EPOCHS = 200
BATCH_SIZE = 64
WEIGHT_DECAY = 1e-4


class MLP(nn.Module):
    def __init__(self, input_dim, hidden_sizes):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.2))
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_model(X_train, y_train, epochs=EPOCHS, lr=LEARNING_RATE):
    """Train MLP and return the fitted model."""
    model = MLP(X_train.shape[1], HIDDEN_SIZES)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    criterion = nn.BCEWithLogitsLoss()

    X_t = torch.tensor(X_train, dtype=torch.float32)
    y_t = torch.tensor(y_train, dtype=torch.float32)

    dataset = torch.utils.data.TensorDataset(X_t, y_t)
    loader = torch.utils.data.DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

    return model


def predict_proba(model, X):
    """Return win probabilities from a trained model."""
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X, dtype=torch.float32))
        return torch.sigmoid(logits).numpy()


def log_loss(y_true, y_pred, eps=1e-15):
    y_pred = np.clip(y_pred, eps, 1 - eps)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))


def run_cv(df):
    """Leave-one-season-out CV. Returns per-season metrics DataFrame."""
    logo = LeaveOneGroupOut()
    seasons = df["Season"].values
    X = df[FEATURE_COLS].values
    y = df["T1_win"].values.astype(float)

    rows = []
    for train_idx, val_idx in logo.split(X, y, groups=seasons):
        season = seasons[val_idx[0]]
        model = train_model(X[train_idx], y[train_idx])

        train_pred = predict_proba(model, X[train_idx])
        val_pred = predict_proba(model, X[val_idx])

        rows.append({
            "Season": season,
            "Train LogLoss": log_loss(y[train_idx], train_pred),
            "Val LogLoss": log_loss(y[val_idx], val_pred),
            "Train Acc": np.mean((train_pred > 0.5) == y[train_idx]),
            "Val Acc": np.mean((val_pred > 0.5) == y[val_idx]),
        })

    return pd.DataFrame(rows).sort_values("Season").reset_index(drop=True)


def print_results(results_df):
    print(f"\n{'='*60}")
    print("  MLP — T1 Win Probability from Conditional Forecasts")
    print(f"{'='*60}")

    print("\nPer-season results:")
    fmt = results_df.copy()
    for c in ["Train LogLoss", "Val LogLoss"]:
        fmt[c] = fmt[c].map("{:.4f}".format)
    for c in ["Train Acc", "Val Acc"]:
        fmt[c] = fmt[c].map("{:.1%}".format)
    print(fmt.to_string(index=False))

    means = results_df.drop(columns="Season").mean()
    print("\nCV averages:")
    print(f"  Train — LogLoss: {means['Train LogLoss']:.4f}  Acc: {means['Train Acc']:.1%}")
    print(f"  Val   — LogLoss: {means['Val LogLoss']:.4f}  Acc: {means['Val Acc']:.1%}")


def main():
    df = pd.read_csv(ROOT / "forecast_matchups.csv")
    df = df.dropna(subset=FEATURE_COLS).reset_index(drop=True)
    print(f"Loaded {len(df)} matchup rows with conditional probabilities")

    results = run_cv(df)
    print_results(results)

    # Final model on all data
    X_all = df[FEATURE_COLS].values
    y_all = df["T1_win"].values.astype(float)
    final_model = train_model(X_all, y_all)

    # Save model weights
    out_path = ROOT / "mlp_cond_prob.pt"
    torch.save(final_model.state_dict(), out_path)
    print(f"\nFinal model saved to {out_path}")


if __name__ == "__main__":
    main()
