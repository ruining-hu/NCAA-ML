import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# --- Data ---
df = pd.read_csv("goto/forecast_matchups.csv")
X = torch.tensor(df[["T1_cond_prob", "T2_cond_prob"]].values, dtype=torch.float32)
y = torch.tensor(df["T1_win"].values, dtype=torch.float32).unsqueeze(1)

loader = DataLoader(TensorDataset(X, y), batch_size=64, shuffle=True)

# --- Model ---
class DualSymmetricModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 64), nn.ReLU(),
            nn.Linear(64, 16), nn.ReLU(),
            nn.Linear(16, 1), nn.Sigmoid()
        )

    def forward(self, x_y):
        # x_y shape: (batch, 2) -> columns are [x, y]
        
        # 1. f(x, y)
        out1 = self.net(x_y)
        
        # 2. 1 - f(y, x)
        y_x = torch.flip(x_y, dims=[-1])
        out2 = 1.0 - self.net(y_x)
        
        # 3. 1 - f(1-x, 1-y)
        inv_x_y = 1.0 - x_y
        out3 = 1.0 - self.net(inv_x_y)
        
        # 4. f(1-y, 1-x)
        inv_y_x = torch.flip(inv_x_y, dims=[-1])
        out4 = self.net(inv_y_x)
        
        # Average all four to guarantee both symmetries
        return (out1 + out2 + out3 + out4) / 4.0


model = DualSymmetricModel()

opt = torch.optim.SGD(model.parameters(), lr=1e-2)
loss_fn = nn.BCELoss()

# --- Train ---
losses = []
brier_scores = []
for epoch in range(200):
    epoch_loss = 0.0
    for xb, yb in loader:
        pred = model(xb)
        loss = loss_fn(pred, yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        epoch_loss += loss.item() * len(xb)
    losses.append(epoch_loss / len(X))
    with torch.no_grad():
        preds = model(X)
        brier_scores.append(((preds - y) ** 2).mean().item())

print(f"Final loss: {losses[-1]:.4f}")

# --- Plot loss curve ---
fig = go.Figure()

# Decision surface over [0,1]x[0,1]
grid = np.linspace(0, 1, 100)
g1, g2 = np.meshgrid(grid, grid)
inp = torch.tensor(np.c_[g1.ravel(), g2.ravel()], dtype=torch.float32)
with torch.no_grad():
    z = model(inp).numpy().reshape(100, 100)

fig.add_trace(go.Scatter(y=losses, mode="lines", name="BCE Loss"))
fig.update_xaxes(title_text="Epoch")
fig.update_yaxes(title_text="Loss")
fig.update_layout(width=500, height=400, showlegend=False)
fig.show()

# --- 3D model surface ---
fig_surface = go.Figure(data=[
    go.Surface(x=grid, y=grid, z=z, colorscale="RdBu", cmin=0, cmax=1,
               colorbar=dict(title="P(T1 wins)"))
])
fig_surface.update_layout(
    title="Model Surface",
    scene=dict(
        xaxis_title="T1_cond_prob",
        yaxis_title="T2_cond_prob",
        zaxis_title="P(T1 wins)",
        zaxis=dict(range=[0, 1]),
    ),
    width=700, height=600,
)
fig_surface.show()

# --- Brier score curve ---
fig_brier = go.Figure()
fig_brier.add_trace(go.Scatter(y=brier_scores, mode="lines", name="Brier Score"))
fig_brier.update_layout(title=f"Brier Score per Epoch (final: {brier_scores[-1]:.4f})",
                         xaxis_title="Epoch", yaxis_title="Brier Score",
                         width=700, height=400)
fig_brier.show()
print(f"Final Brier score: {brier_scores[-1]:.4f}")
