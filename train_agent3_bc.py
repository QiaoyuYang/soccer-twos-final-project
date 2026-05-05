"""Behavior cloning trainer.

Loads bc_data.npz (obs (N,336) float32, act (N,) int64) and fits a small MLP
that maps obs -> Discrete(27) action via cross-entropy. Saves the state_dict
to agent3_bc/checkpoint.pth and logs a per-epoch CSV for plotting.
"""
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


DATA_PATH = os.environ.get("BC_DATA", "bc_data.npz")
OUT_DIR = os.environ.get("BC_OUT_DIR", "agent3_bc")
CKPT_PATH = os.path.join(OUT_DIR, "checkpoint.pth")
LOG_PATH = os.path.join(OUT_DIR, "train_log.csv")
EPOCHS = int(os.environ.get("BC_EPOCHS", 30))
BATCH = int(os.environ.get("BC_BATCH", 1024))
LR = float(os.environ.get("BC_LR", 3e-4))
HIDDEN = (256, 256)
NUM_ACTIONS = 27


class BCNet(nn.Module):
    def __init__(self, obs_dim=336, num_actions=NUM_ACTIONS, hidden=HIDDEN):
        super().__init__()
        layers = []
        d = obs_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        layers.append(nn.Linear(d, num_actions))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    data = np.load(DATA_PATH)
    obs = torch.from_numpy(data["obs"]).float()
    act = torch.from_numpy(data["act"]).long()
    n = obs.shape[0]
    print(f"[bc-train] {n} samples, {obs.shape[1]} obs dim")

    perm = torch.randperm(n)
    obs, act = obs[perm], act[perm]
    n_val = max(1024, n // 10)
    obs_tr, act_tr = obs[n_val:], act[n_val:]
    obs_va, act_va = obs[:n_val], act[:n_val]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[bc-train] device={device}")
    model = BCNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)

    log_rows = ["epoch,train_loss,val_loss,val_acc,sec"]
    t0 = time.time()
    for ep in range(EPOCHS):
        model.train()
        perm = torch.randperm(obs_tr.shape[0])
        losses = []
        for i in range(0, obs_tr.shape[0], BATCH):
            idx = perm[i : i + BATCH]
            xb = obs_tr[idx].to(device)
            yb = act_tr[idx].to(device)
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        train_loss = float(np.mean(losses))

        model.eval()
        with torch.no_grad():
            xb = obs_va.to(device)
            yb = act_va.to(device)
            logits = model(xb)
            val_loss = F.cross_entropy(logits, yb).item()
            val_acc = (logits.argmax(-1) == yb).float().mean().item()
        elapsed = time.time() - t0
        print(
            f"epoch {ep + 1:2d}/{EPOCHS}  train={train_loss:.4f}  val={val_loss:.4f}  acc={val_acc:.3f}  ({elapsed:.1f}s)"
        )
        log_rows.append(f"{ep + 1},{train_loss:.6f},{val_loss:.6f},{val_acc:.6f},{elapsed:.2f}")

    torch.save(model.state_dict(), CKPT_PATH)
    with open(LOG_PATH, "w") as f:
        f.write("\n".join(log_rows) + "\n")
    print(f"[bc-train] saved {CKPT_PATH}, log={LOG_PATH}")


if __name__ == "__main__":
    main()
