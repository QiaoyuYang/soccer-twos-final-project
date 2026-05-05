"""Behavior-cloning MLP. Mirrors train_agent3_bc.BCNet exactly."""
import torch
import torch.nn as nn

NUM_ACTIONS = 27
HIDDEN = (256, 256)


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
