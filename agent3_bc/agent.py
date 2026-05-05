"""Agent 3 (imitation learning): MLP trained to clone the ceia_baseline_agent
via supervised cross-entropy on (obs, action) pairs."""
import os
from typing import Dict

import gym
import numpy as np
import torch
from gym_unity.envs import ActionFlattener
from soccer_twos import AgentInterface

from .model import BCNet


HERE = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.join(HERE, "checkpoint.pth")


class BCAgent(AgentInterface):
    """Behavior cloning of the ceia_baseline_agent."""

    name = "BCClone"

    def __init__(self, env: gym.Env):
        super().__init__()
        self.flattener = ActionFlattener(env.action_space.nvec)
        self.model = BCNet(obs_dim=env.observation_space.shape[0])
        if os.path.isfile(CKPT):
            self.model.load_state_dict(torch.load(CKPT, map_location="cpu"))
        else:
            print(f"[BCAgent] WARNING: no checkpoint at {CKPT}")
        self.model.eval()

    def act(self, observation: Dict[int, np.ndarray]) -> Dict[int, np.ndarray]:
        actions = {}
        with torch.no_grad():
            for pid, obs in observation.items():
                x = torch.from_numpy(np.asarray(obs, dtype=np.float32)).unsqueeze(0)
                logits = self.model(x)
                a = int(torch.argmax(logits, dim=-1).item())
                actions[pid] = self.flattener.lookup_action(a)
        return actions
