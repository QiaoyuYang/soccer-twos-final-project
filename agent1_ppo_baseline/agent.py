"""Agent 1 (policy performance, control): PPO trained vs random opponent with
sparse goal reward. Loads an RLLib PPO checkpoint at inference time."""
import glob
import os
import pickle
from typing import Dict

import gym
import numpy as np
import ray
from ray import tune
from ray.tune.registry import get_trainable_cls
from gym import spaces
from gym_unity.envs import ActionFlattener
from soccer_twos import AgentInterface
from soccer_twos.utils import DummyEnv


ALGORITHM = "PPO"
HERE = os.path.dirname(os.path.abspath(__file__))


def _resolve_checkpoint():
    # Picks the highest-numbered checkpoint under ./ray_results
    pattern = os.path.join(HERE, "ray_results", "*", "*", "checkpoint_*", "checkpoint-*")
    candidates = [p for p in glob.glob(pattern) if "tune_metadata" not in p]
    if not candidates:
        return None

    def _ckpt_num(path):
        try:
            return int(os.path.basename(path).rsplit("-", 1)[1])
        except (IndexError, ValueError):
            return -1

    candidates.sort(key=_ckpt_num)
    return candidates[-1]


class PPOBaselineAgent(AgentInterface):
    """PPO baseline (sparse reward, vs random opponent)."""

    name = "PPOBaseline"

    def __init__(self, env: gym.Env):
        super().__init__()
        ckpt = _resolve_checkpoint()
        if ckpt is None:
            raise FileNotFoundError(
                f"No checkpoint found in {os.path.join(HERE, 'ray_results')}"
            )
        cfg_path = os.path.join(os.path.dirname(ckpt), "..", "params.pkl")
        cfg_path = os.path.abspath(cfg_path)
        with open(cfg_path, "rb") as f:
            config = pickle.load(f)
        config["num_workers"] = 0
        config["num_gpus"] = 0
        ray.init(ignore_reinit_error=True, log_to_driver=False)
        # Policy was trained with single_player=True + flatten_branched=True:
        # 336-dim obs, Discrete(27) actions. Use a DummyEnv with those spaces
        # so the trainer can rebuild without a real Unity env.
        train_obs_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(336,), dtype=np.float32
        )
        train_act_space = spaces.Discrete(27)
        tune.registry.register_env(
            "DummyEnv",
            lambda *_: DummyEnv(train_obs_space, train_act_space),
        )
        config["env"] = "DummyEnv"
        cls = get_trainable_cls(ALGORITHM)
        trainer = cls(env=config["env"], config=config)
        trainer.restore(ckpt)
        self.policy = trainer.get_policy("default_policy") or trainer.get_policy()
        # The policy was trained on a Discrete(27) action space (flatten_branched=True)
        # but the eval env exposes MultiDiscrete([3,3,3]); convert with the flattener.
        self.flattener = ActionFlattener(env.action_space.nvec)

    def act(self, observation: Dict[int, np.ndarray]) -> Dict[int, np.ndarray]:
        actions = {}
        for pid, obs in observation.items():
            a, *_ = self.policy.compute_single_action(np.asarray(obs, dtype=np.float32))
            actions[pid] = self.flattener.lookup_action(int(a))
        return actions
