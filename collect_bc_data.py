"""Collect (observation, discrete_action) pairs from the ceia_baseline_agent
playing against random opponents.

We instantiate the env with flatten_branched=True so the action space is
Discrete(27); the teacher's MultiDiscrete actions are flattened to a single
index using gym_unity's ActionFlattener (the inverse of lookup_action).

Output: bc_data.npz with arrays `obs` (N,336) float32 and `act` (N,) int64.
"""
import os
import sys
import time

import numpy as np
import soccer_twos
from soccer_twos import EnvType
from gym_unity.envs import ActionFlattener

# Make sure project root on path so we can import the baseline module
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import importlib

NUM_STEPS = int(os.environ.get("BC_STEPS", 30000))
OUT_PATH = os.environ.get("BC_OUT", "bc_data.npz")
TEACHER_MODULE = os.environ.get("BC_TEACHER", "ceia_baseline_agent")
BASE_PORT = int(os.environ.get("BC_BASE_PORT", 60000))


def md_to_discrete(flattener: ActionFlattener, md_action) -> int:
    """Inverse of ActionFlattener.lookup_action. md_action is a length-3 array."""
    md_action = np.asarray(md_action).astype(int).tolist()
    # ActionFlattener has `action_lookup` mapping idx -> tuple
    for idx, tup in flattener.action_lookup.items():
        if list(tup) == md_action:
            return int(idx)
    raise ValueError(f"could not flatten {md_action}")


def main():
    print(f"[bc] loading teacher module: {TEACHER_MODULE}")
    teacher_mod = importlib.import_module(TEACHER_MODULE)
    from soccer_twos.utils import get_agent_class

    # Step 1: instantiate teacher with the multiagent env it expects
    env = soccer_twos.make(variation=EnvType.multiagent_player, base_port=BASE_PORT)
    teacher = get_agent_class(teacher_mod)(env)
    # Disable stochastic exploration so the student targets are deterministic.
    if hasattr(teacher, "policy") and hasattr(teacher.policy, "config"):
        teacher.policy.config["explore"] = False
        if hasattr(teacher.policy, "exploration") and hasattr(teacher.policy.exploration, "set_state"):
            try:
                teacher.policy.exploration.set_state({"explore": False})
            except Exception:
                pass
    # Wrap teacher.act to force explore=False on every compute_single_action.
    if hasattr(teacher, "policy"):
        _orig_policy = teacher.policy
        _orig_compute = _orig_policy.compute_single_action

        def _det_compute(obs, *a, **kw):
            kw["explore"] = False
            return _orig_compute(obs, *a, **kw)

        _orig_policy.compute_single_action = _det_compute
    print(f"[bc] teacher loaded. action_space={env.action_space} obs_space={env.observation_space}")

    # Capture the action_flattener for later (the teacher emits MultiDiscrete)
    flattener = ActionFlattener(env.action_space.nvec)

    obs_buf = []
    act_buf = []

    obs = env.reset()
    t0 = time.time()
    n = 0
    last_log = 0
    while n < NUM_STEPS:
        # teacher controls team 0 (players 0, 1)
        teacher_actions = teacher.act({0: obs[0], 1: obs[1]})
        # random for opponent (players 2, 3)
        actions = {
            0: teacher_actions[0],
            1: teacher_actions[1],
            2: env.action_space.sample(),
            3: env.action_space.sample(),
        }

        # Record (obs, action) for each teacher-controlled player
        for pid in (0, 1):
            obs_buf.append(np.asarray(obs[pid], dtype=np.float32))
            act_buf.append(md_to_discrete(flattener, actions[pid]))

        obs, _, done, _ = env.step(actions)
        n += 2  # we recorded 2 transitions
        if done.get("__all__", False):
            obs = env.reset()
        if n - last_log >= 2000:
            elapsed = time.time() - t0
            print(f"[bc] {n}/{NUM_STEPS} steps  elapsed={elapsed:.1f}s")
            last_log = n

    env.close()
    obs_arr = np.stack(obs_buf, axis=0)
    act_arr = np.asarray(act_buf, dtype=np.int64)
    np.savez_compressed(OUT_PATH, obs=obs_arr, act=act_arr)
    print(f"[bc] saved {obs_arr.shape[0]} samples to {OUT_PATH}")
    print(f"[bc] action histogram: {np.bincount(act_arr, minlength=27).tolist()}")


if __name__ == "__main__":
    main()
