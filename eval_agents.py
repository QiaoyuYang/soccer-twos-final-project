"""Evaluation: rollout each agent vs ceia_baseline_agent for N episodes,
report mean win/draw/loss and goal-difference. Also vs random opponent.

Usage:
    python eval_agents.py --agent agent1_ppo_baseline
    python eval_agents.py --agent agent2_ppo_shaped
    python eval_agents.py --agent agent3_bc
"""
import argparse
import importlib
import os
import sys
import time

import numpy as np
import soccer_twos
from soccer_twos.utils import get_agent_class


def rollout(blue_module, orange_module, n_episodes=30, base_port=None):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    blue_mod = importlib.import_module(blue_module)
    orange_mod = importlib.import_module(orange_module)

    # Two-phase env init mirrors watch.py: instantiate to get spaces, close, re-open.
    env = soccer_twos.make(base_port=base_port)
    blue = get_agent_class(blue_mod)(env)
    orange = get_agent_class(orange_mod)(env)
    env.close()

    env = soccer_twos.make(base_port=base_port)
    obs = env.reset()
    wins = draws = losses = 0
    blue_goals = orange_goals = 0
    ep_blue = ep_orange = 0.0
    n = 0
    steps = 0
    t0 = time.time()
    while n < n_episodes:
        a_blue = blue.act({0: obs[0], 1: obs[1]})
        a_orange = orange.act({0: obs[2], 1: obs[3]})
        actions = {0: a_blue[0], 1: a_blue[1], 2: a_orange[0], 3: a_orange[1]}
        obs, reward, done, info = env.step(actions)
        ep_blue += reward[0] + reward[1]
        ep_orange += reward[2] + reward[3]
        steps += 1
        if max(done.values()):
            # +1 step-reward proxy for goal scored: reward >> 0 means goal for that team
            if ep_blue > ep_orange + 1e-3:
                wins += 1
                blue_goals += 1
            elif ep_orange > ep_blue + 1e-3:
                losses += 1
                orange_goals += 1
            else:
                draws += 1
            n += 1
            ep_blue = ep_orange = 0.0
            obs = env.reset()
    env.close()
    dt = time.time() - t0
    return {
        "blue": blue_module,
        "orange": orange_module,
        "episodes": n_episodes,
        "steps": steps,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "blue_goals": blue_goals,
        "orange_goals": orange_goals,
        "win_rate": wins / n_episodes,
        "elapsed_s": dt,
    }


def main():
    import json

    p = argparse.ArgumentParser()
    p.add_argument("--agent", required=True)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--base-port", type=int, default=60100)
    p.add_argument("--out", type=str, default="eval_results.json")
    args = p.parse_args()

    results = {}
    print(f"=== {args.agent} vs ceia_baseline_agent ({args.episodes} eps) ===")
    r1 = rollout(args.agent, "ceia_baseline_agent", args.episodes, args.base_port)
    print(r1)
    results["vs_ceia_baseline"] = r1
    print(f"=== {args.agent} vs example_player_agent (random) ({args.episodes} eps) ===")
    r2 = rollout(args.agent, "example_player_agent", args.episodes, args.base_port + 1)
    print(r2)
    results["vs_random"] = r2

    # Append/update the global results file
    out_path = args.out
    all_results = {}
    if os.path.isfile(out_path):
        with open(out_path) as f:
            all_results = json.load(f)
    all_results[args.agent] = results
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"[eval] wrote {out_path}")


if __name__ == "__main__":
    main()
