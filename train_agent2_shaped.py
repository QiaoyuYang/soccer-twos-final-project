"""Agent 2: PPO with shaped reward, single-player vs random opponent.

Identical config to Agent 1 except `shape_reward=True` in env_config, so the
learning-curve comparison isolates the reward modification.
"""
import os

import ray
from ray import tune
from soccer_twos import EnvType

from wrappers_custom import make_env


TIME_BUDGET_S = int(os.environ.get("TIME_BUDGET_S", 3600))
NUM_WORKERS = int(os.environ.get("NUM_WORKERS", 6))
NUM_ENVS_PER_WORKER = int(os.environ.get("NUM_ENVS_PER_WORKER", 2))


if __name__ == "__main__":
    ray.init()
    tune.registry.register_env("Soccer", make_env)

    analysis = tune.run(
        "PPO",
        name="AGENT2_PPO_SHAPED",
        config={
            "num_gpus": 0,  # torch 1.8 has no kernel for RTX 5000 Ada; tiny model -> CPU is fine
            "num_workers": NUM_WORKERS,
            "num_envs_per_worker": NUM_ENVS_PER_WORKER,
            "log_level": "WARN",
            "framework": "torch",
            "env": "Soccer",
            "env_config": {
                "num_envs_per_worker": NUM_ENVS_PER_WORKER,
                "variation": EnvType.team_vs_policy,
                "single_player": True,
                "flatten_branched": True,
                "shape_reward": True,
            },
            "model": {
                "vf_share_layers": True,
                "fcnet_hiddens": [256, 256],
                "fcnet_activation": "relu",
            },
            "rollout_fragment_length": 500,
            "train_batch_size": 6000,
            "sgd_minibatch_size": 512,
            "num_sgd_iter": 8,
            "lr": 3e-4,
            "gamma": 0.99,
            "lambda": 0.95,
            "entropy_coeff": 0.01,
            "clip_param": 0.2,
        },
        stop={
            "time_total_s": TIME_BUDGET_S,
        },
        checkpoint_freq=10,
        checkpoint_at_end=True,
        local_dir="./ray_results",
    )

    best_trial = analysis.get_best_trial("episode_reward_mean", mode="max")
    print("BEST TRIAL:", best_trial)
    best_ckpt = analysis.get_best_checkpoint(
        trial=best_trial, metric="episode_reward_mean", mode="max"
    )
    print("BEST CHECKPOINT:", best_ckpt)
    print("Done.")
