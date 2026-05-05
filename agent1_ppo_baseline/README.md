# Agent 1 — PPO Baseline (Policy Performance)

**Agent name:** PPOBaseline

**Author(s):** Kelvin Yang (qiaoyu.kelvin.yang@gmail.com)

## Description

PPO trained in the `team_vs_policy` variation with `single_player=True` against
a uniformly-random opponent, using the **sparse goal reward** as-is (no
modification). Serves as the control for the reward-shaping experiment in
Agent 2.

- Algorithm: PPO (RLLib 1.4)
- Action space at training: Discrete(27) (`flatten_branched=True`)
- Network: MLP `[256, 256]`, `vf_share_layers=True`, ReLU
- Reward: sparse (env default)
- Rubric criterion: **policy performance**
