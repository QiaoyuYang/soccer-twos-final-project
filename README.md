# Soccer-Twos Final Project

Three trained agents for the 2-vs-2 SoccerTwos environment, each targeting a
different rubric criterion. Forked and extended from the
[course starter kit](https://github.com/mdas64/soccer-twos-starter); see the original
README at the bottom of this file for the upstream framing.

| Agent | Module | Criterion | vs. baseline | vs. random |
|-------|--------|-----------|--------------|------------|
| 1 | [`agent1_ppo_baseline`](agent1_ppo_baseline/) | policy performance        | **18/20 (90%)** | 20/20 (100%) |
| 2 | [`agent2_ppo_shaped`](agent2_ppo_shaped/)     | reward modification       | 13/20 (65%) | 20/20 (100%) |
| 3 | [`agent3_bc`](agent3_bc/)                     | imitation learning        | 14/20 (70%) | 19/20 (95%) |

Win rates over 20 evaluation episodes per matchup, vs.\ `ceia_baseline_agent` and a
random opponent. Full writeup in [`report/report.tex`](report/report.tex), key plots
in [`learning_curves.png`](learning_curves.png) and [`win_rates.png`](win_rates.png).

## Reproduce

```bash
conda activate soccertwos          # python 3.8 + ray 1.4 + mlagents 0.27 + gym 0.19
                                   # (see upstream README for env setup pins)

# 1. Behavior cloning data + training (Agent 3)
BC_STEPS=40000 BC_BASE_PORT=60000 python collect_bc_data.py
BC_DATA=bc_data_v2.npz BC_EPOCHS=60 python train_agent3_bc.py

# 2. PPO agents (CPU; sequential, ~45 min each)
TIME_BUDGET_S=2700 NUM_WORKERS=8 NUM_ENVS_PER_WORKER=2 python train_agent1_baseline.py
TIME_BUDGET_S=2400 NUM_WORKERS=8 NUM_ENVS_PER_WORKER=2 python train_agent2_shaped.py

# 3. Eval and plots
python package_agents.py
for a in agent1_ppo_baseline agent2_ppo_shaped agent3_bc; do
    python eval_agents.py --agent "$a" --episodes 20
done
python plot_learning_curves.py
python plot_win_rates.py
```

The `ceia_baseline_agent` directory is provided by the course and is not redistributed
in this repo. Drop it in at the project root before running BC data collection or eval.

## Notes on the experiments

- Both PPO trainings ran on CPU because the pinned `torch==1.8.1` lacks a CUDA kernel
  for the available RTX 5000 Ada (sm_89). The MLPs are small enough that this turned
  out not to matter for the comparison.
- The reward-shaping wrapper lives in [`wrappers_custom.py`](wrappers_custom.py) and is
  the only difference between Agent 1 and Agent 2's training configs.
- Behavior cloning teacher must be deterministic (`compute_single_action(.., explore=False)`)
  for the student to converge meaningfully; sampled targets capped validation accuracy
  at ~26 %, deterministic targets reached 35.6 %.

---

## (upstream) Soccer-Twos Starter Kit

Example training/testing scripts for the Soccer-Twos environment. This starter code is
modified from the example code provided in
<https://github.com/bryanoliveira/soccer-twos-starter>. See
<https://github.com/bryanoliveira/soccer-twos-env> for the environment-level
specification.
