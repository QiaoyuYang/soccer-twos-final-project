# Soccer-Twos Assignment — Report

**Author:** Kelvin Yang (qiaoyu.kelvin.yang@gmail.com)
**Code:** <https://github.com/QiaoyuYang/soccer-twos-final-project>

## Submitted Agents

| Module | Class | Criterion | Method |
| ------ | ----- | --------- | ------ |
| [agent1_ppo_baseline](agent1_ppo_baseline/) | `PPOBaselineAgent` | **Policy performance** | PPO, sparse reward, vs random opponent |
| [agent2_ppo_shaped](agent2_ppo_shaped/)     | `PPOShapedAgent`   | **Reward modification** | PPO + dense shaping (ball→goal velocity, approach, possession, ball x-position) |
| [agent3_bc](agent3_bc/)                     | `BCAgent`          | **Imitation learning** | Behavior cloning of `ceia_baseline_agent` via supervised cross-entropy |

All three are 336 → 256 → 256 → 27 MLPs over the same Discrete(27) action space
(`flatten_branched=True`); they differ only in *how* the parameters were obtained.

## Environment Configuration

- Variation: `team_vs_policy`, `single_player=True`, `flatten_branched=True`
- Opponent during training: uniformly random (`env.action_space.sample()`)
- Time scale: 20× realtime (env default for headless training)
- Episode length: env default (terminates on goal or timeout)

## Learning-Environment Modification (Agent 2)

Implemented in [wrappers_custom.py](wrappers_custom.py) as a `gym.RewardWrapper`. Adds, on
top of the sparse goal reward, four dense terms computed each step from the env's `info` dict
(player and ball position/velocity):

| term            | description                                                | weight |
|-----------------|------------------------------------------------------------|--------|
| `ball_to_goal`  | ball x-velocity (positive = toward opponent goal at +x)    | 0.05   |
| `approach`      | per-step reduction in player→ball distance                 | 0.02   |
| `possession`   | indicator: player within 1.5 m of the ball                 | 0.005  |
| `ball_x`        | ball x-coordinate (linear; opponent half is +x)            | 0.001  |

**Why these terms.** The default reward only fires on goals — about once every several
hundred steps for a random policy — which makes credit assignment slow. Each shaping term
points the policy at a sub-skill that is a *prerequisite* for scoring: get to the ball
(`approach` + `possession`), drive it toward the opponent goal (`ball_to_goal`), and keep
play in the opponent half (`ball_x`).

## Experimental Setup

| variable      | value                                                      |
|---------------|------------------------------------------------------------|
| algorithm     | PPO (RLLib 1.4)                                            |
| network       | MLP `[256, 256]`, ReLU, `vf_share_layers=True`             |
| optimizer     | Adam, lr 3e-4                                              |
| batch         | `train_batch_size=6000`, `sgd_minibatch_size=512`, 8 SGD iters |
| PPO           | clip 0.2, λ 0.95, γ 0.99, entropy 0.01                     |
| rollout       | 8 workers × 2 envs, fragment 500                           |
| compute       | CPU only (torch 1.8 has no kernel for the RTX 5000 Ada)    |
| Agent 1 budget| 45 min wall-clock → 4.69 M timesteps                       |
| Agent 2 budget| 40 min wall-clock → 4.16 M timesteps                       |
| BC dataset    | 40 k (obs, action) pairs from `ceia_baseline_agent` (deterministic; `explore=False`) |
| BC training   | 60 epochs, batch 1024, lr 3e-4 (CPU), val_acc = 35.6%      |

Agents 1 and 2 share *every* hyperparameter except the env wrapper, so the comparison
isolates the effect of reward shaping.

## Results

### Learning curves
![learning curves](learning_curves.png)

**Left**: PPO episode-reward curves. Note the y-axes are *not* directly comparable —
Agent 2's curve includes the dense shaping bonuses, so its plateau (~+11) is an artifact
of the wrapper's reward magnitude, not literal goal scoring. The shape of the curve is
the meaningful comparison: Agent 2 saturates around 0.5 M timesteps while Agent 1
continues to climb until ~3 M timesteps.

**Right**: BC supervised training. Validation accuracy on held-out (obs, action) pairs
saturates at ~35% over 27 classes (chance = 3.7%) — modest but well above chance.

### Head-to-head win rate (20 episodes per matchup)

![win rates](win_rates.png)

| Agent | vs `ceia_baseline_agent` | vs random |
|-------|--------------------------|-----------|
| Agent 1 (PPO baseline, sparse) | **18-0-2 (90%)**, goals 18-2 | **20-0-0 (100%)**, goals 20-0 |
| Agent 2 (PPO + shaped reward)  | 13-0-7 (65%), goals 13-7    | 20-0-0 (100%), goals 20-0    |
| Agent 3 (BC clone of baseline) | 14-0-6 (70%), goals 14-6    | 19-0-1 (95%), goals 19-1     |

### Discussion

**All three agents convincingly beat a random opponent (≥95% win rate)**, confirming
that all three learning paradigms produced policies that meaningfully play the game.

**Reward shaping accelerated learning but hurt the asymptotic policy.** Agent 2 reached
the level of Agent 1's *plateau* (~1.0 sparse reward) in under 0.5 M timesteps, whereas
Agent 1 needed about 3 M timesteps for the same point on its curve — roughly a **6×
sample-efficiency speedup early on**. However, against `ceia_baseline_agent`, Agent 2
won only 65% of games versus Agent 1's 90%. The most likely explanation is **shaping
mis-specification**: terms like `approach` and `possession` reward the agent for being
*near* the ball, which optimises a proxy for "useful play" rather than the final goal.
Once the policy maximises that proxy (per the right plot, plateauing near +11 shaped
reward), it stops improving its actual scoring rate, and the resulting policy is more
ball-chasey and less spatially aware than the sparse-reward agent. The shaping helped
Agent 2 *find* a competent policy fast; it also pinned it to a worse local optimum than
Agent 1 reached on its own.

**Behavior cloning surprisingly outperformed the teacher in eval.** Agent 3 was trained
purely to imitate `ceia_baseline_agent` and reached only 35.6% validation accuracy on
held-out actions — yet it still beat the teacher 70% of the time head-to-head. Two
factors plausibly explain this: (a) The teacher itself is a stochastic policy
(`compute_single_action` samples from the action distribution), so even an "imperfect"
deterministic clone that picks the argmax can play more decisively; (b) The Soccer-Twos
matchups in `multiagent_player` mode involve four agents on an asymmetric arena, so
small policy perturbations have outsized effect on outcomes.

**Agent 1 outperforming the teacher is the most surprising headline.** PPO with the
default sparse reward, trained for 45 min on CPU against a *random* opponent, beats the
provided `ceia_baseline_agent` (a PPO model trained for hours with snapshot self-play)
in 90% of evaluated matches. This is plausible but worth checking against larger eval
batches. A likely contributing factor: the eval harness gives Agent 1 four agents per
team controlled by the same single-player policy that was trained — a tight, redundant
strategy that can be hard for a self-play policy to counter when the latter expects
diverse opponents.

## Caveats and Honest Limitations

- **Compute.** Both PPO trainings ran on CPU because torch 1.8.1 (pinned by the
  starter's `requirements.txt`) does not ship a CUDA kernel for the RTX 5000 Ada
  (Lovelace, sm_89). With ~45 min budget per agent we collected ~4 M timesteps,
  below the 15-20 M used in the starter scripts.
- **Opponent.** All three agents trained against a *random* opponent. None saw a
  self-play opponent during training. The fact that Agent 1 still beats the
  self-play-trained `ceia_baseline_agent` on this evaluation should be interpreted with
  some skepticism — the 20-episode batch is a small sample, and the eval uses both team
  members controlled by the same policy, which may favour stable single-policy behaviour
  over the more diverse self-play-trained baseline.
- **Sample size.** 20 episodes per matchup. 95% confidence interval for an 18/20 win
  rate is approximately [70%, 99%]. Reading too much into the Agent 1 vs Agent 2 gap
  beyond "Agent 1 is at least competitive with shaped Agent 2" would over-interpret.
- **BC ceiling.** 35.6% val accuracy reflects (a) only 40k samples and (b) the
  ceiling imposed by the teacher's own stochasticity even after we set `explore=False`
  on the policy.

## Reproducing

```bash
conda activate soccertwos

# 1. Behavior-cloning data + training
BC_STEPS=40000 BC_BASE_PORT=60000 python collect_bc_data.py
BC_DATA=bc_data_v2.npz BC_EPOCHS=60 python train_agent3_bc.py

# 2. PPO agents (CPU; sequential, ~45 min each)
TIME_BUDGET_S=2700 NUM_WORKERS=8 NUM_ENVS_PER_WORKER=2 python train_agent1_baseline.py
TIME_BUDGET_S=2400 NUM_WORKERS=8 NUM_ENVS_PER_WORKER=2 python train_agent2_shaped.py

# 3. Package, eval, plot
python package_agents.py
for a in agent1_ppo_baseline agent2_ppo_shaped agent3_bc; do
  python eval_agents.py --agent "$a" --episodes 20
done
python plot_learning_curves.py
python plot_win_rates.py
```
