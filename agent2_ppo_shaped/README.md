# Agent 2 — PPO with Shaped Reward (Reward Modification)

**Agent name:** PPOShaped

**Author(s):** Kelvin Yang (qiaoyu.kelvin.yang@gmail.com)

## Description

Same architecture and training protocol as Agent 1, but trained with a **dense
shaped reward** added on top of the sparse goal reward. Shaping terms (per
step, computed from the env's `info` dict):

| term | description | weight |
| ---- | ----------- | ------ |
| `ball_to_goal` | ball x-velocity (positive = toward opponent goal) | 0.05 |
| `approach`     | reduction in player→ball distance | 0.02 |
| `possession`   | within 1.5m of the ball | 0.005 |
| `ball_x`       | ball on opponent half (linear in x) | 0.001 |

Designed to test whether dense shaping accelerates learning under the
sparse-reward bottleneck of soccer-twos.

- Rubric criterion: **reward modification**
