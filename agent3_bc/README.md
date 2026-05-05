# Agent 3 — Behavior Cloning (Imitation Learning)

**Agent name:** BCClone

**Author(s):** Kelvin Yang (qiaoyu.kelvin.yang@gmail.com)

## Description

A small MLP (336 → 256 → 256 → 27) trained via supervised cross-entropy on
(observation, discrete-action) pairs collected by rolling out the provided
`ceia_baseline_agent` against random opponents. No reward signal involved at
training time — pure imitation.

- Algorithm: Behavior Cloning (cross-entropy)
- Teacher: `ceia_baseline_agent` (PPO selfplay PPO checkpoint shipped with the assignment)
- Network: same shape as Agents 1/2 for fair comparison
- Rubric criterion: **imitation learning**
