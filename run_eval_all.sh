#!/bin/bash
# Final-phase orchestration: package agents, run all evals, generate plots.
# Run after both PPO trainings finish.
set -e
cd "$(dirname "$0")"
PY=/home/kelvin/miniconda3/envs/soccertwos/bin/python

# 1. Package: copy ray_results into agent dirs, then zip each agent module
$PY package_agents.py

# 2. Eval each agent vs ceia_baseline_agent and vs example_player_agent (random)
EPISODES=${EPISODES:-12}
for agent in agent1_ppo_baseline agent2_ppo_shaped agent3_bc; do
    echo "==============================================="
    echo "Evaluating $agent"
    echo "==============================================="
    BASE_PORT=$((60100 + RANDOM % 1000))
    $PY eval_agents.py --agent "$agent" --episodes "$EPISODES" --base-port "$BASE_PORT" || true
done

# 3. Plot
$PY plot_learning_curves.py

# 4. Show summary
$PY -c "
import json
with open('eval_results.json') as f:
    r = json.load(f)
for agent, d in r.items():
    print(f'{agent}:')
    for k, v in d.items():
        print(f'  {k}: wins={v[\"wins\"]}/{v[\"episodes\"]}  draws={v[\"draws\"]}  losses={v[\"losses\"]}  win_rate={v[\"win_rate\"]:.2f}')
"
