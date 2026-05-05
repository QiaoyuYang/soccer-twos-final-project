"""Bar chart of win/draw/loss across all agents vs ceia_baseline_agent and random.
Reads eval_results.json. Saves win_rates.png.
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    with open("eval_results.json") as f:
        results = json.load(f)

    agents = list(results.keys())
    nice_names = {
        "agent1_ppo_baseline": "Agent 1\nPPO baseline",
        "agent2_ppo_shaped": "Agent 2\nPPO + shaped",
        "agent3_bc": "Agent 3\nBC clone",
    }

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    for ax, opp_key, opp_name in [
        (axes[0], "vs_ceia_baseline", "vs ceia_baseline_agent"),
        (axes[1], "vs_random", "vs random opponent"),
    ]:
        wins = [results[a][opp_key]["wins"] for a in agents]
        draws = [results[a][opp_key]["draws"] for a in agents]
        losses = [results[a][opp_key]["losses"] for a in agents]
        eps = results[agents[0]][opp_key]["episodes"]
        x = np.arange(len(agents))
        width = 0.6
        ax.bar(x, wins, width, label="W", color="#2ca02c")
        ax.bar(x, draws, width, bottom=wins, label="D", color="#cccccc")
        ax.bar(x, losses, width, bottom=np.array(wins) + np.array(draws), label="L", color="#d62728")
        ax.set_xticks(x)
        ax.set_xticklabels([nice_names.get(a, a) for a in agents])
        # Headroom: bars top out at `eps`, win-rate annotations sit above them,
        # title sits above that. Push ylim up so nothing collides.
        ax.set_ylim(0, eps * 1.18)
        ax.set_ylabel(f"episodes (out of {eps})")
        ax.set_title(opp_name, pad=18)
        ax.legend(loc="lower right")
        ax.grid(axis="y", alpha=0.3)
        for i, a in enumerate(agents):
            wr = results[a][opp_key]["win_rate"]
            ax.text(i, eps + 0.4, f"{wr:.0%}", ha="center", va="bottom", fontweight="bold")

    plt.tight_layout()
    plt.savefig("win_rates.png", dpi=120)
    print("saved win_rates.png")


if __name__ == "__main__":
    main()
