"""Plot overlaid learning curves from the two PPO progress.csv files,
plus the BC training log. Saves learning_curves.png in the cwd.
"""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def load_ppo_progress(name):
    pat = os.path.join("ray_results", name, "*", "progress.csv")
    files = glob.glob(pat)
    if not files:
        return None
    files.sort()
    df = pd.read_csv(files[-1])
    return df


def main():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # PPO curves: episode_reward_mean vs timesteps_total
    for name, label, color in [
        ("AGENT1_PPO_BASELINE", "Agent 1: PPO baseline (sparse)", "#1f77b4"),
        ("AGENT2_PPO_SHAPED", "Agent 2: PPO + shaped reward", "#d62728"),
    ]:
        df = load_ppo_progress(name)
        if df is None:
            print(f"[plot] no progress for {name}")
            continue
        x = df.get("timesteps_total", df.index)
        y = df.get("episode_reward_mean")
        if y is None:
            continue
        axes[0].plot(x, y, label=label, color=color, lw=2)

    axes[0].set_xlabel("env timesteps")
    axes[0].set_ylabel("episode_reward_mean")
    axes[0].set_title("PPO learning curves")
    axes[0].legend(loc="best")
    axes[0].grid(True, alpha=0.3)

    # BC log
    bc_log = "agent3_bc/train_log.csv"
    if os.path.isfile(bc_log):
        df = pd.read_csv(bc_log)
        axes[1].plot(df["epoch"], df["train_loss"], label="train", color="#2ca02c")
        axes[1].plot(df["epoch"], df["val_loss"], label="val", color="#9467bd", ls="--")
        ax2 = axes[1].twinx()
        ax2.plot(df["epoch"], df["val_acc"], label="val_acc", color="#ff7f0e", ls=":")
        ax2.set_ylabel("val accuracy", color="#ff7f0e")
        axes[1].set_xlabel("epoch")
        axes[1].set_ylabel("cross-entropy loss")
        axes[1].set_title("Agent 3: behavior-cloning training")
        axes[1].legend(loc="upper right")
        axes[1].grid(True, alpha=0.3)
    else:
        axes[1].text(0.5, 0.5, "BC log not found", ha="center", va="center")

    plt.tight_layout()
    out = "learning_curves.png"
    plt.savefig(out, dpi=120)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
