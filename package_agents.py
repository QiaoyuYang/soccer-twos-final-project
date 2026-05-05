"""After PPO training completes, copy each trial's checkpoint dir into the
corresponding agent module folder, then zip each module.

Usage:
    python package_agents.py
"""
import glob
import os
import shutil
import subprocess


HERE = os.path.dirname(os.path.abspath(__file__))


def latest_trial_dir(experiment_name):
    pat = os.path.join(HERE, "ray_results", experiment_name, "PPO_Soccer_*")
    trials = sorted(glob.glob(pat))
    return trials[-1] if trials else None


def copy_trial(experiment_name, agent_dir):
    trial = latest_trial_dir(experiment_name)
    if trial is None:
        print(f"[pkg] no trial found for {experiment_name}")
        return False
    target_root = os.path.join(HERE, agent_dir, "ray_results", experiment_name)
    target = os.path.join(target_root, os.path.basename(trial))
    if os.path.exists(target):
        shutil.rmtree(target)
    os.makedirs(target_root, exist_ok=True)
    print(f"[pkg] copying {trial} -> {target}")
    shutil.copytree(trial, target)
    return True


def zip_module(agent_dir):
    out_zip = os.path.join(HERE, f"{agent_dir}.zip")
    if os.path.exists(out_zip):
        os.remove(out_zip)
    subprocess.check_call(
        ["zip", "-r", "-q", out_zip, agent_dir],
        cwd=HERE,
    )
    print(f"[pkg] wrote {out_zip} ({os.path.getsize(out_zip) / 1e6:.1f} MB)")


def main():
    copy_trial("AGENT1_PPO_BASELINE", "agent1_ppo_baseline")
    copy_trial("AGENT2_PPO_SHAPED", "agent2_ppo_shaped")

    for d in ("agent1_ppo_baseline", "agent2_ppo_shaped", "agent3_bc"):
        zip_module(d)


if __name__ == "__main__":
    main()
