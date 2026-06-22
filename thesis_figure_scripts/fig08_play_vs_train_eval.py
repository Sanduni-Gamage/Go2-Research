"""Figure 5.8 — Evaluation under three regimes.

Bars compare baseline (model_242100.pt) and Option C final (model_251350.pt)
on three evaluation regimes:

  TRAIN-stochastic : original training rollouts (DR on, curriculum on,
                     stochastic policy)
  CONTROLLED       : deterministic policy + DR on + curriculum on
                     (this script's eval_train_metrics.py)
  PLAY             : deterministic policy + DR off + curriculum off
                     (this script's eval_play_metrics.py)
"""
import json
import numpy as np
import matplotlib.pyplot as plt

OUT = "/home/anyone/projects/sim_to_real/thesis_figures/fig08_play_vs_train_eval.png"

# Pre-computed JSONs from eval_play_metrics.py / eval_train_metrics.py
PATHS = {
    "baseline_PLAY":       "/home/anyone/projects/sim_to_real/eval_play_metrics_baseline.json",
    "baseline_CONTROLLED": "/home/anyone/projects/sim_to_real/eval_train_metrics_baseline.json",
    "run15_PLAY":          "/home/anyone/projects/sim_to_real/eval_play_metrics_run15.json",
    "run15_CONTROLLED":    "/home/anyone/projects/sim_to_real/eval_train_metrics_run15.json",
}
# Training-rollout convergence stats (300-iter tail), from the audit:
TRAIN_BASELINE  = dict(fall=0.19,    reward=54.83, ep_len=873)
TRAIN_RUN15     = dict(fall=0.1914,  reward=54.83, ep_len=868)

def load(p):
    with open(p) as f:
        return json.load(f)

play_b  = load(PATHS["baseline_PLAY"])
ctrl_b  = load(PATHS["baseline_CONTROLLED"])
play_r  = load(PATHS["run15_PLAY"])
ctrl_r  = load(PATHS["run15_CONTROLLED"])

regimes = ["TRAIN-rollout\n(stochastic, DR on, curr on)",
           "CONTROLLED\n(deterministic, DR on, curr on)",
           "PLAY\n(deterministic, DR off, curr off)"]

fall_base = [TRAIN_BASELINE["fall"],    ctrl_b["fall_rate"], play_b["fall_rate"]]
fall_r15  = [TRAIN_RUN15["fall"],       ctrl_r["fall_rate"], play_r["fall_rate"]]

rew_base  = [TRAIN_BASELINE["reward"],  ctrl_b["mean_episode_reward"], play_b["mean_episode_reward"]]
rew_r15   = [TRAIN_RUN15["reward"],     ctrl_r["mean_episode_reward"], play_r["mean_episode_reward"]]

eplen_base = [TRAIN_BASELINE["ep_len"], ctrl_b["mean_episode_length"], play_b["mean_episode_length"]]
eplen_r15  = [TRAIN_RUN15["ep_len"],    ctrl_r["mean_episode_length"], play_r["mean_episode_length"]]

x = np.arange(3); w = 0.36
fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

def panel(ax, vb, vr, title, ylab, fmt="{:.2f}", ymax=None):
    b1 = ax.bar(x - w/2, vb, w, label="baseline 242100", color="#1f77b4", edgecolor="black")
    b2 = ax.bar(x + w/2, vr, w, label="Run 15  251350", color="#d62728", edgecolor="black")
    ax.set_xticks(x); ax.set_xticklabels(regimes, fontsize=8)
    ax.set_ylabel(ylab); ax.set_title(title)
    if ymax is not None: ax.set_ylim(0, ymax)
    ax.grid(alpha=0.3, axis="y")
    for bb, v in zip(list(b1) + list(b2), vb + vr):
        ax.text(bb.get_x() + bb.get_width()/2, v, fmt.format(v),
                ha="center", va="bottom", fontsize=8)

panel(axes[0], fall_base, fall_r15,
      "Fall rate (lower is better)", "fall rate", "{:.3f}", ymax=0.30)
panel(axes[1], rew_base, rew_r15,
      "Mean episode reward", "reward", "{:.1f}")
panel(axes[2], eplen_base, eplen_r15,
      "Mean episode length (max 1000)", "steps", "{:.0f}", ymax=1100)

axes[0].legend(loc="upper right", fontsize=8)

plt.suptitle("Evaluation across three regimes "
             "(50 envs × 1000 steps for CONTROLLED and PLAY)",
             fontsize=11, y=1.03)
plt.tight_layout()
plt.savefig(OUT, dpi=160, bbox_inches="tight")
print(f"Saved {OUT}")
