"""Shared utility: parse RSL-RL text logs into a per-iteration table.

Returns a list of dicts, one per Learning iteration block.
Keys: iter, reward, ep_len, terrain_level, fall_rate, time_out, foot_clear,
      track_lin, track_ang, flat_orient, base_height, action_noise_std,
      entropy_loss, err_vel_xy, err_vel_yaw, and each Episode_Reward/*.
"""
import re
import os

ITER_RE = re.compile(r"Learning iteration\s+(\d+)\s*/")
PATS = {
    "reward":         r"Mean reward:\s+([-\d.]+)",
    "ep_len":         r"Mean episode length:\s+([-\d.]+)",
    "action_noise":   r"Mean action noise std:\s+([-\d.]+)",
    "entropy_loss":   r"Mean entropy loss:\s+([-\d.]+)",
    "value_loss":     r"Mean value_function loss:\s+([-\d.]+)",
    "terrain_level":  r"Curriculum/terrain_levels:\s+([-\d.]+)",
    "err_vel_xy":     r"Metrics/base_velocity/error_vel_xy:\s+([-\d.]+)",
    "err_vel_yaw":    r"Metrics/base_velocity/error_vel_yaw:\s+([-\d.]+)",
    "time_out":       r"Episode_Termination/time_out:\s+([-\d.]+)",
    "fall_rate":      r"Episode_Termination/base_contact:\s+([-\d.]+)",
    "r_track_lin":    r"Episode_Reward/track_lin_vel_xy_exp:\s+([-\d.]+)",
    "r_track_ang":    r"Episode_Reward/track_ang_vel_z_exp:\s+([-\d.]+)",
    "r_foot_clear":   r"Episode_Reward/foot_clearance:\s+([-\d.]+)",
    "r_feet_slide":   r"Episode_Reward/feet_slide:\s+([-\d.]+)",
    "r_flat_orient":  r"Episode_Reward/flat_orientation_l2:\s+([-\d.]+)",
    "r_base_height":  r"Episode_Reward/base_height_l2:\s+([-\d.]+)",
    "r_action_rate":  r"Episode_Reward/action_rate_l2:\s+([-\d.]+)",
    "r_alive":        r"Episode_Reward/is_alive:\s+([-\d.]+)",
    "r_feet_air":     r"Episode_Reward/feet_air_time:\s+([-\d.]+)",
    "r_lin_vel_z":    r"Episode_Reward/lin_vel_z_l2:\s+([-\d.]+)",
    "r_ang_vel_xy":   r"Episode_Reward/ang_vel_xy_l2:\s+([-\d.]+)",
}
COMPILED = {k: re.compile(v) for k, v in PATS.items()}


def parse_log(path):
    """Stream-parse a log file into list of dicts."""
    if not os.path.exists(path):
        return []
    rows = []
    cur = None
    with open(path, "r", errors="ignore") as f:
        for line in f:
            m = ITER_RE.search(line)
            if m:
                if cur is not None and "reward" in cur:
                    rows.append(cur)
                cur = {"iter": int(m.group(1))}
                continue
            if cur is None:
                continue
            for key, rx in COMPILED.items():
                mm = rx.search(line)
                if mm:
                    try:
                        cur[key] = float(mm.group(1))
                    except ValueError:
                        pass
                    break
    if cur is not None and "reward" in cur:
        rows.append(cur)
    return rows


def smooth(vals, w=20):
    import numpy as np
    a = np.asarray(vals, dtype=float)
    if len(a) < 2:
        return a
    w = min(w, len(a))
    return np.convolve(a, np.ones(w) / w, mode="same")
