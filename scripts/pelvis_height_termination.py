"""One-env MuJoCo classic pelvis world-Z termination, sampled before auto-reset."""
import math
import torch


def pelvis_height_below(env, threshold=0.0):
    threshold = float(threshold)
    if not math.isfinite(threshold):
        raise ValueError('Pelvis Z threshold must be finite')
    sim = env.simulator
    body_id = int(sim.body_ids[list(sim.body_names).index('pelvis')])
    height = float(sim.backend.data.xpos[body_id, 2])
    if not math.isfinite(height):
        raise ValueError('Nonfinite pelvis Z')
    triggered = height <= threshold
    env._pelvis_height_sample = dict(pelvis_z_m=height, threshold_m=threshold, triggered=triggered)
    return torch.tensor([triggered], dtype=torch.bool, device=env.device)
