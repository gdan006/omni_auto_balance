"""Ground-contact termination for one-env MuJoCo classic evaluation."""
import numpy as np
import torch


def body_ground_contact(env):
    sim = env.simulator
    model, data = sim.backend.model, sim.backend.data
    # Robot IDs are explicit: exclude terrain and other scene objects.
    robot_ids = set(int(i) for i in sim.body_ids)
    allowed = set()
    for name, body_id in zip(sim.body_names, sim.body_ids):
        if 'ankle_roll' in name or 'foot' in name:
            allowed.add(int(body_id))
    hits = set()
    for contact in data.contact[:data.ncon]:
        if contact.dist > 0:
            continue
        a, b = (int(model.geom_bodyid[int(g)]) for g in contact.geom)
        for body, other in ((a, b), (b, a)):
            # Flat evaluation terrain is attached to the world (body 0).
            if other == 0 and body in robot_ids and body not in allowed:
                hits.add(model.body(body).name)
    env._body_ground_hits = sorted(hits)
    return torch.tensor([bool(hits)], dtype=torch.bool, device=env.device)
