"""Foot replay comparisons and stance slip diagnostics."""

from contextlib import nullcontext
from types import SimpleNamespace

import holosoma_retargeting.src.foot_placement_overlay as overlay
import numpy as np
from holosoma_retargeting.src.foot_placement_overlay import (
    contact_phases,
    load_foot_comparison,
    stance_motion,
)


def test_stance_motion_resets_at_touchdown_and_ignores_swing():
    feet = np.zeros((6, 2, 3))
    feet[:, 0, 0] = [0, 0.002, 1, 2, 2, 2.003]
    contacts = np.array([[1, 1], [1, 1], [0, 1], [0, 1], [1, 1], [1, 1]], dtype=bool)
    drift, speed = stance_motion(feet, contacts, np.array([0, 1]), 30)
    np.testing.assert_allclose(drift[:, 0], [0, 0.002, 0, 0, 0, 0.003])
    np.testing.assert_allclose(speed[:, 0], [0, 0.06, 0, 0, 0, 0.09])
    assert contact_phases(contacts) == [(0, 0, 1), (1, 0, 5), (0, 4, 5)]


def test_stored_comparison_needs_no_model_or_retarget(tmp_path):
    path = tmp_path / "motion.npz"
    feet = np.zeros((3, 2, 3))
    np.savez(
        path,
        balance_feet_before=feet,
        balance_feet_after=feet + 0.01,
        balance_foot_targets=feet + 0.02,
        balance_foot_sides=np.array([0, 1]),
        balance_contacts=np.ones((3, 2)),
        fps=60,
    )
    old, plan, actual, contacts, sides, fps = load_foot_comparison(path, "nonexistent.xml")
    np.testing.assert_array_equal(old, feet)
    np.testing.assert_array_equal(plan, feet + 0.02)
    np.testing.assert_array_equal(actual, feet + 0.01)
    assert contacts.all() and fps == 60
    np.testing.assert_array_equal(sides, [0, 1])


def test_viewer_replaces_current_frame_and_uses_actual_ik_instead_of_plan(monkeypatch):
    sole = np.array([[-0.06, -0.03, 0], [-0.06, 0.03, 0], [0.06, -0.03, 0], [0.06, 0.03, 0]])
    old = np.tile(np.vstack([sole + [0, 0.09, 0], sole + [0, -0.09, 0]]), (4, 1, 1))
    old[:, :, 0] += np.arange(4)[:, None]
    actual = old + [0.2, 0.1, 0]
    planned = old + [50, 50, 0]  # Deliberately different from the IK result.
    contacts = np.ones((4, 2), dtype=bool)
    sides = np.repeat([0, 1], 4)
    monkeypatch.setattr(overlay, "load_foot_comparison", lambda *_: (old, planned, actual, contacts, sides, 30))
    nodes = {}
    checkbox = SimpleNamespace(value=True, on_update=lambda f: f)

    def add_lines(name, **kwargs):
        assert name not in nodes
        nodes[name] = SimpleNamespace(**kwargs, visible=True)
        return nodes[name]

    server = SimpleNamespace(
        scene=SimpleNamespace(add_line_segments=add_lines),
        gui=SimpleNamespace(
            add_folder=lambda _: nullcontext(),
            add_checkbox=lambda *_a, **_kw: checkbox,
            add_markdown=lambda value: SimpleNamespace(content=value),
        ),
    )
    config = SimpleNamespace(robot_xml="unused.xml", robot_urdf="unused.urdf", qpos_npz="unused.npz")
    update = overlay.create_foot_placement_overlay(server, config)
    for frame in [0, 3, 1, 0]:  # Forward play, seek backward and loop.
        update(frame, 0.5)
        assert len(nodes) == 2
        expected = [old[frame], actual[frame]]
        for node, points in zip(nodes.values(), expected, strict=True):
            assert node.points.shape == (8, 2, 3)  # Two current feet only.
            np.testing.assert_allclose(node.points, overlay._frame_outlines(points, sides))
            assert node.points[:, :, 0].max() < frame + 1  # No future footprints/planned target.
