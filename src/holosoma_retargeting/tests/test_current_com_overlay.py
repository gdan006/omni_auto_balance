"""CoM stays projected and current support replaces, rather than trails, prior frames."""

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
from holosoma_retargeting.src import motion_overlay as overlay
from holosoma_retargeting.src.balance import sole_polygon


@pytest.mark.parametrize("with_original", [False, True])
def test_current_hull_dot_flight_and_seek_without_history(monkeypatch, with_original):
    sole = np.array([[-0.06, -0.03, 0], [-0.06, 0.03, 0], [0.06, -0.03, 0], [0.06, 0.03, 0]])
    feet = np.tile(np.vstack([sole + [0, 0.10, 0], sole + [0, -0.10, 0]]), (4, 1, 1))
    feet[:, :, 0] += np.arange(4)[:, None]
    com = np.array([[i + 0.4, 0.2, 0.7] for i in range(4)])  # Deliberately outside the hull.
    sides = np.repeat([0, 1], 4)
    contacts = np.array([[1, 1], [1, 0], [0, 0], [0, 1]], dtype=bool)
    monkeypatch.setattr(
        overlay,
        "load_support_overlay",
        lambda *_: (com, feet, sides, contacts, 0.1, 0.005, 0.03, "recorded algorithm contacts"),
    )
    baseline_com = np.array([[i - 0.1, -0.2, 0.7] for i in range(4)])
    monkeypatch.setattr(
        overlay, "load_original_com", lambda *_: (baseline_com if with_original else None, "test baseline")
    )
    handles = {}

    def add(name, **kwargs):
        assert name not in handles
        handles[name] = SimpleNamespace(**kwargs)
        return handles[name]

    callbacks = []

    def checkbox(*_a, **kw):
        return SimpleNamespace(value=kw["initial_value"], on_update=callbacks.append)

    server = SimpleNamespace(
        scene=SimpleNamespace(add_point_cloud=add, add_line_segments=add, add_mesh_simple=add),
        gui=SimpleNamespace(
            add_folder=lambda _: nullcontext(),
            add_checkbox=checkbox,
            add_markdown=lambda text: SimpleNamespace(content=text),
        ),
    )
    update = overlay.create_motion_overlay(server, SimpleNamespace(loop=False), np.zeros((4, 7)), 0, 30)
    for frame in [0, 1, 2, 3, 0]:
        update(frame, 0)
        assert len(handles) == (5 if with_original else 4)  # Constant scene size, no trails.
        dot = handles["/motion/current_com_xy"]
        expected_x = frame + 0.4
        np.testing.assert_allclose(dot.points, [[expected_x, 0.2, 0.145]])
        np.testing.assert_array_equal(dot.colors, [[255, 20, 20]])
        assert 0 < dot.point_size <= 0.03 and dot.visible
        for key in ["current_support_hull", "current_support_fill", "current_xcom_gate"]:
            assert handles[f"/motion/{key}"].visible == contacts[frame].any()
        if with_original:
            old = handles["/motion/original_omni_com_xy"]
            np.testing.assert_allclose(old.points, [[frame - 0.1, -0.2, 0.15]])
            assert old.visible
        if contacts[frame].any():
            expected = sole_polygon(feet[frame, contacts[frame, sides]], 0.005)
            np.testing.assert_allclose(
                handles["/motion/current_support_hull"].points, overlay._segments(expected, 0.12)
            )


def test_saved_geometry_and_algorithm_parameters_used_without_loading_robot(tmp_path):
    path = tmp_path / "motion.npz"
    com = np.tile([0, 0, 0.7], (5, 1))
    feet = np.zeros((5, 8, 3))
    np.savez(
        path,
        balance_com=com,
        balance_feet_after=feet,
        balance_foot_sides=np.repeat([0, 1], 4),
        balance_contacts=np.ones((5, 2)),
        balance_ground_height=0.2,
        balance_support_margin=0.007,
        balance_xcom_support_padding=0.04,
        balance_xcom_trigger_threshold=0.015,
    )
    cfg = SimpleNamespace(qpos_npz=str(path))  # No model needed for recorded metadata.
    result = overlay.load_support_overlay(cfg, np.zeros((5, 36)), 29, 30)
    np.testing.assert_array_equal(result[0], com)
    np.testing.assert_array_equal(result[1], feet)
    assert result[4] == 0.2 and result[5] == 0.007
    assert result[6] == pytest.approx(0.055)
    assert result[7] == "recorded algorithm contacts"


@pytest.mark.parametrize('omni_mode', [False, True])
def test_height_filtered_hull_excludes_airborne_foot_until_actual_touchdown(tmp_path, monkeypatch, omni_mode):
    sole = np.array([[-.06, -.03, 0], [-.06, .03, 0], [.06, -.03, 0], [.06, .03, 0]])
    feet = np.tile(np.vstack([sole, sole + [1., 0, 0]]), (3, 1, 1))
    feet[0, 4:, 2] = .2
    contacts = np.array([[True, True], [True, True], [False, False]])
    mask = feet[:, :, 2] <= .03
    path = tmp_path / "height_contacts.npz"
    np.savez(path, balance_support_marker_mask=mask, balance_contact_ground_tolerance=.03,
             balance_contacts_source=contacts)
    monkeypatch.setattr(overlay, "load_support_overlay", lambda *_: (
        np.tile([0, 0, .7], (3, 1)), feet, np.repeat([0, 1], 4), contacts, 0., 0., 0., "height filtered"
    ))
    monkeypatch.setattr(overlay, "load_original_com", lambda *_: (None, "none"))
    handles = {}

    def add(name, **kwargs):
        handles[name] = SimpleNamespace(**kwargs)
        return handles[name]

    server = SimpleNamespace(
        scene=SimpleNamespace(add_point_cloud=add, add_line_segments=add, add_mesh_simple=add),
        gui=SimpleNamespace(add_folder=lambda _: nullcontext(),
                            add_checkbox=lambda *a, **kw: SimpleNamespace(value=kw['initial_value'], on_update=lambda cb: None),
                            add_markdown=lambda text: SimpleNamespace(content=text)),
    )
    config = SimpleNamespace(loop=False, qpos_npz=path, support_contact_mode='omni' if omni_mode else 'recorded')
    update = overlay.create_motion_overlay(server, config, np.zeros((3, 7)), 0, 30)
    hull = handles['/motion/current_support_hull']
    for u in [0., .5, .9]:
        update(0, u)
        assert hull.visible
        assert (hull.points[:, :, 0].max() > 1.) if omni_mode else (hull.points[:, :, 0].max() <= .061)
    update(1, 0.)
    assert hull.visible and hull.points[:, :, 0].max() > 1.
    update(2, 0.)
    assert not hull.visible


@pytest.mark.parametrize('explicit', [False, True])
def test_overlay_uses_omni_hull_schedule_instead_of_fk_contacts(tmp_path, explicit):
    path = tmp_path / 'omni_contacts.npz'
    source = np.array([[False, False], [True, False], [False, True]])
    np.savez(path, balance_com=np.zeros((3, 3)), balance_feet_after=np.zeros((3, 8, 3)),
             balance_foot_sides=np.repeat([0, 1], 4), balance_contacts=np.zeros((3, 2), bool),
             balance_contacts_source=source, balance_hull_contacts=source,
             balance_hull_contact_mode='omni_source_schedule')
    config = SimpleNamespace(qpos_npz=path, support_contact_mode='omni' if explicit else 'recorded')
    result = overlay.load_support_overlay(config, np.zeros((3, 7)), 0, 30.)
    np.testing.assert_array_equal(result[3], source)
    assert 'Omni source schedule' in result[-1]


@pytest.mark.parametrize('height_variant', [False, True])
def test_one_real_point_admits_whole_footprint_but_never_an_airborne_foot(tmp_path, monkeypatch, height_variant):
    sole = np.array([[-.06, -.03, .04], [-.06, .03, .04], [.06, -.03, .04], [.06, .03, .04]])
    feet = np.tile(np.vstack([sole, sole + [1., 0, 0]]), (2, 1, 1))
    feet[0, 0, 2] = .005  # Left heel sphere surface touches; remaining points may be raised.
    feet[1, 0, 2] = .04
    path = tmp_path / 'one_ground_point.npz'
    np.savez(path, balance_support_marker_mask=np.ones((2, 8), dtype=bool),
             balance_contact_ground_tolerance=.003, balance_marker_heights=np.full(8, .005),
             balance_contact_admission='one_ground_point_per_foot', balance_contact_penetration_tolerance=.001,
             **(dict(balance_hull_contacts=np.ones((2, 2), dtype=bool),
                     balance_hull_contact_mode='omni_source_height', balance_hull_maximum_clearance=.020)
                if height_variant else {}))
    monkeypatch.setattr(overlay, 'load_support_overlay', lambda *_: (
        np.tile([0, 0, .7], (2, 1)), feet, np.repeat([0, 1], 4), np.ones((2, 2), dtype=bool),
        0., 0., 0., 'one ground point per foot'
    ))
    monkeypatch.setattr(overlay, 'load_original_com', lambda *_: (None, 'none'))
    handles = {}

    def add(name, **kwargs):
        handles[name] = SimpleNamespace(**kwargs)
        return handles[name]

    server = SimpleNamespace(
        scene=SimpleNamespace(add_point_cloud=add, add_line_segments=add, add_mesh_simple=add),
        gui=SimpleNamespace(add_folder=lambda _: nullcontext(),
                            add_checkbox=lambda *a, **kw: SimpleNamespace(value=kw['initial_value'], on_update=lambda cb: None),
                            add_markdown=lambda text: SimpleNamespace(content=text)),
    )
    update = overlay.create_motion_overlay(server, SimpleNamespace(loop=False, qpos_npz=path), np.zeros((2, 7)), 0, 30)
    hull = handles['/motion/current_support_hull']
    assert hull.visible and hull.points[:, :, 0].max() <= .061
    assert hull.points.shape[0] == 4
    update(0, .5)  # Clearance is 17.5 mm: allowed only by the 20 mm variant.
    assert hull.visible == height_variant
    update(0, .9)  # Clearance is 31.5 mm: neither policy includes this foot.
    assert not hull.visible
    update(1, 0.)
    assert not hull.visible
