"""The separate 5 mm variant must leave the 20 mm variant unchanged."""

import numpy as np
import test_contact_velocity as old_tests
from holosoma_retargeting.src.balance_omni_height import OmniHeightConfig, OmniHeightRetargeter
from holosoma_retargeting.src.balance_omni_height_5mm import OmniHeight5mmConfig, OmniHeight5mmRetargeter


def test_separate_height_defaults_and_exact_boundary(tmp_path):
    original, _ = old_tests.make_robot(tmp_path)
    old = OmniHeightRetargeter(original.task_constants, None, balance=original.balance)
    new = OmniHeight5mmRetargeter(original.task_constants, None, balance=original.balance)
    assert OmniHeightConfig().maximum_clearance == old.omni_height.maximum_clearance == .020
    assert OmniHeight5mmConfig().maximum_clearance == new.omni_height.maximum_clearance == .005
    feet = np.zeros((3, 8, 3))
    feet[..., 2] = new._balance_kinematics.marker_heights
    feet[0, :, 2] += .005
    feet[1, :, 2] += .005001
    feet[2, :, 2] += .015
    requested = np.ones((3, 2), dtype=bool)
    np.testing.assert_array_equal(new._height_contacts(feet, requested),
                                  [[True, True], [False, False], [False, False]])
    assert old._height_contacts(feet, requested).all()
    for frame in range(3):
        np.testing.assert_array_equal(new._current_support_contacts(feet[frame], requested[frame]),
                                      new._height_contacts(feet, requested)[frame])
