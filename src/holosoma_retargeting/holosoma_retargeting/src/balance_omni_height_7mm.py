"""Separate 7 mm hull variant; inherit the current 20 mm pipeline unchanged."""

from dataclasses import dataclass

from holosoma_retargeting.src.balance_omni_height import OmniHeightConfig, OmniHeightRetargeter


@dataclass(frozen=True)
class OmniHeight7mmConfig(OmniHeightConfig):
    maximum_clearance: float = .007


class OmniHeight7mmRetargeter(OmniHeightRetargeter):
    def __init__(self, *args, omni_height=None, **kwargs):
        super().__init__(*args, omni_height=omni_height or OmniHeight7mmConfig(), **kwargs)
