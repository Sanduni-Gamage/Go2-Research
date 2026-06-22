# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from isaaclab.markers import VisualizationMarkersCfg
from isaaclab.markers.config import BLUE_ARROW_X_MARKER_CFG
from isaaclab.utils import configclass

from ..sensor_base_cfg import SensorBaseCfg
from .magnetometer import Magnetometer


@configclass
class MagnetometerCfg(SensorBaseCfg):
    """Configuration for a Magnetometer sensor."""

    class_type: type = Magnetometer

    @configclass
    class OffsetCfg:
        """The offset pose of the sensor's frame from the sensor's parent frame."""

        pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
        """Translation w.r.t. the parent frame. Defaults to (0.0, 0.0, 0.0)."""

        rot: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
        """Quaternion rotation (w, x, y, z) w.r.t. the parent frame. Defaults to (1.0, 0.0, 0.0, 0.0)."""

    offset: OffsetCfg = OffsetCfg()
    """The offset pose of the sensor's frame from the sensor's parent frame. Defaults to identity."""

    magnetic_field: tuple[float, float, float] = (1.0, 0.0, 0.0)
    """The magnetic field direction in world frame. Defaults to (1.0, 0.0, 0.0), i.e., magnetic north along +X axis.

    This defines the direction of the Earth's magnetic field in the simulation world. The vector will be
    normalized and scaled by :attr:`magnetic_field_magnitude`.
    """

    magnetic_field_magnitude: float = 1.0
    """The magnitude of the magnetic field. Defaults to 1.0 (normalized).

    This scaling factor is applied to the normalized magnetic field direction. A value of 1.0 means
    the output is a unit vector pointing toward magnetic north.
    """

    visualizer_cfg: VisualizationMarkersCfg = BLUE_ARROW_X_MARKER_CFG.replace(
        prim_path="/Visuals/Magnetometer/magnetic_field"
    )
    """The configuration object for the visualization markers. Defaults to BLUE_ARROW_X_MARKER_CFG.

    This attribute is only used when debug visualization is enabled.
    """
