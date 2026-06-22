# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
from dataclasses import dataclass


@dataclass
class MagnetometerData:
    """Data container for the Magnetometer sensor."""

    pos_w: torch.Tensor = None
    """Position of the sensor origin in world frame.

    Shape is (N, 3), where ``N`` is the number of environments.
    """

    quat_w: torch.Tensor = None
    """Orientation of the sensor origin in quaternion ``(w, x, y, z)`` in world frame.

    Shape is (N, 4), where ``N`` is the number of environments.
    """

    mag_field_w: torch.Tensor = None
    """Magnetic field vector in world frame.

    Shape is (N, 3), where ``N`` is the number of environments.
    This is the configured world-frame magnetic field direction, typically pointing toward magnetic north.
    """

    mag_field_b: torch.Tensor = None
    """Magnetic field vector in body (sensor) frame.

    Shape is (N, 3), where ``N`` is the number of environments.
    This is the primary output of the magnetometer - the world magnetic field transformed into the sensor's
    local coordinate frame. Used for heading estimation and compass-like functionality.
    """
