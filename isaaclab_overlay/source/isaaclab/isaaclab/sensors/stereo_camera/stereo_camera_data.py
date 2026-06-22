# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
from dataclasses import dataclass, field
from typing import Any


@dataclass
class StereoCameraData:
    """Data container for a stereo camera sensor.

    A stereo camera consists of two cameras (left and right) with a fixed baseline separation.
    This data class provides access to both individual camera outputs as well as combined stereo data.
    """

    ##
    # Frame state (using left camera as reference frame)
    ##

    pos_w: torch.Tensor = None
    """Position of the stereo camera origin (left camera) in world frame.

    Shape is (N, 3) where N is the number of sensors.
    """

    quat_w: torch.Tensor = None
    """Quaternion orientation `(w, x, y, z)` of the stereo camera origin in world frame.

    Shape is (N, 4) where N is the number of sensors.
    """

    ##
    # Camera parameters
    ##

    baseline: float = None
    """The baseline distance between left and right cameras in meters."""

    image_shape: tuple[int, int] = None
    """A tuple containing (height, width) of the camera images."""

    intrinsic_matrices: torch.Tensor = None
    """The intrinsic matrices for the cameras (same for both left and right).

    Shape is (N, 3, 3) where N is the number of sensors.
    """

    ##
    # Left camera data
    ##

    left_output: dict[str, torch.Tensor] = None
    """The retrieved sensor data from the left camera with sensor types as key.

    Common keys include "rgb", "depth", "distance_to_camera", etc.
    """

    left_info: list[dict[str, Any]] = None
    """Additional info from the left camera (e.g., semantic labels)."""

    ##
    # Right camera data
    ##

    right_output: dict[str, torch.Tensor] = None
    """The retrieved sensor data from the right camera with sensor types as key.

    Common keys include "rgb", "depth", "distance_to_camera", etc.
    """

    right_info: list[dict[str, Any]] = None
    """Additional info from the right camera (e.g., semantic labels)."""

    ##
    # Center RGB camera data (for cameras like OAK-D that have a third center camera)
    ##

    center_output: dict[str, torch.Tensor] | None = None
    """The retrieved sensor data from the center RGB camera (if available).

    This is used for cameras like OAK-D Pro that have a dedicated high-resolution center RGB camera
    in addition to the stereo pair.
    """

    center_info: list[dict[str, Any]] | None = None
    """Additional info from the center camera (e.g., semantic labels)."""
