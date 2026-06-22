# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""
Stereo Camera Sensor

Provides support for stereo camera configurations including:
- Generic stereo camera with configurable baseline
- StereoLabs ZED2i preset configuration
- Luxonis OAK-D Pro Wide preset configuration
"""

from .stereo_camera import StereoCamera
from .stereo_camera_cfg import OAKDProWide_StereoCameraCfg, StereoCameraCfg, ZED2i_StereoCameraCfg
from .stereo_camera_data import StereoCameraData
