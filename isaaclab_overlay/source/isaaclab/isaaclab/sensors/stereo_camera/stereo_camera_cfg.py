# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from dataclasses import MISSING
from typing import Literal

from isaaclab.sim import PinholeCameraCfg, FisheyeCameraCfg
from isaaclab.utils import configclass

from ..sensor_base_cfg import SensorBaseCfg
from .stereo_camera import StereoCamera


@configclass
class StereoCameraCfg(SensorBaseCfg):
    """Configuration for a stereo camera sensor.

    A stereo camera consists of two cameras (left and right) separated by a baseline distance.
    Both cameras share the same intrinsic parameters (focal length, resolution, etc.) but are
    offset horizontally by the baseline distance.

    The sensor origin is at the left camera position. The right camera is offset along the
    local Y-axis (negative Y for standard stereo configuration where right camera is to the
    right when looking from behind the cameras).
    """

    @configclass
    class OffsetCfg:
        """The offset pose of the sensor's frame from the sensor's parent frame."""

        pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
        """Translation w.r.t. the parent frame. Defaults to (0.0, 0.0, 0.0)."""

        rot: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
        """Quaternion rotation (w, x, y, z) w.r.t. the parent frame. Defaults to (1.0, 0.0, 0.0, 0.0)."""

        convention: Literal["opengl", "ros", "world"] = "ros"
        """The convention in which the frame offset is applied. Defaults to "ros".

        - ``"opengl"`` - forward axis: ``-Z`` - up axis: ``+Y``
        - ``"ros"``    - forward axis: ``+Z`` - up axis: ``-Y``
        - ``"world"``  - forward axis: ``+X`` - up axis: ``+Z``
        """

    class_type: type = StereoCamera

    offset: OffsetCfg = OffsetCfg()
    """The offset pose of the stereo camera origin (left camera) from the parent frame."""

    spawn: PinholeCameraCfg | FisheyeCameraCfg | None = MISSING
    """Spawn configuration for the cameras.

    This configuration is used for both left and right cameras. The cameras share the same
    intrinsic parameters.
    """

    baseline: float = MISSING
    """The baseline distance between the left and right cameras in meters.

    The right camera is positioned at (0, -baseline, 0) relative to the left camera
    in the sensor's local frame (ROS convention where Y points left).
    """

    depth_clipping_behavior: Literal["max", "zero", "none"] = "none"
    """Clipping behavior for depth values exceeding the maximum. Defaults to "none"."""

    data_types: list[str] = ["rgb", "distance_to_camera"]
    """List of sensor data types to enable. Defaults to ["rgb", "distance_to_camera"].

    Common types: "rgb", "depth", "distance_to_camera", "distance_to_image_plane",
    "normals", "semantic_segmentation", "instance_segmentation_fast".
    """

    width: int = MISSING
    """Width of the images in pixels."""

    height: int = MISSING
    """Height of the images in pixels."""

    enable_center_camera: bool = False
    """Whether to enable a center RGB camera (like OAK-D Pro). Defaults to False."""

    center_camera_spawn: PinholeCameraCfg | FisheyeCameraCfg | None = None
    """Spawn configuration for the optional center camera. Only used if enable_center_camera is True."""

    center_camera_width: int | None = None
    """Width of the center camera image. If None, uses the same as stereo cameras."""

    center_camera_height: int | None = None
    """Height of the center camera image. If None, uses the same as stereo cameras."""

    center_camera_data_types: list[str] | None = None
    """Data types for center camera. If None, uses ["rgb"]."""

    update_latest_camera_pose: bool = False
    """Whether to update the latest camera pose when fetching data. Defaults to False."""

    semantic_filter: str | list[str] = "*:*"
    """Semantic filter predicate for segmentation data. Defaults to "*:*"."""

    colorize_semantic_segmentation: bool = True
    """Whether to colorize semantic segmentation images. Defaults to True."""

    colorize_instance_id_segmentation: bool = True
    """Whether to colorize instance ID segmentation images. Defaults to True."""

    colorize_instance_segmentation: bool = True
    """Whether to colorize instance segmentation images. Defaults to True."""


# ===========================
# Pre-configured Stereo Cameras
# ===========================


def ZED2i_StereoCameraCfg(
    prim_path: str,
    update_period: float = 0.0,
    resolution: Literal["2K", "1080p", "720p"] = "720p",
    data_types: list[str] | None = None,
    offset: StereoCameraCfg.OffsetCfg | None = None,
) -> StereoCameraCfg:
    """Create a configuration for the StereoLabs ZED2i stereo camera.

    The ZED2i is a stereo camera with:
    - Baseline: 120mm
    - Horizontal FOV: 110 degrees (wide mode)
    - Depth range: 0.3m - 20m

    Args:
        prim_path: The prim path for the stereo camera.
        update_period: Update period for the sensor. Defaults to 0.0 (every frame).
        resolution: Camera resolution preset. Options: "2K", "1080p", "720p". Defaults to "720p".
        data_types: Data types to capture. Defaults to ["rgb", "distance_to_camera"].
        offset: Offset configuration. Defaults to identity.

    Returns:
        A StereoCameraCfg configured for ZED2i.
    """
    # Resolution presets for ZED2i
    resolutions = {
        "2K": (2208, 1242),
        "1080p": (1920, 1080),
        "720p": (1280, 720),
    }
    width, height = resolutions[resolution]

    # ZED2i has 110 degree horizontal FOV
    # Calculate focal length from FOV: f = (w/2) / tan(hfov/2)
    # For 110 deg HFOV: focal_length_pixels = width / (2 * tan(55 deg))
    import math
    hfov_rad = math.radians(110)
    focal_length_pixels = width / (2 * math.tan(hfov_rad / 2))

    # Convert to USD camera parameters (focal length in cm, aperture in cm)
    # Using standard 35mm film equivalent calculations
    # horizontal_aperture (cm) = focal_length (cm) * width / focal_length_pixels
    # We use a standard focal length of 2.12mm = 0.212cm for ZED2i
    focal_length_cm = 0.212  # 2.12mm
    horizontal_aperture_cm = focal_length_cm * width / focal_length_pixels

    spawn_cfg = PinholeCameraCfg(
        focal_length=focal_length_cm,
        horizontal_aperture=horizontal_aperture_cm,
        clipping_range=(0.3, 20.0),  # ZED2i depth range
    )

    return StereoCameraCfg(
        prim_path=prim_path,
        update_period=update_period,
        offset=offset if offset is not None else StereoCameraCfg.OffsetCfg(),
        spawn=spawn_cfg,
        baseline=0.12,  # 120mm
        width=width,
        height=height,
        data_types=data_types if data_types is not None else ["rgb", "distance_to_camera"],
    )


def OAKDProWide_StereoCameraCfg(
    prim_path: str,
    update_period: float = 0.0,
    data_types: list[str] | None = None,
    enable_center_camera: bool = True,
    center_resolution: Literal["12MP", "4K", "1080p"] = "1080p",
    offset: StereoCameraCfg.OffsetCfg | None = None,
) -> StereoCameraCfg:
    """Create a configuration for the Luxonis OAK-D Pro Wide stereo camera.

    The OAK-D Pro Wide features:
    - Stereo baseline: 75mm
    - Stereo resolution: 1280x800
    - Wide FOV: ~150 degrees diagonal
    - Optional center RGB camera (IMX378, up to 12MP)

    Args:
        prim_path: The prim path for the stereo camera.
        update_period: Update period for the sensor. Defaults to 0.0 (every frame).
        data_types: Data types for stereo cameras. Defaults to ["rgb", "distance_to_camera"].
        enable_center_camera: Whether to enable the center RGB camera. Defaults to True.
        center_resolution: Resolution for center camera. Options: "12MP", "4K", "1080p". Defaults to "1080p".
        offset: Offset configuration. Defaults to identity.

    Returns:
        A StereoCameraCfg configured for OAK-D Pro Wide.
    """
    import math

    # OAK-D Pro Wide stereo cameras: 1280x800, ~150 deg diagonal FOV
    stereo_width, stereo_height = 1280, 800

    # Calculate HFOV from diagonal FOV (150 deg) and aspect ratio
    # diagonal_fov = 150 deg, aspect = 1280/800 = 1.6
    # hfov = 2 * atan(tan(dfov/2) * cos(atan(h/w)))
    # For wide angle, approximate HFOV ~127 degrees
    hfov_rad = math.radians(127)
    focal_length_pixels = stereo_width / (2 * math.tan(hfov_rad / 2))

    # OAK-D uses OV9282 sensors with ~1.12mm focal length
    focal_length_cm = 0.112  # 1.12mm
    horizontal_aperture_cm = focal_length_cm * stereo_width / focal_length_pixels

    stereo_spawn_cfg = PinholeCameraCfg(
        focal_length=focal_length_cm,
        horizontal_aperture=horizontal_aperture_cm,
        clipping_range=(0.2, 15.0),  # OAK-D depth range
    )

    # Center camera configuration (IMX378 sensor)
    center_resolutions = {
        "12MP": (4056, 3040),
        "4K": (3840, 2160),
        "1080p": (1920, 1080),
    }
    center_width, center_height = center_resolutions[center_resolution]

    # Center camera has ~81 degree HFOV
    center_hfov_rad = math.radians(81)
    center_focal_pixels = center_width / (2 * math.tan(center_hfov_rad / 2))
    center_focal_cm = 0.412  # 4.12mm for IMX378
    center_aperture_cm = center_focal_cm * center_width / center_focal_pixels

    center_spawn_cfg = PinholeCameraCfg(
        focal_length=center_focal_cm,
        horizontal_aperture=center_aperture_cm,
        clipping_range=(0.2, 15.0),
    )

    return StereoCameraCfg(
        prim_path=prim_path,
        update_period=update_period,
        offset=offset if offset is not None else StereoCameraCfg.OffsetCfg(),
        spawn=stereo_spawn_cfg,
        baseline=0.075,  # 75mm
        width=stereo_width,
        height=stereo_height,
        data_types=data_types if data_types is not None else ["rgb", "distance_to_camera"],
        enable_center_camera=enable_center_camera,
        center_camera_spawn=center_spawn_cfg if enable_center_camera else None,
        center_camera_width=center_width if enable_center_camera else None,
        center_camera_height=center_height if enable_center_camera else None,
        center_camera_data_types=["rgb"] if enable_center_camera else None,
    )
