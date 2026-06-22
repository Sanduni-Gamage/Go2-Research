# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
from isaaclab.utils.math import convert_camera_frame_orientation_convention

from ..camera import Camera, CameraCfg
from ..sensor_base import SensorBase
from .stereo_camera_data import StereoCameraData

if TYPE_CHECKING:
    from .stereo_camera_cfg import StereoCameraCfg


class StereoCamera(SensorBase):
    """A stereo camera sensor composed of two (or optionally three) cameras.

    A stereo camera consists of a left and right camera separated by a baseline distance.
    This class manages the individual Camera instances and provides a unified interface
    for accessing stereo data.

    The sensor origin is at the left camera position. The right camera is offset along the
    negative Y-axis in the sensor's local frame (ROS convention).

    Optionally, a center RGB camera can be enabled for cameras like OAK-D Pro that have
    a dedicated high-resolution center camera in addition to the stereo pair.
    """

    cfg: StereoCameraCfg
    """The configuration parameters."""

    def __init__(self, cfg: StereoCameraCfg):
        """Initializes the stereo camera sensor.

        Args:
            cfg: The configuration parameters.
        """
        # Initialize base class
        super().__init__(cfg)

        # Create data container
        self._data = StereoCameraData()

        # Create individual camera configurations
        self._left_camera: Camera | None = None
        self._right_camera: Camera | None = None
        self._center_camera: Camera | None = None

        # Extract base path for camera naming
        # Cameras are spawned directly under the parent prim with distinct names
        base_path = cfg.prim_path.rsplit("/", 1)[0] if "/" in cfg.prim_path else cfg.prim_path
        cam_prefix = cfg.prim_path.rsplit("/", 1)[1] if "/" in cfg.prim_path else "stereo"

        # Create left camera config
        left_cfg = CameraCfg(
            prim_path=f"{base_path}/{cam_prefix}_left",
            update_period=cfg.update_period,
            offset=CameraCfg.OffsetCfg(
                pos=cfg.offset.pos,
                rot=cfg.offset.rot,
                convention=cfg.offset.convention,
            ),
            spawn=cfg.spawn,
            depth_clipping_behavior=cfg.depth_clipping_behavior,
            data_types=cfg.data_types,
            width=cfg.width,
            height=cfg.height,
            update_latest_camera_pose=cfg.update_latest_camera_pose,
            semantic_filter=cfg.semantic_filter,
            colorize_semantic_segmentation=cfg.colorize_semantic_segmentation,
            colorize_instance_id_segmentation=cfg.colorize_instance_id_segmentation,
            colorize_instance_segmentation=cfg.colorize_instance_segmentation,
        )
        self._left_camera = Camera(left_cfg)

        # Create right camera config (offset by baseline along -Y in ROS convention)
        # In ROS convention, Y points left, so right camera is at -baseline
        right_offset_pos = list(cfg.offset.pos)
        # Apply baseline offset in local frame
        # We'll compute the actual world offset during update
        right_cfg = CameraCfg(
            prim_path=f"{base_path}/{cam_prefix}_right",
            update_period=cfg.update_period,
            offset=CameraCfg.OffsetCfg(
                pos=(right_offset_pos[0], right_offset_pos[1] - cfg.baseline, right_offset_pos[2]),
                rot=cfg.offset.rot,
                convention=cfg.offset.convention,
            ),
            spawn=cfg.spawn,
            depth_clipping_behavior=cfg.depth_clipping_behavior,
            data_types=cfg.data_types,
            width=cfg.width,
            height=cfg.height,
            update_latest_camera_pose=cfg.update_latest_camera_pose,
            semantic_filter=cfg.semantic_filter,
            colorize_semantic_segmentation=cfg.colorize_semantic_segmentation,
            colorize_instance_id_segmentation=cfg.colorize_instance_id_segmentation,
            colorize_instance_segmentation=cfg.colorize_instance_segmentation,
        )
        self._right_camera = Camera(right_cfg)

        # Create center camera if enabled
        if cfg.enable_center_camera and cfg.center_camera_spawn is not None:
            center_width = cfg.center_camera_width if cfg.center_camera_width else cfg.width
            center_height = cfg.center_camera_height if cfg.center_camera_height else cfg.height
            center_data_types = cfg.center_camera_data_types if cfg.center_camera_data_types else ["rgb"]

            # Center camera is at the midpoint between left and right
            center_offset_pos = list(cfg.offset.pos)
            center_offset_pos[1] -= cfg.baseline / 2  # Midpoint

            center_cfg = CameraCfg(
                prim_path=f"{base_path}/{cam_prefix}_center",
                update_period=cfg.update_period,
                offset=CameraCfg.OffsetCfg(
                    pos=tuple(center_offset_pos),
                    rot=cfg.offset.rot,
                    convention=cfg.offset.convention,
                ),
                spawn=cfg.center_camera_spawn,
                depth_clipping_behavior=cfg.depth_clipping_behavior,
                data_types=center_data_types,
                width=center_width,
                height=center_height,
                update_latest_camera_pose=cfg.update_latest_camera_pose,
                semantic_filter=cfg.semantic_filter,
                colorize_semantic_segmentation=cfg.colorize_semantic_segmentation,
                colorize_instance_id_segmentation=cfg.colorize_instance_id_segmentation,
                colorize_instance_segmentation=cfg.colorize_instance_segmentation,
            )
            self._center_camera = Camera(center_cfg)

    def __str__(self) -> str:
        """Returns: A string containing information about the instance."""
        center_str = f"\n\tcenter camera : enabled ({self._center_camera.image_shape})" if self._center_camera else ""
        return (
            f"StereoCamera @ '{self.cfg.prim_path}': \n"
            f"\tbaseline      : {self.cfg.baseline} m\n"
            f"\tdata types    : {self.cfg.data_types}\n"
            f"\tupdate period : {self.cfg.update_period} s\n"
            f"\timage shape   : {self.image_shape}\n"
            f"\tnum instances : {self.num_instances}"
            f"{center_str}"
        )

    """
    Properties
    """

    @property
    def data(self) -> StereoCameraData:
        """Returns the data from the stereo camera."""
        self._update_outdated_buffers()
        return self._data

    @property
    def num_instances(self) -> int:
        """Number of stereo camera instances."""
        return self._left_camera.num_instances if self._left_camera else 0

    @property
    def image_shape(self) -> tuple[int, int]:
        """A tuple containing (height, width) of the stereo camera images."""
        return (self.cfg.height, self.cfg.width)

    """
    Operations
    """

    def reset(self, env_ids: Sequence[int] | None = None):
        """Reset the stereo camera sensor."""
        super().reset(env_ids)
        self._left_camera.reset(env_ids)
        self._right_camera.reset(env_ids)
        if self._center_camera is not None:
            self._center_camera.reset(env_ids)

    """
    Implementation
    """

    def _initialize_impl(self):
        """Initialize the stereo camera sensor."""
        super()._initialize_impl()

        # Initialize individual cameras
        self._left_camera._initialize_impl()
        self._right_camera._initialize_impl()
        if self._center_camera is not None:
            self._center_camera._initialize_impl()

        # Initialize data buffers
        self._initialize_buffers()

    def _initialize_buffers(self):
        """Initialize data buffers."""
        num_instances = self._left_camera.num_instances

        self._data.pos_w = torch.zeros((num_instances, 3), device=self._device)
        self._data.quat_w = torch.zeros((num_instances, 4), device=self._device)
        self._data.quat_w[:, 0] = 1.0
        self._data.baseline = self.cfg.baseline
        self._data.image_shape = self.image_shape
        self._data.intrinsic_matrices = torch.zeros((num_instances, 3, 3), device=self._device)

        # Output dictionaries will be populated during update
        self._data.left_output = {}
        self._data.left_info = [{} for _ in range(num_instances)]
        self._data.right_output = {}
        self._data.right_info = [{} for _ in range(num_instances)]

        if self._center_camera is not None:
            self._data.center_output = {}
            self._data.center_info = [{} for _ in range(num_instances)]

    def _update_buffers_impl(self, env_ids: Sequence[int]):
        """Update the stereo camera data buffers."""
        # Update individual cameras
        self._left_camera._update_buffers_impl(env_ids)
        self._right_camera._update_buffers_impl(env_ids)
        if self._center_camera is not None:
            self._center_camera._update_buffers_impl(env_ids)

        # Copy data from left camera as reference pose
        left_data = self._left_camera.data
        self._data.pos_w[env_ids] = left_data.pos_w[env_ids]
        self._data.quat_w[env_ids] = left_data.quat_w_world[env_ids]
        self._data.intrinsic_matrices[env_ids] = left_data.intrinsic_matrices[env_ids]

        # Copy outputs
        self._data.left_output = left_data.output
        self._data.left_info = left_data.info

        right_data = self._right_camera.data
        self._data.right_output = right_data.output
        self._data.right_info = right_data.info

        if self._center_camera is not None:
            center_data = self._center_camera.data
            self._data.center_output = center_data.output
            self._data.center_info = center_data.info

    def _set_debug_vis_impl(self, debug_vis: bool):
        """Set debug visualization for the stereo camera."""
        # No custom debug visualization for stereo camera
        pass

    def _debug_vis_callback(self, event):
        """Debug visualization callback."""
        pass
