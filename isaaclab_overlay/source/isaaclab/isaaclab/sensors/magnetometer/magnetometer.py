# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

from isaacsim.core.simulation_manager import SimulationManager

import isaaclab.sim as sim_utils
import isaaclab.sim.utils.stage as stage_utils
import isaaclab.utils.math as math_utils
from isaaclab.markers import VisualizationMarkers
from isaaclab.sim.utils import resolve_pose_relative_to_physx_parent

from ..sensor_base import SensorBase
from .magnetometer_data import MagnetometerData

if TYPE_CHECKING:
    from .magnetometer_cfg import MagnetometerCfg


class Magnetometer(SensorBase):
    """The Magnetometer sensor.

    The magnetometer sensor measures the direction of Earth's magnetic field in the sensor's body frame.
    This is useful for heading estimation and compass-like functionality in robotics applications.

    The sensor can be attached to any prim path with a rigid ancestor in its tree. If the provided path
    is not a rigid body, the closest rigid-body ancestor is used for simulation queries. The fixed transform
    from that ancestor to the target prim is computed once during initialization and composed with the
    configured sensor offset.

    The primary output is ``mag_field_b``, which is the world-frame magnetic field vector transformed
    into the sensor's local coordinate frame. As the robot rotates, this vector rotates accordingly,
    allowing the robot to determine its heading relative to magnetic north.

    .. note::

        The user can configure the sensor offset in the configuration file. The offset is applied relative
        to the rigid source prim. If the target prim is not a rigid body, the offset is composed with the
        fixed transform from the rigid ancestor to the target prim.

    """

    cfg: MagnetometerCfg
    """The configuration parameters."""

    def __init__(self, cfg: MagnetometerCfg):
        """Initializes the Magnetometer sensor.

        Args:
            cfg: The configuration parameters.
        """
        # initialize base class
        super().__init__(cfg)
        # Create empty variables for storing output data
        self._data = MagnetometerData()

        # Internal: expression used to build the rigid body view (may be different from cfg.prim_path)
        self._rigid_parent_expr: str | None = None

    def __str__(self) -> str:
        """Returns: A string containing information about the instance."""
        return (
            f"Magnetometer sensor @ '{self.cfg.prim_path}': \n"
            f"\tview type         : {self._view.__class__}\n"
            f"\tupdate period (s) : {self.cfg.update_period}\n"
            f"\tnumber of sensors : {self._view.count}\n"
        )

    """
    Properties
    """

    @property
    def data(self) -> MagnetometerData:
        # update sensors if needed
        self._update_outdated_buffers()
        # return the data
        return self._data

    @property
    def num_instances(self) -> int:
        return self._view.count

    """
    Operations
    """

    def reset(self, env_ids: Sequence[int] | None = None):
        # reset the timestamps
        super().reset(env_ids)
        # resolve None
        if env_ids is None:
            env_ids = slice(None)
        # reset data buffers
        self._data.pos_w[env_ids] = 0.0
        self._data.quat_w[env_ids] = 0.0
        self._data.quat_w[env_ids, 0] = 1.0
        self._data.mag_field_b[env_ids] = self._mag_field_w[env_ids]

    """
    Implementation.
    """

    def _initialize_impl(self):
        """Initializes the sensor handles and internal buffers.

        - If the target prim path is a rigid body, build the view directly on it.
        - Otherwise find the closest rigid-body ancestor, cache the fixed transform from that ancestor
          to the target prim, and build the view on the ancestor expression.
        """
        # Initialize parent class
        super()._initialize_impl()
        # obtain global simulation view
        self._physics_sim_view = SimulationManager.get_physics_sim_view()
        # check if the prim at path is a rigid prim
        prim = sim_utils.find_first_matching_prim(self.cfg.prim_path)
        if prim is None:
            raise RuntimeError(f"Failed to find a prim at path expression: {self.cfg.prim_path}")

        # Determine rigid source prim and (if needed) the fixed transform from that rigid prim to target prim
        self._rigid_parent_expr, fixed_pos_b, fixed_quat_b = resolve_pose_relative_to_physx_parent(self.cfg.prim_path)

        # Create the rigid body view on the ancestor
        self._view = self._physics_sim_view.create_rigid_body_view(self._rigid_parent_expr)

        # Create internal buffers
        self._initialize_buffers_impl()

        # Compose the configured offset with the fixed ancestor->target transform (done once)
        # new_offset = fixed * cfg.offset
        # where composition is: p = p_fixed + R_fixed * p_cfg, q = q_fixed * q_cfg
        if fixed_pos_b is not None and fixed_quat_b is not None:
            # Broadcast fixed transform across instances
            fixed_p = torch.tensor(fixed_pos_b, device=self._device).repeat(self._view.count, 1)
            fixed_q = torch.tensor(fixed_quat_b, device=self._device).repeat(self._view.count, 1)

            cfg_p = self._offset_pos_b.clone()
            cfg_q = self._offset_quat_b.clone()

            composed_p = fixed_p + math_utils.quat_apply(fixed_q, cfg_p)
            composed_q = math_utils.quat_mul(fixed_q, cfg_q)

            self._offset_pos_b = composed_p
            self._offset_quat_b = composed_q

    def _update_buffers_impl(self, env_ids: Sequence[int]):
        """Fills the buffers of the sensor data."""

        # default to all sensors
        if len(env_ids) == self._num_envs:
            env_ids = slice(None)
        # world pose of the rigid source (ancestor) from the PhysX view
        pos_w, quat_w = self._view.get_transforms()[env_ids].split([3, 4], dim=-1)
        quat_w = quat_w.roll(1, dims=-1)

        # sensor pose in world: apply composed offset
        self._data.pos_w[env_ids] = pos_w + math_utils.quat_apply(quat_w, self._offset_pos_b[env_ids])
        self._data.quat_w[env_ids] = math_utils.quat_mul(quat_w, self._offset_quat_b[env_ids])

        # Transform world-frame magnetic field to body frame
        # mag_field_b = R_wb^T * mag_field_w = quat_apply_inverse(quat_w, mag_field_w)
        self._data.mag_field_b[env_ids] = math_utils.quat_apply_inverse(
            self._data.quat_w[env_ids], self._mag_field_w[env_ids]
        )

    def _initialize_buffers_impl(self):
        """Create buffers for storing data."""
        # data buffers
        self._data.pos_w = torch.zeros(self._view.count, 3, device=self._device)
        self._data.quat_w = torch.zeros(self._view.count, 4, device=self._device)
        self._data.quat_w[:, 0] = 1.0
        self._data.mag_field_b = torch.zeros(self._view.count, 3, device=self._device)

        # store sensor offset (applied relative to rigid source)
        self._offset_pos_b = torch.tensor(list(self.cfg.offset.pos), device=self._device).repeat(self._view.count, 1)
        self._offset_quat_b = torch.tensor(list(self.cfg.offset.rot), device=self._device).repeat(self._view.count, 1)

        # Create and normalize the world-frame magnetic field vector
        mag_field = torch.tensor(list(self.cfg.magnetic_field), device=self._device)
        mag_field = math_utils.normalize(mag_field.unsqueeze(0)).squeeze(0)
        mag_field = mag_field * self.cfg.magnetic_field_magnitude
        self._mag_field_w = mag_field.repeat(self._view.count, 1)

        # Store world magnetic field in data for reference
        self._data.mag_field_w = self._mag_field_w.clone()

    def _set_debug_vis_impl(self, debug_vis: bool):
        # set visibility of markers
        # note: parent only deals with callbacks. not their visibility
        if debug_vis:
            # create markers if necessary for the first time
            if not hasattr(self, "mag_field_visualizer"):
                self.mag_field_visualizer = VisualizationMarkers(self.cfg.visualizer_cfg)
            # set their visibility to true
            self.mag_field_visualizer.set_visibility(True)
        else:
            if hasattr(self, "mag_field_visualizer"):
                self.mag_field_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        # safely return if view becomes invalid
        # note: this invalidity happens because of isaac sim view callbacks
        if self._view is None:
            return
        # get marker location
        # -- base state
        base_pos_w = self._data.pos_w.clone()
        base_pos_w[:, 2] += 0.5
        # -- resolve the scales
        default_scale = self.mag_field_visualizer.cfg.markers["arrow"].scale
        arrow_scale = torch.tensor(default_scale, device=self.device).repeat(self._data.mag_field_b.shape[0], 1)
        # get up axis of current stage
        up_axis = stage_utils.get_stage_up_axis()
        # arrow-direction: point in the direction of magnetic field in world frame
        quat_opengl = math_utils.quat_from_matrix(
            math_utils.create_rotation_matrix_from_view(
                self._data.pos_w,
                self._data.pos_w + math_utils.quat_apply(self._data.quat_w, self._data.mag_field_b),
                up_axis=up_axis,
                device=self._device,
            )
        )
        quat_w = math_utils.convert_camera_frame_orientation_convention(quat_opengl, "opengl", "world")
        # display markers
        self.mag_field_visualizer.visualize(base_pos_w, quat_w, arrow_scale)
