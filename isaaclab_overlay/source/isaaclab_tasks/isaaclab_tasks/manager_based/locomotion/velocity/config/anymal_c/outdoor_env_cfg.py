# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""ANYmal C outdoor terrain environment configuration.

Uses custom outdoor terrain types for quadruped training:
- Forest floor (roots, debris mounds)
- Loose rocks (scattered obstacles)
- Hidden holes (concealed pits)
- Sloped rough terrain (hillsides)
"""

import math

from isaaclab.envs import mdp
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg import LocomotionVelocityRoughEnvCfg

##
# Pre-defined configs
##
from isaaclab_assets.robots.anymal import ANYMAL_C_CFG  # isort: skip
from isaaclab.terrains.config.outdoor import OUTDOOR_TERRAINS_CFG, MIXED_OUTDOOR_TERRAINS_CFG  # isort: skip


@configclass
class AnymalCOutdoorEnvCfg(LocomotionVelocityRoughEnvCfg):
    """ANYmal C environment with outdoor/natural terrain types."""

    def __post_init__(self):
        # post init of parent
        super().__post_init__()
        # switch robot to anymal-c
        self.scene.robot = ANYMAL_C_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        # switch to outdoor terrains
        self.scene.terrain.terrain_generator = OUTDOOR_TERRAINS_CFG
        # disable cameras for faster training (no --enable_cameras flag needed)
        self.scene.camera_left = None
        self.scene.camera_right = None
        # increase PhysX contact patch buffer for complex outdoor terrain geometry
        self.sim.physx.gpu_max_rigid_patch_count = 20 * 2**15  # 655,360 (default 327,680)
        # reduced environment count for faster iteration
        self.scene.num_envs = 2048

        # 1. Reduce command velocity range for easier-to-track commands
        self.commands.base_velocity.ranges.lin_vel_x = (-0.8, 0.8)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.8, 0.8)
        self.commands.base_velocity.ranges.ang_vel_z = (-0.8, 0.8)

        # 2. Reduce observation noise for better velocity sensing
        self.observations.policy.base_lin_vel = ObsTerm(
            func=mdp.base_lin_vel, noise=Unoise(n_min=-0.02, n_max=0.02)
        )
        self.observations.policy.base_ang_vel = ObsTerm(
            func=mdp.base_ang_vel, noise=Unoise(n_min=-0.02, n_max=0.02)
        )
        # 2b. Reduce height scan noise — clearer terrain perception ahead (default is 0.1)
        self.observations.policy.height_scan = ObsTerm(
            func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            noise=Unoise(n_min=-0.02, n_max=0.02),
            clip=(-1.0, 1.0),
        )

        # 3. High-weight tracking rewards with tight std
        self.rewards.track_lin_vel_xy_exp = RewTerm(
            func=mdp.track_lin_vel_xy_exp,
            weight=5.0,
            params={"command_name": "base_velocity", "std": math.sqrt(0.05)},
        )
        self.rewards.track_ang_vel_z_exp = RewTerm(
            func=mdp.track_ang_vel_z_exp,
            weight=2.5,
            params={"command_name": "base_velocity", "std": math.sqrt(0.05)},
        )
        # 4. Reduce movement penalties to allow aggressive tracking
        self.rewards.lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-0.5)
        self.rewards.ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.01)
        self.rewards.action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.002)
        # 5. Survival bonus — increased weight to prioritise staying alive
        self.rewards.is_alive = RewTerm(func=mdp.is_alive, weight=3.5)
        # 6. Stronger base tilt penalty — punish tilting on steep terrain
        self.rewards.flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-0.5)
        # 7. Feet air time — encourage stable trot gait over scrambling
        self.rewards.feet_air_time.weight = 0.5
        # Cap initial terrain difficulty so agents learn basics before hard terrain
        self.scene.terrain.max_init_terrain_level = 3


@configclass
class AnymalCMixedOutdoorEnvCfg(LocomotionVelocityRoughEnvCfg):
    """ANYmal C environment with mixed standard and outdoor terrains."""

    def __post_init__(self):
        # post init of parent
        super().__post_init__()
        # switch robot to anymal-c
        self.scene.robot = ANYMAL_C_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        # switch to mixed outdoor terrains
        self.scene.terrain.terrain_generator = MIXED_OUTDOOR_TERRAINS_CFG
        # disable cameras for faster training
        self.scene.camera_left = None
        self.scene.camera_right = None


@configclass
class _LidarPointCloudCfg(ObsGroup):
    """Observation group for 3D lidar point cloud (separate from proprioception)."""

    lidar_pointcloud = ObsTerm(
        func=mdp.lidar_pointcloud,
        params={"sensor_cfg": SceneEntityCfg("lidar"), "max_range": 10.0},
        clip=(-1.0, 1.0),
    )

    def __post_init__(self):
        self.enable_corruption = True
        self.concatenate_terms = True


@configclass
class AnymalCOutdoorLidarEnvCfg(AnymalCOutdoorEnvCfg):
    """ANYmal C outdoor environment with 3D lidar + PointNet encoder.

    Upgrades lidar from 2D (72 beams) to 16-channel 3D (2,880 rays).
    Point cloud is in a separate observation group so it can be encoded
    by the PointNetActorCritic before reaching the policy MLP.
    """

    def __post_init__(self):
        super().__post_init__()

        # --- 4-channel 3D lidar: 716 rays ---
        self.scene.lidar = RayCasterCfg(
            prim_path="{ENV_REGEX_NS}/Robot/base",
            offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.1)),
            ray_alignment="yaw",
            pattern_cfg=patterns.LidarPatternCfg(
                channels=4,
                vertical_fov_range=(-15.0, 15.0),
                horizontal_fov_range=(-180.0, 180.0),
                horizontal_res=2.0,
            ),
            max_distance=10.0,
            debug_vis=False,
            mesh_prim_paths=["/World/ground"],
        )

        # Remove 2D lidar distance obs from the policy group
        self.observations.policy.lidar_scan = None

        # Add 3D point cloud as a separate observation group
        self.observations.lidar = _LidarPointCloudCfg()

        # Increase PhysX patch count further for 3D lidar ray queries
        self.sim.physx.gpu_max_rigid_patch_count = 30 * 2**15  # 983,040

        # Reduce envs — 3D point cloud uses more VRAM
        self.scene.num_envs = 1024


@configclass
class AnymalCOutdoorLidarEnvCfg_PLAY(AnymalCOutdoorLidarEnvCfg):
    """Play configuration for 3D lidar outdoor environment."""

    def __post_init__(self):
        super().__post_init__()

        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.scene.terrain.max_init_terrain_level = None
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 5
            self.scene.terrain.terrain_generator.num_cols = 5
            self.scene.terrain.terrain_generator.curriculum = False

        self.observations.policy.enable_corruption = False
        self.events.base_external_force_torque = None
        self.events.push_robot = None


@configclass
class AnymalCOutdoorEnvCfg_PLAY(AnymalCOutdoorEnvCfg):
    """Play configuration for outdoor terrain environment."""

    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # make a smaller scene for play
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        # spawn the robot randomly in the grid (instead of their terrain levels)
        self.scene.terrain.max_init_terrain_level = None
        # reduce the number of terrains to save memory
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 5
            self.scene.terrain.terrain_generator.num_cols = 5
            self.scene.terrain.terrain_generator.curriculum = False

        # disable randomization for play
        self.observations.policy.enable_corruption = False
        # remove random pushing event
        self.events.base_external_force_torque = None
        self.events.push_robot = None


@configclass
class AnymalCMixedOutdoorEnvCfg_PLAY(AnymalCMixedOutdoorEnvCfg):
    """Play configuration for mixed outdoor terrain environment."""

    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # make a smaller scene for play
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        # spawn the robot randomly in the grid (instead of their terrain levels)
        self.scene.terrain.max_init_terrain_level = None
        # reduce the number of terrains to save memory
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 5
            self.scene.terrain.terrain_generator.num_cols = 5
            self.scene.terrain.terrain_generator.curriculum = False

        # disable randomization for play
        self.observations.policy.enable_corruption = False
        # remove random pushing event
        self.events.base_external_force_torque = None
        self.events.push_robot = None
