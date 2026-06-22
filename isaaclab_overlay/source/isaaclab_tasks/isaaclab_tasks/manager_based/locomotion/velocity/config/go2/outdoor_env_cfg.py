# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Unitree Go2 outdoor terrain environment configuration."""

import math

from isaaclab.envs import mdp
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg import LocomotionVelocityRoughEnvCfg
import isaaclab_tasks.manager_based.locomotion.velocity.mdp as vel_mdp

##
# Pre-defined configs
##
from isaaclab_assets.robots.unitree import UNITREE_GO2_CFG  # isort: skip
from isaaclab.terrains.config.outdoor import OUTDOOR_TERRAINS_CFG, MIXED_OUTDOOR_TERRAINS_CFG  # isort: skip


@configclass
class UnitreeGo2OutdoorEnvCfg(LocomotionVelocityRoughEnvCfg):
    """Unitree Go2 environment with outdoor/natural terrain types.

    Go2-specific tuning vs ANYmal-C:
    - Smaller action scale (0.25) — Go2 has lower torque limits
    - Higher alive reward weight (2.0) — Go2 is lighter and tips over more easily
    - Reduced velocity range — Go2 is more agile but less stable at high speeds
    - Feet sensor uses '.*_foot' body names
    """

    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # Switch robot to Go2
        self.scene.robot = UNITREE_GO2_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.height_scanner.prim_path = "{ENV_REGEX_NS}/Robot/base"

        # Switch to outdoor terrains
        self.scene.terrain.terrain_generator = OUTDOOR_TERRAINS_CFG

        # Disable cameras for faster training
        self.scene.camera_left = None
        self.scene.camera_right = None

        # Override lidar to 72-beam single channel (309 obs dims)
        # This is pinned here so changes to the base config don't break checkpoints
        self.scene.lidar = RayCasterCfg(
            prim_path="{ENV_REGEX_NS}/Robot/base",
            offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.0)),
            ray_alignment="yaw",
            pattern_cfg=patterns.LidarPatternCfg(
                channels=1,
                vertical_fov_range=(-2.0, 2.0),
                horizontal_fov_range=(-180.0, 180.0),
                horizontal_res=5.0,
            ),
            max_distance=10.0,
            debug_vis=False,
            mesh_prim_paths=["/World/ground"],
        )

        # Increase PhysX contact patch buffer for complex outdoor terrain geometry
        self.sim.physx.gpu_max_rigid_patch_count = 20 * 2**15

        self.scene.num_envs = 2048

        # Go2 action scale — smaller than ANYmal-C due to lower torque limits
        self.actions.joint_pos.scale = 0.25

        # 1. Velocity command range — slightly reduced for stability
        self.commands.base_velocity.ranges.lin_vel_x = (-1.0, 1.5)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.5, 0.5)
        self.commands.base_velocity.ranges.ang_vel_z = (-1.0, 1.0)

        # 2. Reduce observation noise for better velocity sensing
        self.observations.policy.base_lin_vel = ObsTerm(
            func=mdp.base_lin_vel, noise=Unoise(n_min=-0.02, n_max=0.02)
        )
        self.observations.policy.base_ang_vel = ObsTerm(
            func=mdp.base_ang_vel, noise=Unoise(n_min=-0.02, n_max=0.02)
        )

        # 3. Velocity tracking rewards
        # NOTE: tracking std widened from sqrt(0.05) to sqrt(0.25) (5x wider).
        # The old tight std punished any deviation from commanded velocity;
        # on rough terrain the policy must slow down to negotiate features,
        # which the tight reward turned into a near-zero signal. Wider std
        # gives the policy permission to slow down for obstacles without
        # losing all reward.
        self.rewards.track_lin_vel_xy_exp = RewTerm(
            func=mdp.track_lin_vel_xy_exp,
            weight=3.0,
            params={"command_name": "base_velocity", "std": math.sqrt(0.25)},
        )
        self.rewards.track_ang_vel_z_exp = RewTerm(
            func=mdp.track_ang_vel_z_exp,
            weight=2.0,
            params={"command_name": "base_velocity", "std": math.sqrt(0.05)},
        )

        # 4. Movement penalties
        self.rewards.lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-2.0)
        self.rewards.ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
        self.rewards.action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.01)
        self.rewards.dof_torques_l2.weight = -1.0e-5
        self.rewards.dof_acc_l2.weight = -2.5e-7

        # 5. Survival bonus — minimal
        self.rewards.is_alive = RewTerm(func=mdp.is_alive, weight=0.2)

        # 6. Feet air time — threshold=0.15 so normal trot steps (~0.2s) get POSITIVE reward
        #    Old threshold of 0.5 was punishing every step (swing phase < 0.5s)
        self.rewards.feet_air_time = RewTerm(
            func=vel_mdp.feet_air_time,
            weight=0.5,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
                "command_name": "base_velocity",
                "threshold": 0.2,
            },
        )

        # 6b. Foot clearance — reward feet for reaching target height during swing
        # NOTE: target_height raised 0.06 -> 0.10 and std tightened 0.25 -> 0.05.
        # Old config tolerated foot-drag (any lift 0-10cm was ~equivalent reward)
        # and rewarded only 6cm peak. On MixedOutdoor terrain features are 10-17cm
        # at level 2; the policy that drags feet trips on them. New config sharply
        # rewards 10cm peak with narrow tolerance, discriminating drag from lift.
        self.rewards.foot_clearance = RewTerm(
            func=vel_mdp.foot_clearance_reward,
            weight=1.0,
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
                "target_height": 0.10,
                "std": 0.05,
                "tanh_mult": 2.0,
            },
        )

        # 6c. Feet slide — penalize feet moving while in contact with ground
        self.rewards.feet_slide = RewTerm(
            func=vel_mdp.feet_slide,
            weight=-0.25,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
                "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
            },
        )

        # 6d. Flat orientation — penalize roll/pitch (prevents crouching/leaning)
        # NOTE: weight halved -5.0 -> -2.5. A Go2 negotiating a 17cm trench MUST tilt
        # its base; the old -5.0 weight made the per-step tilt cost exceed the is_alive
        # bonus, so the reward function effectively told the policy "fall in the
        # trench rather than tilt out of it". Halving lets the policy choose to tilt.
        self.rewards.flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-2.5)

        # 6e. Body height — penalize deviation from nominal standing height
        # NOTE: weight halved -5.0 -> -2.5. Same logic: traversing rough terrain
        # requires the base to dip below the 0.34m nominal; old weight made that
        # net-negative against is_alive. Halving permits crouching to clear obstacles.
        self.rewards.base_height_l2 = RewTerm(
            func=mdp.base_height_l2,
            weight=-2.5,
            params={"target_height": 0.34, "asset_cfg": SceneEntityCfg("robot")},
        )

        # 7. Go2-specific event settings
        self.events.push_robot = None
        self.events.add_base_mass.params["mass_distribution_params"] = (-1.0, 3.0)
        self.events.add_base_mass.params["asset_cfg"].body_names = "base"
        self.events.base_external_force_torque.params["asset_cfg"].body_names = "base"
        self.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
        self.events.base_com = None

        # 8. Termination — use Go2 base body name
        self.terminations.base_contact.params["sensor_cfg"].body_names = "base"

        # 9. Undesired contacts — disable (not configured for Go2)
        self.rewards.undesired_contacts = None

        # Cap terrain to level 3 for initial curriculum
        self.scene.terrain.max_init_terrain_level = 3


@configclass
class UnitreeGo2OutdoorFlatEnvCfg(UnitreeGo2OutdoorEnvCfg):
    """Outdoor obs space (height_scan + lidar) but flat terrain.

    Use this to pre-train basic locomotion before fine-tuning on outdoor terrain.
    """

    def __post_init__(self):
        super().__post_init__()

        import isaaclab.terrains as terrain_gen
        from isaaclab.terrains import TerrainGeneratorCfg

        self.scene.terrain.terrain_type = "generator"
        self.scene.terrain.terrain_generator = TerrainGeneratorCfg(
            size=(8.0, 8.0),
            border_width=20.0,
            num_rows=1,
            num_cols=1,
            horizontal_scale=0.1,
            vertical_scale=0.005,
            slope_threshold=0.75,
            use_cache=False,
            sub_terrains={"flat": terrain_gen.MeshPlaneTerrainCfg(proportion=1.0)},
        )


@configclass
class UnitreeGo2OutdoorFlatEnvCfg_PLAY(UnitreeGo2OutdoorFlatEnvCfg):
    """Play configuration for outdoor-flat environment."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False
        self.events.base_external_force_torque = None
        self.events.push_robot = None


@configclass
class UnitreeGo2OutdoorGentleEnvCfg(UnitreeGo2OutdoorEnvCfg):
    """Gentle outdoor terrain — barely rougher than flat.

    Very small bumps, tiny rocks, mild slopes. Designed as the first
    step off flat terrain so a flat-trained policy can adapt without
    falling immediately.
    """

    def __post_init__(self):
        super().__post_init__()

        import isaaclab.terrains as terrain_gen
        from isaaclab.terrains import TerrainGeneratorCfg

        self.scene.terrain.terrain_generator = TerrainGeneratorCfg(
            size=(8.0, 8.0),
            border_width=20.0,
            num_rows=10,
            num_cols=20,
            horizontal_scale=0.1,
            vertical_scale=0.005,
            slope_threshold=0.75,
            use_cache=False,
            curriculum=True,
            sub_terrains={
                "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
                    proportion=0.40,
                    noise_range=(0.01, 0.03),
                    noise_step=0.01,
                    border_width=0.25,
                ),
                "loose_rocks": terrain_gen.HfLooseRocksTerrainCfg(
                    proportion=0.30,
                    num_rocks_range=(2, 10),
                    rock_height_range=(0.01, 0.04),
                    rock_radius_range=(0.03, 0.10),
                ),
                "sloped_rough": terrain_gen.HfSlopedRoughTerrainCfg(
                    proportion=0.30,
                    slope_range=(0.02, 0.15),
                    roughness_range=(0.01, 0.03),
                    random_slope_direction=True,
                ),
            },
        )

        # Start curriculum at easiest level
        self.scene.terrain.max_init_terrain_level = 0

        # Keep full velocity range — terrain is mild enough
        self.commands.base_velocity.ranges.lin_vel_x = (-0.8, 1.2)

        # Slightly relax flat orientation penalty (robot needs to tilt on slopes)
        self.rewards.flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-3.0)


@configclass
class UnitreeGo2OutdoorGentleEnvCfg_PLAY(UnitreeGo2OutdoorGentleEnvCfg):
    """Play configuration for gentle outdoor environment."""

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
class UnitreeGo2MixedOutdoorEnvCfg(UnitreeGo2OutdoorEnvCfg):
    """Unitree Go2 environment with mixed standard and outdoor terrains."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = MIXED_OUTDOOR_TERRAINS_CFG


@configclass
class UnitreeGo2OutdoorEnvCfg_PLAY(UnitreeGo2OutdoorEnvCfg):
    """Play configuration for Go2 outdoor terrain environment."""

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
class UnitreeGo2MixedOutdoorEnvCfg_PLAY(UnitreeGo2MixedOutdoorEnvCfg):
    """Play configuration for Go2 mixed outdoor terrain environment."""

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
