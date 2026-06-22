# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration classes for custom height field terrains."""

from isaaclab.utils import configclass

from .hf_terrains_cfg import HfTerrainBaseCfg
from . import hf_custom_terrains


@configclass
class HfForestFloorTerrainCfg(HfTerrainBaseCfg):
    """Configuration for forest/bush floor terrain.

    Simulates natural forest ground with roots, debris mounds, and uneven leaf litter.
    """

    function = hf_custom_terrains.forest_floor_terrain

    base_noise_range: tuple[float, float] = (0.01, 0.05)
    """Range of base noise amplitude (min at difficulty 0, max at difficulty 1) in meters."""

    root_height_range: tuple[float, float] = (0.02, 0.12)
    """Range of root/bump heights in meters."""

    num_roots_range: tuple[int, int] = (5, 25)
    """Range for number of root-like bumps."""

    num_mounds_range: tuple[int, int] = (3, 15)
    """Range for number of debris mounds."""


@configclass
class HfLooseRocksTerrainCfg(HfTerrainBaseCfg):
    """Configuration for loose rocks terrain.

    Scattered rocks of varying sizes that the robot must navigate around or over.
    """

    function = hf_custom_terrains.loose_rocks_terrain

    num_rocks_range: tuple[int, int] = (10, 50)
    """Range for number of rocks."""

    rock_height_range: tuple[float, float] = (0.03, 0.15)
    """Range of rock heights in meters."""

    rock_radius_range: tuple[float, float] = (0.05, 0.25)
    """Range of rock radii in meters."""


@configclass
class HfDirectionalTrenchTerrainCfg(HfTerrainBaseCfg):
    """Configuration for directional trench terrain.

    Elongated trenches that run in a configurable direction across the terrain,
    replacing the old circular-hole approach.
    """

    function = hf_custom_terrains.directional_trench_terrain

    num_trenches_range: tuple[int, int] = (2, 6)
    """Range for number of trenches."""

    trench_depth_range: tuple[float, float] = (0.3, 0.6)
    """Range of trench depths in meters."""

    trench_width_range: tuple[float, float] = (0.3, 0.8)
    """Range of trench widths in meters."""

    trench_angle: float = 0.0
    """Angle of trench long axis in radians. 0.0 = along x-axis. Ignored if random_trench_direction=True."""

    random_trench_direction: bool = True
    """Whether to randomize trench long-axis direction per terrain instance."""

    wall_softness: float = 0.35
    """Softness of trench walls (0=sharp, 1=very gradual)."""


@configclass
class HfSlopedRoughTerrainCfg(HfTerrainBaseCfg):
    """Configuration for sloped rough terrain.

    Inclined terrain with added surface roughness, simulating hillsides.
    Max slope increased from ~20 degrees to ~35 degrees.
    """

    function = hf_custom_terrains.sloped_rough_terrain

    slope_range: tuple[float, float] = (0.05, 0.611)
    """Range of slope angles in radians (~3 to ~35 degrees)."""

    roughness_range: tuple[float, float] = (0.02, 0.1)
    """Range of surface roughness amplitude in meters."""

    random_slope_direction: bool = True
    """Whether to randomize the slope direction for each terrain instance."""


@configclass
class HfSteepTrenchCombinedTerrainCfg(HfTerrainBaseCfg):
    """Configuration for combined steep-slope and directional-trench terrain.

    Combines a steep slope (25-30 degrees) with trenches running perpendicular
    to the slope direction (across the slope).

    Note:
        ``friction_range`` is metadata for physics material configuration.
        Apply the friction via the scene's ``RigidBodyMaterialCfg`` on the terrain prim.
    """

    function = hf_custom_terrains.steep_trench_combined_terrain

    slope_range: tuple[float, float] = (0.436, 0.524)
    """Slope angle range in radians (0.436 rad = 25 deg, 0.524 rad = 30 deg)."""

    num_trenches_range: tuple[int, int] = (2, 5)
    """Range for number of trenches across the slope."""

    trench_depth_range: tuple[float, float] = (0.3, 0.6)
    """Range of trench depths in meters."""

    trench_width_range: tuple[float, float] = (0.3, 0.8)
    """Range of trench widths in meters."""

    wall_softness: float = 0.35
    """Softness of trench walls (0=sharp, 1=very gradual)."""

    friction_range: tuple[float, float] = (0.2, 0.9)
    """Friction coefficient range (metadata only — apply via physics material)."""


@configclass
class HfSteepWashoutTerrainCfg(HfTerrainBaseCfg):
    """Configuration for steep washout terrain.

    Eroded steep slopes (25-30 degrees) with loose substrate, exposed erosion
    channels running down the slope, and unstable ground.

    Note:
        ``friction_range`` is metadata for physics material configuration.
        Apply the friction via the scene's ``RigidBodyMaterialCfg`` on the terrain prim.
    """

    function = hf_custom_terrains.steep_washout_terrain

    slope_range: tuple[float, float] = (0.436, 0.524)
    """Slope angle range in radians (0.436 rad = 25 deg, 0.524 rad = 30 deg)."""

    num_channels_range: tuple[int, int] = (2, 6)
    """Range for number of erosion channels running down the slope."""

    channel_depth_range: tuple[float, float] = (0.1, 0.4)
    """Range of erosion channel depths in meters."""

    channel_width_range: tuple[float, float] = (0.2, 0.6)
    """Range of erosion channel widths in meters."""

    substrate_roughness_range: tuple[float, float] = (0.05, 0.2)
    """Amplitude of loose substrate roughness in meters."""

    friction_range: tuple[float, float] = (0.2, 0.5)
    """Friction coefficient range (metadata only — apply via physics material)."""


@configclass
class HfBushTerrainCfg(HfTerrainBaseCfg):
    """Configuration for dense bush/vegetation terrain.

    Simulates dense shrubland with tall vegetation obstacles, hidden roots,
    and high floor height variance.
    """

    function = hf_custom_terrains.bush_terrain

    vegetation_density_range: tuple[float, float] = (3.0, 6.0)
    """Vegetation obstacle density in obstacles per square meter."""

    obstacle_height_range: tuple[float, float] = (0.3, 0.5)
    """Range of vegetation obstacle heights in meters."""

    root_height_range: tuple[float, float] = (0.03, 0.15)
    """Range of hidden root heights in meters."""

    floor_roughness_range: tuple[float, float] = (0.15, 0.25)
    """Amplitude of floor height variation in meters (gives 0.3-0.5 m peak-to-valley)."""
