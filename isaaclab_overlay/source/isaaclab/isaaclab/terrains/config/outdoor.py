# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for outdoor/natural terrain types."""

import isaaclab.terrains as terrain_gen

from ..terrain_generator_cfg import TerrainGeneratorCfg

OUTDOOR_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    sub_terrains={
        "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.08, noise_range=(0.02, 0.10), noise_step=0.02, border_width=0.25
        ),
        "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.10, slope_range=(0.0, 0.4), platform_width=2.0, border_width=0.25
        ),
        "stepping_stones": terrain_gen.HfSteppingStonesTerrainCfg(
            proportion=0.10,
            stone_height_max=0.05,
            stone_width_range=(0.25, 0.5),
            stone_distance_range=(0.1, 0.3),
            platform_width=2.0,
        ),
        "forest_floor": terrain_gen.HfForestFloorTerrainCfg(
            proportion=0.15,
            base_noise_range=(0.01, 0.05),
            root_height_range=(0.02, 0.12),
            num_roots_range=(5, 25),
            num_mounds_range=(3, 15),
        ),
        "loose_rocks": terrain_gen.HfLooseRocksTerrainCfg(
            proportion=0.15,
            num_rocks_range=(10, 50),
            rock_height_range=(0.03, 0.15),
            rock_radius_range=(0.05, 0.25),
        ),
        # Directional trenches replace old circular hidden-holes terrain.
        # Depth 0.3-0.6 m, run across the terrain in a randomized direction.
        "directional_trenches": terrain_gen.HfDirectionalTrenchTerrainCfg(
            proportion=0.15,
            num_trenches_range=(2, 6),
            trench_depth_range=(0.3, 0.6),
            trench_width_range=(0.3, 0.8),
            random_trench_direction=True,
            wall_softness=0.35,
        ),
        # Slope range capped at ~30 degrees (0.524 rad).
        "sloped_rough": terrain_gen.HfSlopedRoughTerrainCfg(
            proportion=0.15,
            slope_range=(0.05, 0.524),
            roughness_range=(0.02, 0.1),
            random_slope_direction=True,
        ),
        # Steep slope (25-30 deg) combined with cross-slope trenches and variable friction.
        "steep_trench_combined": terrain_gen.HfSteepTrenchCombinedTerrainCfg(
            proportion=0.10,
            slope_range=(0.436, 0.524),
            num_trenches_range=(2, 5),
            trench_depth_range=(0.3, 0.6),
            trench_width_range=(0.3, 0.8),
            wall_softness=0.35,
            friction_range=(0.2, 0.9),
        ),
        # Eroded steep slopes with erosion channels, loose substrate, and low friction.
        "steep_washout": terrain_gen.HfSteepWashoutTerrainCfg(
            proportion=0.15,
            slope_range=(0.436, 0.524),
            num_channels_range=(2, 6),
            channel_depth_range=(0.1, 0.4),
            channel_width_range=(0.2, 0.6),
            substrate_roughness_range=(0.05, 0.2),
            friction_range=(0.2, 0.5),
        ),
        # Dense bush terrain: 3-6 vegetation obstacles per sq meter, hidden roots,
        # 0.3-0.5 m floor height variance.
        "bush": terrain_gen.HfBushTerrainCfg(
            proportion=0.15,
            vegetation_density_range=(3.0, 6.0),
            obstacle_height_range=(0.3, 0.5),
            root_height_range=(0.03, 0.15),
            floor_roughness_range=(0.15, 0.25),
        ),
    },
)
"""Outdoor/natural terrains configuration for quadruped training.

Includes:
- Forest floor: Uneven ground with roots and debris mounds
- Loose rocks: Scattered rocks of varying sizes
- Directional trenches: Elongated cross-terrain trenches, depth 0.3-0.6 m
- Sloped rough terrain: Hillsides up to ~35 degrees with surface roughness
- Steep trench combined: 25-30 deg slope with cross-slope trenches, friction 0.2-0.9
- Steep washout: 25-30 deg eroded slopes with erosion channels, friction 0.2-0.5
- Bush: Dense vegetation (3-6/m²), hidden roots, 0.3-0.5 m floor variance
"""


MIXED_OUTDOOR_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    sub_terrains={
        # ── Standard rough terrains (28%) ────────────────────────────────────
        "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.08, noise_range=(0.02, 0.10), noise_step=0.02, border_width=0.25
        ),
        "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.10, slope_range=(0.0, 0.4), platform_width=2.0, border_width=0.25
        ),
        "stepping_stones": terrain_gen.HfSteppingStonesTerrainCfg(
            proportion=0.10,
            stone_height_max=0.05,
            stone_width_range=(0.25, 0.5),
            stone_distance_range=(0.1, 0.3),
            platform_width=2.0,
        ),
        # ── Custom outdoor terrains (72%) ─────────────────────────────────────
        "forest_floor": terrain_gen.HfForestFloorTerrainCfg(
            proportion=0.10,
            base_noise_range=(0.01, 0.05),
            root_height_range=(0.02, 0.12),
            num_roots_range=(5, 25),
            num_mounds_range=(3, 15),
        ),
        "loose_rocks": terrain_gen.HfLooseRocksTerrainCfg(
            proportion=0.10,
            num_rocks_range=(10, 50),
            rock_height_range=(0.03, 0.15),
            rock_radius_range=(0.05, 0.25),
        ),
        "directional_trenches": terrain_gen.HfDirectionalTrenchTerrainCfg(
            proportion=0.10,
            num_trenches_range=(2, 6),
            trench_depth_range=(0.05, 0.6),
            trench_width_range=(0.3, 0.8),
            random_trench_direction=True,
            wall_softness=0.35,
        ),
        "sloped_rough": terrain_gen.HfSlopedRoughTerrainCfg(
            proportion=0.10,
            slope_range=(0.05, 0.611),
            roughness_range=(0.02, 0.1),
            random_slope_direction=True,
        ),
        "steep_trench_combined": terrain_gen.HfSteepTrenchCombinedTerrainCfg(
            proportion=0.12,
            slope_range=(0.05, 0.524),
            num_trenches_range=(2, 5),
            trench_depth_range=(0.3, 0.6),
            trench_width_range=(0.3, 0.8),
            wall_softness=0.35,
            friction_range=(0.2, 0.9),
        ),
        "steep_washout": terrain_gen.HfSteepWashoutTerrainCfg(
            proportion=0.12,
            slope_range=(0.05, 0.524),
            num_channels_range=(2, 6),
            channel_depth_range=(0.1, 0.4),
            channel_width_range=(0.2, 0.6),
            substrate_roughness_range=(0.05, 0.2),
            friction_range=(0.2, 0.5),
        ),
        "bush": terrain_gen.HfBushTerrainCfg(
            proportion=0.08,
            vegetation_density_range=(3.0, 6.0),
            obstacle_height_range=(0.05, 0.5),
            root_height_range=(0.03, 0.15),
            floor_roughness_range=(0.15, 0.25),
        ),
    },
)
"""Mixed terrains configuration combining standard and outdoor terrains.

A balanced mix of:
- Standard rough terrains (28%): random rough, pyramid slopes, stepping stones
- Custom outdoor terrains (72%): forest floor, loose rocks, directional trenches,
  sloped rough (up to ~35 deg), steep trench combined, steep washout, bush
"""
