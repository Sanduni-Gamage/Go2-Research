# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Custom height field terrain generation functions for quadruped training.

Terrain types:
- Forest/bush floor: Uneven ground with random bumps simulating roots and debris
- Loose rocks: Scattered rock-like obstacles of varying sizes
- Directional trenches: Elongated trenches running across the terrain
- Sloped rough terrain: Inclined surfaces with added roughness (up to ~35 degrees)
- Steep trench combined: Steep slope (25-30 deg) with trenches across the slope
- Steep washout: Eroded steep slope with erosion channels and loose substrate
- Bush terrain: Dense vegetation obstacles with hidden roots and uneven floor
"""

from __future__ import annotations

import numpy as np
from typing import TYPE_CHECKING

from .utils import height_field_to_mesh

if TYPE_CHECKING:
    from . import hf_custom_terrains_cfg


@height_field_to_mesh
def forest_floor_terrain(difficulty: float, cfg: hf_custom_terrains_cfg.HfForestFloorTerrainCfg) -> np.ndarray:
    """Generate forest/bush floor terrain with roots, bumps, and debris.

    The terrain simulates a natural forest floor with:
    - Base layer of random noise (leaf litter)
    - Elongated bumps (roots)
    - Small mounds (debris piles)

    Args:
        difficulty: Terrain difficulty from 0 (flat) to 1 (very rough).
        cfg: Configuration for the terrain.

    Returns:
        Height field array with terrain heights.
    """
    width_pixels = int(cfg.size[0] / cfg.horizontal_scale)
    length_pixels = int(cfg.size[1] / cfg.horizontal_scale)

    base_noise = cfg.base_noise_range[0] + difficulty * (cfg.base_noise_range[1] - cfg.base_noise_range[0])
    root_height = cfg.root_height_range[0] + difficulty * (cfg.root_height_range[1] - cfg.root_height_range[0])
    num_roots = int(cfg.num_roots_range[0] + difficulty * (cfg.num_roots_range[1] - cfg.num_roots_range[0]))
    num_mounds = int(cfg.num_mounds_range[0] + difficulty * (cfg.num_mounds_range[1] - cfg.num_mounds_range[0]))

    heights = np.zeros((width_pixels, length_pixels), dtype=np.float32)

    # Layer 1: Base noise (leaf litter / uneven ground)
    heights += np.random.uniform(-base_noise, base_noise, (width_pixels, length_pixels))

    # Layer 2: Roots (elongated gaussian bumps)
    for _ in range(num_roots):
        cx = np.random.randint(0, width_pixels)
        cy = np.random.randint(0, length_pixels)
        angle = np.random.uniform(0, np.pi)
        length = np.random.uniform(0.5, 2.0) / cfg.horizontal_scale
        width = np.random.uniform(0.05, 0.15) / cfg.horizontal_scale

        x = np.arange(width_pixels) - cx
        y = np.arange(length_pixels) - cy
        xx, yy = np.meshgrid(x, y, indexing="ij")

        x_rot = xx * np.cos(angle) + yy * np.sin(angle)
        y_rot = -xx * np.sin(angle) + yy * np.cos(angle)

        root_profile = root_height * np.exp(-(x_rot**2 / (2 * length**2) + y_rot**2 / (2 * width**2)))
        heights += root_profile

    # Layer 3: Debris mounds (circular bumps)
    for _ in range(num_mounds):
        cx = np.random.randint(0, width_pixels)
        cy = np.random.randint(0, length_pixels)
        radius = np.random.uniform(0.1, 0.4) / cfg.horizontal_scale
        mound_height = np.random.uniform(0.02, root_height)

        x = np.arange(width_pixels) - cx
        y = np.arange(length_pixels) - cy
        xx, yy = np.meshgrid(x, y, indexing="ij")
        dist = np.sqrt(xx**2 + yy**2)

        mound = mound_height * np.maximum(0, 1 - (dist / radius) ** 2)
        heights += mound

    heights = (heights / cfg.vertical_scale).astype(np.int16)
    return heights


@height_field_to_mesh
def loose_rocks_terrain(difficulty: float, cfg: hf_custom_terrains_cfg.HfLooseRocksTerrainCfg) -> np.ndarray:
    """Generate terrain with scattered loose rocks of varying sizes.

    Args:
        difficulty: Terrain difficulty from 0 (few small rocks) to 1 (many large rocks).
        cfg: Configuration for the terrain.

    Returns:
        Height field array with terrain heights.
    """
    width_pixels = int(cfg.size[0] / cfg.horizontal_scale)
    length_pixels = int(cfg.size[1] / cfg.horizontal_scale)

    num_rocks = int(cfg.num_rocks_range[0] + difficulty * (cfg.num_rocks_range[1] - cfg.num_rocks_range[0]))
    rock_height = cfg.rock_height_range[0] + difficulty * (cfg.rock_height_range[1] - cfg.rock_height_range[0])
    rock_radius = cfg.rock_radius_range[0] + difficulty * (cfg.rock_radius_range[1] - cfg.rock_radius_range[0])

    heights = np.zeros((width_pixels, length_pixels), dtype=np.float32)
    heights += np.random.uniform(-0.01, 0.01, (width_pixels, length_pixels))

    for _ in range(num_rocks):
        cx = np.random.randint(0, width_pixels)
        cy = np.random.randint(0, length_pixels)

        this_radius = np.random.uniform(rock_radius * 0.5, rock_radius * 1.5) / cfg.horizontal_scale
        this_height = np.random.uniform(rock_height * 0.3, rock_height)
        irregularity = np.random.uniform(0.7, 1.0)

        x = np.arange(width_pixels) - cx
        y = np.arange(length_pixels) - cy
        xx, yy = np.meshgrid(x, y, indexing="ij")

        aspect = np.random.uniform(0.6, 1.4)
        dist = np.sqrt((xx / aspect) ** 2 + (yy * aspect) ** 2)

        rock_mask = dist < this_radius
        rock_profile = np.zeros_like(heights)
        rock_profile[rock_mask] = this_height * np.sqrt(np.maximum(0, 1 - (dist[rock_mask] / this_radius) ** 2))

        noise = np.random.uniform(0.8, 1.2, rock_profile.shape) * irregularity
        rock_profile *= noise

        heights = np.maximum(heights, rock_profile)

    heights = (heights / cfg.vertical_scale).astype(np.int16)
    return heights


@height_field_to_mesh
def directional_trench_terrain(
    difficulty: float, cfg: hf_custom_terrains_cfg.HfDirectionalTrenchTerrainCfg
) -> np.ndarray:
    """Generate terrain with elongated directional trenches.

    Trenches run along a configurable axis (default: randomized), creating
    linear depressions across the terrain. Replaces the old circular-hole terrain.

    Args:
        difficulty: Terrain difficulty from 0 (shallow, few trenches) to 1 (deep, many trenches).
        cfg: Configuration for the terrain.

    Returns:
        Height field array with terrain heights.
    """
    width_pixels = int(cfg.size[0] / cfg.horizontal_scale)
    length_pixels = int(cfg.size[1] / cfg.horizontal_scale)

    num_trenches = int(cfg.num_trenches_range[0] + difficulty * (cfg.num_trenches_range[1] - cfg.num_trenches_range[0]))
    trench_depth = cfg.trench_depth_range[0] + difficulty * (cfg.trench_depth_range[1] - cfg.trench_depth_range[0])
    trench_width = cfg.trench_width_range[0] + difficulty * (cfg.trench_width_range[1] - cfg.trench_width_range[0])

    heights = np.zeros((width_pixels, length_pixels), dtype=np.float32)
    heights += np.random.uniform(-0.01, 0.01, (width_pixels, length_pixels))

    # Meter-based centered coordinate grids
    x = (np.arange(width_pixels) - width_pixels / 2.0) * cfg.horizontal_scale
    y = (np.arange(length_pixels) - length_pixels / 2.0) * cfg.horizontal_scale
    xx, yy = np.meshgrid(x, y, indexing="ij")

    # Trench long-axis direction angle
    angle = np.random.uniform(0, np.pi) if cfg.random_trench_direction else cfg.trench_angle

    # Perpendicular-to-trench coordinate: used for placing trenches and computing depth profile
    # perp = 0 at the trench centerline
    perp = -xx * np.sin(angle) + yy * np.cos(angle)

    perp_min = np.min(perp) * 0.75
    perp_max = np.max(perp) * 0.75

    for _ in range(num_trenches):
        perp_center = np.random.uniform(perp_min, perp_max)
        this_width = np.random.uniform(trench_width * 0.7, trench_width * 1.3)
        this_depth = np.random.uniform(trench_depth * 0.6, trench_depth)

        dist = np.abs(perp - perp_center)  # meters

        edge_width = this_width * cfg.wall_softness
        inner_half = max(this_width / 2.0 - edge_width, 0.0)

        trench_profile = np.zeros_like(heights)

        # Flat bottom
        trench_profile[dist < inner_half] = -this_depth

        # Smooth wall transition
        mask_edge = (dist >= inner_half) & (dist < (inner_half + edge_width))
        if np.any(mask_edge) and edge_width > 0:
            t = (dist[mask_edge] - inner_half) / edge_width
            smooth_t = t * t * (3.0 - 2.0 * t)
            trench_profile[mask_edge] = -this_depth * (1.0 - smooth_t)

        heights += trench_profile

    heights = (heights / cfg.vertical_scale).astype(np.int16)
    return heights


@height_field_to_mesh
def sloped_rough_terrain(difficulty: float, cfg: hf_custom_terrains_cfg.HfSlopedRoughTerrainCfg) -> np.ndarray:
    """Generate sloped terrain with added surface roughness.

    Slope range extended to ~35 degrees maximum.

    Args:
        difficulty: Terrain difficulty from 0 (gentle slope, smooth) to 1 (steep ~35 deg, rough).
        cfg: Configuration for the terrain.

    Returns:
        Height field array with terrain heights.
    """
    width_pixels = int(cfg.size[0] / cfg.horizontal_scale)
    length_pixels = int(cfg.size[1] / cfg.horizontal_scale)

    slope_angle = cfg.slope_range[0] + difficulty * (cfg.slope_range[1] - cfg.slope_range[0])
    roughness = cfg.roughness_range[0] + difficulty * (cfg.roughness_range[1] - cfg.roughness_range[0])

    x = np.arange(width_pixels) * cfg.horizontal_scale
    y = np.arange(length_pixels) * cfg.horizontal_scale
    xx, yy = np.meshgrid(x, y, indexing="ij")

    slope_direction = np.random.uniform(0, 2 * np.pi) if cfg.random_slope_direction else 0.0

    slope_component = (xx * np.cos(slope_direction) + yy * np.sin(slope_direction)) * np.tan(slope_angle)
    slope_component -= np.mean(slope_component)

    heights = slope_component.astype(np.float32)

    # Large-scale undulations
    freq1 = np.random.uniform(2, 4)
    heights += roughness * 0.5 * np.sin(freq1 * np.pi * xx / cfg.size[0]) * np.sin(
        freq1 * np.pi * yy / cfg.size[1]
    )

    # Medium-scale bumps
    heights += np.random.uniform(-roughness * 0.3, roughness * 0.3, (width_pixels, length_pixels))

    # Small-scale noise (gravel/pebbles)
    heights += np.random.uniform(-roughness * 0.1, roughness * 0.1, (width_pixels, length_pixels))

    heights = (heights / cfg.vertical_scale).astype(np.int16)
    return heights


@height_field_to_mesh
def steep_trench_combined_terrain(
    difficulty: float, cfg: hf_custom_terrains_cfg.HfSteepTrenchCombinedTerrainCfg
) -> np.ndarray:
    """Generate steep slope (25-30 deg) with trenches running across the slope.

    Trenches are perpendicular to the slope direction, creating cross-slope barriers.
    The friction_range in cfg is metadata — apply physics material friction separately.

    Args:
        difficulty: Terrain difficulty from 0 (gentler slope, shallow trenches) to 1 (steepest, deepest).
        cfg: Configuration for the terrain.

    Returns:
        Height field array with terrain heights.
    """
    width_pixels = int(cfg.size[0] / cfg.horizontal_scale)
    length_pixels = int(cfg.size[1] / cfg.horizontal_scale)

    slope_angle = cfg.slope_range[0] + difficulty * (cfg.slope_range[1] - cfg.slope_range[0])
    num_trenches = int(cfg.num_trenches_range[0] + difficulty * (cfg.num_trenches_range[1] - cfg.num_trenches_range[0]))
    trench_depth = cfg.trench_depth_range[0] + difficulty * (cfg.trench_depth_range[1] - cfg.trench_depth_range[0])
    trench_width = cfg.trench_width_range[0] + difficulty * (cfg.trench_width_range[1] - cfg.trench_width_range[0])

    # Meter-based centered coordinate grids
    x = (np.arange(width_pixels) - width_pixels / 2.0) * cfg.horizontal_scale
    y = (np.arange(length_pixels) - length_pixels / 2.0) * cfg.horizontal_scale
    xx, yy = np.meshgrid(x, y, indexing="ij")

    # Random slope direction
    slope_dir = np.random.uniform(0, 2 * np.pi)

    # Slope component: height increases along slope_dir
    along_slope = xx * np.cos(slope_dir) + yy * np.sin(slope_dir)
    slope_heights = along_slope * np.tan(slope_angle)
    slope_heights -= np.mean(slope_heights)

    heights = slope_heights.astype(np.float32)

    # Light surface roughness on the slope
    roughness = 0.03
    heights += np.random.uniform(-roughness, roughness, (width_pixels, length_pixels))

    # Trenches run perpendicular to slope (across the slope).
    # Their depth profile varies along the slope direction.
    along_slope_min = np.min(along_slope) * 0.75
    along_slope_max = np.max(along_slope) * 0.75

    for _ in range(num_trenches):
        trench_center = np.random.uniform(along_slope_min, along_slope_max)
        this_width = np.random.uniform(trench_width * 0.7, trench_width * 1.3)
        this_depth = np.random.uniform(trench_depth * 0.6, trench_depth)

        # Distance from trench centerline (measured along slope direction)
        dist = np.abs(along_slope - trench_center)  # meters

        edge_width = this_width * cfg.wall_softness
        inner_half = max(this_width / 2.0 - edge_width, 0.0)

        trench_profile = np.zeros_like(heights)
        trench_profile[dist < inner_half] = -this_depth

        mask_edge = (dist >= inner_half) & (dist < (inner_half + edge_width))
        if np.any(mask_edge) and edge_width > 0:
            t = (dist[mask_edge] - inner_half) / edge_width
            smooth_t = t * t * (3.0 - 2.0 * t)
            trench_profile[mask_edge] = -this_depth * (1.0 - smooth_t)

        heights += trench_profile

    heights = (heights / cfg.vertical_scale).astype(np.int16)
    return heights


@height_field_to_mesh
def steep_washout_terrain(difficulty: float, cfg: hf_custom_terrains_cfg.HfSteepWashoutTerrainCfg) -> np.ndarray:
    """Generate steep washout terrain with erosion channels and loose substrate.

    Simulates eroded steep slopes (25-30 degrees) with:
    - Erosion channels carved down the slope
    - Loose substrate roughness (unstable ground)
    - Random unstable patches (slumped material)

    The friction_range in cfg is metadata — apply physics material friction separately.

    Args:
        difficulty: Terrain difficulty from 0 (gentle slope, few channels) to 1 (steepest, most eroded).
        cfg: Configuration for the terrain.

    Returns:
        Height field array with terrain heights.
    """
    width_pixels = int(cfg.size[0] / cfg.horizontal_scale)
    length_pixels = int(cfg.size[1] / cfg.horizontal_scale)

    slope_angle = cfg.slope_range[0] + difficulty * (cfg.slope_range[1] - cfg.slope_range[0])
    num_channels = int(cfg.num_channels_range[0] + difficulty * (cfg.num_channels_range[1] - cfg.num_channels_range[0]))
    channel_depth = cfg.channel_depth_range[0] + difficulty * (cfg.channel_depth_range[1] - cfg.channel_depth_range[0])
    channel_width = cfg.channel_width_range[0] + difficulty * (cfg.channel_width_range[1] - cfg.channel_width_range[0])
    substrate_roughness = cfg.substrate_roughness_range[0] + difficulty * (
        cfg.substrate_roughness_range[1] - cfg.substrate_roughness_range[0]
    )

    # Meter-based centered coordinate grids
    x = (np.arange(width_pixels) - width_pixels / 2.0) * cfg.horizontal_scale
    y = (np.arange(length_pixels) - length_pixels / 2.0) * cfg.horizontal_scale
    xx, yy = np.meshgrid(x, y, indexing="ij")

    # Random slope direction
    slope_dir = np.random.uniform(0, 2 * np.pi)

    along_slope = xx * np.cos(slope_dir) + yy * np.sin(slope_dir)
    perp_slope = -xx * np.sin(slope_dir) + yy * np.cos(slope_dir)

    slope_heights = along_slope * np.tan(slope_angle)
    slope_heights -= np.mean(slope_heights)

    heights = slope_heights.astype(np.float32)

    # Erosion channels run DOWN the slope (parallel to slope direction).
    # Channel positions sampled across the slope width (perp_slope axis).
    perp_min = np.min(perp_slope) * 0.8
    perp_max = np.max(perp_slope) * 0.8

    for _ in range(num_channels):
        ch_center = np.random.uniform(perp_min, perp_max)
        this_width = np.random.uniform(channel_width * 0.5, channel_width * 1.5)
        this_depth = np.random.uniform(channel_depth * 0.5, channel_depth)

        dist = np.abs(perp_slope - ch_center)  # meters

        edge_width = this_width * 0.3
        inner_half = max(this_width / 2.0 - edge_width, 0.0)

        channel_profile = np.zeros_like(heights)
        channel_profile[dist < inner_half] = -this_depth

        mask_edge = (dist >= inner_half) & (dist < (inner_half + edge_width))
        if np.any(mask_edge) and edge_width > 0:
            t = (dist[mask_edge] - inner_half) / edge_width
            smooth_t = t * t * (3.0 - 2.0 * t)
            channel_profile[mask_edge] = -this_depth * (1.0 - smooth_t)

        heights += channel_profile

    # Loose substrate: high-frequency roughness simulating loose soil/gravel
    heights += np.random.uniform(-substrate_roughness, substrate_roughness, (width_pixels, length_pixels))

    # Medium-scale undulations (loose rock and soil slumps)
    freq = np.random.uniform(3, 6)
    heights += substrate_roughness * 0.3 * np.sin(freq * np.pi * xx / cfg.size[0]) * np.cos(
        freq * np.pi * yy / cfg.size[1]
    )

    # Unstable patches: random slumped/eroded areas of varying height
    num_patches = int(np.random.uniform(10, 25))
    for _ in range(num_patches):
        px = np.random.uniform(np.min(xx), np.max(xx))
        py = np.random.uniform(np.min(yy), np.max(yy))
        pr = np.random.uniform(0.15, 0.5)
        ph = np.random.uniform(-substrate_roughness * 1.5, substrate_roughness * 1.5)
        dist_patch = np.sqrt((xx - px) ** 2 + (yy - py) ** 2)
        patch = ph * np.maximum(0.0, 1.0 - (dist_patch / pr) ** 2)
        heights += patch

    heights = (heights / cfg.vertical_scale).astype(np.int16)
    return heights


@height_field_to_mesh
def bush_terrain(difficulty: float, cfg: hf_custom_terrains_cfg.HfBushTerrainCfg) -> np.ndarray:
    """Generate dense bush/vegetation terrain.

    Simulates dense shrubland with:
    - Tall narrow vegetation obstacles (stems/trunks, 3-6 per sq meter)
    - Hidden roots (elongated gaussian bumps beneath the canopy)
    - Highly uneven forest floor (0.3-0.5 m peak-to-valley height variance)

    Args:
        difficulty: Terrain difficulty from 0 (sparse low bushes) to 1 (dense tall vegetation).
        cfg: Configuration for the terrain.

    Returns:
        Height field array with terrain heights.
    """
    width_pixels = int(cfg.size[0] / cfg.horizontal_scale)
    length_pixels = int(cfg.size[1] / cfg.horizontal_scale)

    vegetation_density = cfg.vegetation_density_range[0] + difficulty * (
        cfg.vegetation_density_range[1] - cfg.vegetation_density_range[0]
    )
    obstacle_height = cfg.obstacle_height_range[0] + difficulty * (
        cfg.obstacle_height_range[1] - cfg.obstacle_height_range[0]
    )
    root_height = cfg.root_height_range[0] + difficulty * (cfg.root_height_range[1] - cfg.root_height_range[0])
    floor_roughness = cfg.floor_roughness_range[0] + difficulty * (
        cfg.floor_roughness_range[1] - cfg.floor_roughness_range[0]
    )

    heights = np.zeros((width_pixels, length_pixels), dtype=np.float32)

    # Layer 1: Uneven forest floor — large-scale undulations give 0.3-0.5 m peak-to-valley
    x_norm = np.linspace(0, 1, width_pixels)
    y_norm = np.linspace(0, 1, length_pixels)
    xn, yn = np.meshgrid(x_norm, y_norm, indexing="ij")

    freq = np.random.uniform(1.5, 3.0)
    heights += floor_roughness * np.sin(freq * np.pi * xn) * np.sin(freq * np.pi * yn)

    # Medium-scale irregularities
    heights += np.random.uniform(-floor_roughness * 0.4, floor_roughness * 0.4, (width_pixels, length_pixels))

    # Layer 2: Hidden roots (elongated gaussian bumps)
    num_roots = int(np.random.uniform(15, 40))
    for _ in range(num_roots):
        cx = np.random.randint(0, width_pixels)
        cy = np.random.randint(0, length_pixels)
        angle = np.random.uniform(0, np.pi)
        root_len = np.random.uniform(0.3, 1.0) / cfg.horizontal_scale
        root_wid = np.random.uniform(0.03, 0.08) / cfg.horizontal_scale
        rh = np.random.uniform(0.02, root_height)

        xp = np.arange(width_pixels) - cx
        yp = np.arange(length_pixels) - cy
        xpg, ypg = np.meshgrid(xp, yp, indexing="ij")

        x_rot = xpg * np.cos(angle) + ypg * np.sin(angle)
        y_rot = -xpg * np.sin(angle) + ypg * np.cos(angle)

        root = rh * np.exp(-(x_rot**2 / (2 * root_len**2) + y_rot**2 / (2 * root_wid**2)))
        heights += root

    # Layer 3: Vegetation obstacles — narrow dome-shaped spikes (stems/trunks)
    terrain_area = cfg.size[0] * cfg.size[1]
    num_vegetation = int(vegetation_density * terrain_area)

    for _ in range(num_vegetation):
        cx = np.random.randint(0, width_pixels)
        cy = np.random.randint(0, length_pixels)

        # Stem base radius: 5-15 cm (narrow to simulate stems)
        stem_radius = np.random.uniform(0.05, 0.15) / cfg.horizontal_scale
        stem_height = np.random.uniform(obstacle_height * 0.5, obstacle_height)

        xp = np.arange(width_pixels) - cx
        yp = np.arange(length_pixels) - cy
        xpg, ypg = np.meshgrid(xp, yp, indexing="ij")
        dist = np.sqrt(xpg**2 + ypg**2)

        # Conical stem profile
        stem = np.maximum(0.0, stem_height * (1.0 - dist / max(stem_radius, 1e-6)))
        heights = np.maximum(heights, stem)

    heights = (heights / cfg.vertical_scale).astype(np.int16)
    return heights
