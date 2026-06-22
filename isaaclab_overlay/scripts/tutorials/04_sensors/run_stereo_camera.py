# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""
This script demonstrates how to use the stereo camera sensor in Isaac Sim.

It creates a simple scene with a ground plane and a robot with a stereo camera attached,
then prints the stereo camera data to verify it's working correctly.

.. code-block:: bash

    # Run with ZED2i configuration
    ./isaaclab.sh -p scripts/tutorials/04_sensors/run_stereo_camera.py --camera zed2i

    # Run with OAK-D Pro Wide configuration
    ./isaaclab.sh -p scripts/tutorials/04_sensors/run_stereo_camera.py --camera oakd

"""

import argparse
import torch

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Tutorial on using stereo camera sensor.")
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments to spawn.")
parser.add_argument(
    "--camera",
    type=str,
    default="zed2i",
    choices=["zed2i", "oakd", "generic"],
    help="Stereo camera type to use.",
)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors import (
    OAKDProWide_StereoCameraCfg,
    StereoCameraCfg,
    ZED2i_StereoCameraCfg,
)
from isaaclab.sim import PinholeCameraCfg
from isaaclab.utils import configclass


def get_stereo_camera_cfg(camera_type: str) -> StereoCameraCfg:
    """Get the stereo camera configuration based on the camera type."""
    if camera_type == "zed2i":
        return ZED2i_StereoCameraCfg(
            prim_path="{ENV_REGEX_NS}/Robot/stereo_camera",
            resolution="720p",
            data_types=["rgb", "distance_to_camera"],
        )
    elif camera_type == "oakd":
        return OAKDProWide_StereoCameraCfg(
            prim_path="{ENV_REGEX_NS}/Robot/stereo_camera",
            data_types=["rgb", "distance_to_camera"],
            enable_center_camera=True,
            center_resolution="1080p",
        )
    else:  # generic
        return StereoCameraCfg(
            prim_path="{ENV_REGEX_NS}/Robot/stereo_camera",
            spawn=PinholeCameraCfg(
                focal_length=2.0,
                horizontal_aperture=3.6,
                clipping_range=(0.1, 20.0),
            ),
            baseline=0.1,  # 100mm
            width=640,
            height=480,
            data_types=["rgb", "distance_to_camera"],
        )


@configclass
class StereoCameraSceneCfg(InteractiveSceneCfg):
    """Configuration for a scene with a stereo camera."""

    # ground plane
    ground = AssetBaseCfg(
        prim_path="/World/defaultGroundPlane",
        spawn=sim_utils.GroundPlaneCfg(),
    )

    # lights
    dome_light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75)),
    )

    # a simple cube to look at
    cube = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Cube",
        spawn=sim_utils.CuboidCfg(
            size=(0.5, 0.5, 0.5),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0)),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(2.0, 0.0, 0.25)),
    )

    # robot stand-in (just an xform to attach the camera to)
    robot = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.CuboidCfg(
            size=(0.2, 0.2, 0.2),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.0, 1.0)),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.5)),
    )


def run_simulator(sim: sim_utils.SimulationContext, scene: InteractiveScene):
    """Run the simulator and print stereo camera data."""
    # Get the stereo camera
    stereo_camera = scene.sensors["stereo_camera"]

    # Simulation loop
    sim_dt = sim.get_physics_dt()
    count = 0

    while simulation_app.is_running():
        # Step simulation
        sim.step()
        count += 1

        # Update scene
        scene.update(sim_dt)

        # Print stereo camera info every 50 steps
        if count % 50 == 0:
            print("\n" + "=" * 60)
            print(f"Step: {count}")
            print("=" * 60)

            # Access stereo camera data
            data = stereo_camera.data

            print(f"\nStereo Camera Info:")
            print(f"  Baseline: {data.baseline} m")
            print(f"  Image shape: {data.image_shape}")
            print(f"  Position (world): {data.pos_w}")

            # Left camera data
            if data.left_output:
                print(f"\nLeft Camera:")
                for key, value in data.left_output.items():
                    print(f"  {key}: shape={value.shape}, dtype={value.dtype}")
                    if "distance" in key or "depth" in key:
                        valid_mask = value < float("inf")
                        if valid_mask.any():
                            print(f"    min={value[valid_mask].min():.3f}, max={value[valid_mask].max():.3f}")

            # Right camera data
            if data.right_output:
                print(f"\nRight Camera:")
                for key, value in data.right_output.items():
                    print(f"  {key}: shape={value.shape}, dtype={value.dtype}")

            # Center camera data (if available)
            if data.center_output:
                print(f"\nCenter Camera:")
                for key, value in data.center_output.items():
                    print(f"  {key}: shape={value.shape}, dtype={value.dtype}")

        # Exit after some steps in headless mode
        if args_cli.headless and count >= 200:
            break


def main():
    """Main function."""
    # Load simulation context
    sim_cfg = sim_utils.SimulationCfg(dt=0.01)
    sim = sim_utils.SimulationContext(sim_cfg)

    # Set main camera view
    sim.set_camera_view([2.5, 2.5, 2.5], [0.0, 0.0, 0.0])

    # Create scene configuration
    scene_cfg = StereoCameraSceneCfg(num_envs=args_cli.num_envs, env_spacing=2.0)

    # Add the stereo camera to the scene config
    stereo_camera_cfg = get_stereo_camera_cfg(args_cli.camera)
    scene_cfg.stereo_camera = stereo_camera_cfg

    # Create the scene
    scene = InteractiveScene(scene_cfg)

    # Reset the simulation
    sim.reset()

    print("\n" + "=" * 60)
    print(f"Stereo Camera Test - {args_cli.camera.upper()}")
    print("=" * 60)
    print(f"Camera type: {args_cli.camera}")
    print(f"Number of environments: {args_cli.num_envs}")
    print("=" * 60 + "\n")

    # Run the simulator
    run_simulator(sim, scene)


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
