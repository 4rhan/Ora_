"""Inspect an OpenYAM workcell or check SDK feedback in Anvil's simulator."""

import argparse
import logging
from importlib.metadata import version
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING

from anvil.workcell import WorkcellConfig

if TYPE_CHECKING:
    from anvil.sim import World

CAMERA_LINKS = ("pole_cam", "left_wrist_cam", "right_wrist_cam")


def check_sim(workcell: WorkcellConfig, check_cameras: bool) -> None:
    from anvil.hw import SimHw
    from anvil.sim import World

    robot = workcell.robot
    with World(robot=robot, lockstep_hz=250) as world, SimHw(world) as sim_hw:
        _, positions, velocities = sim_hw.read()
        if len(positions) != robot.num_actuators or len(velocities) != robot.num_actuators:
            raise RuntimeError("SDK feedback does not match the workcell's actuator count")
        if not all(map(isfinite, positions + velocities)):
            raise RuntimeError("SDK returned non-finite joint feedback")
        print("Actuator order:", ", ".join(sim_hw.motors))
        for arm, chain in zip(robot.arms, robot.chains(), strict=True):
            pose = chain.fk([positions[index] for index in arm.chain_actuators])
            if not all(map(isfinite, pose.position + pose.orientation)):
                raise RuntimeError(f"SDK returned a non-finite tool pose for the {arm.side} arm")
            print(f"{arm.side} TCP (m): {[round(axis, 4) for axis in pose.position]}")
        if check_cameras:
            check_sim_cameras(world)


def check_sim_cameras(world: "World") -> None:
    from anvil.camera import Lens, Mode, SimCamera

    mode = Mode(width_px=320, height_px=180, fps=30)
    for link in CAMERA_LINKS:
        with SimCamera(world, name=link, mode=mode, lens=Lens.STANDARD) as camera, camera.reader() as reader:
            frame = reader.frame(timeout_s=5.0)
            if frame is None or not frame.jpeg or (frame.width_px, frame.height_px) != (mode.width_px, mode.height_px):
                raise RuntimeError(f"No valid {mode.width_px}x{mode.height_px} image from {link}")
            print(f"{link}: {frame.width_px}x{frame.height_px} JPEG ({len(frame.jpeg)} bytes)")


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--variant", choices=("v1", "v2"), help="Anvil stock preset (default: v2)")
    source.add_argument("--workcell", type=Path, help="load an existing Anvil workcell JSON")
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument("--inspect-only", action="store_true", help="print the configuration without starting a sim")
    operation.add_argument("--cameras", action="store_true", help="also capture a simulated frame from each camera")
    args = parser.parse_args()

    if args.workcell:
        workcell = WorkcellConfig.load(args.workcell)
    elif args.variant == "v1":
        workcell = WorkcellConfig.OPENYAM_V1_BIMANUAL
    else:
        workcell = WorkcellConfig.OPENYAM_V2_BIMANUAL

    robot = workcell.robot
    if len(robot.arms) != 2 or {str(arm.side) for arm in robot.arms} != {"left", "right"}:
        parser.error("expected a two-arm workcell with one left and one right arm")
    if any(len(arm.chain_actuators) != 6 or arm.gripper_actuator is None for arm in robot.arms):
        parser.error("each arm must have six joint actuators and a gripper actuator")
    links = robot.camera_links()
    print(f"Anvil SDK {version('anvil-robotics')} | {robot.variant} | {robot.num_actuators} actuators")
    for arm in robot.arms:
        print(f"{arm.name}: side={arm.side}, SDK bus={arm.bus}")
    print("Model camera links:", ", ".join(links) or "none")
    for camera in workcell.cameras:
        print(f"Configured camera {camera.name}: role={camera.role}, device={camera.device}, link={camera.link}")
    if args.inspect_only:
        return
    if args.cameras and not set(CAMERA_LINKS).issubset(links):
        parser.error("the workcell does not provide the pole and both wrist camera links")
    check_sim(workcell, check_cameras=args.cameras)


if __name__ == "__main__":
    main()
