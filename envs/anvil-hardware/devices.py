"""List candidate OpenYAM CAN interfaces and camera devices on Linux."""

import argparse
import os
import stat
from pathlib import Path

ARPHRD_CAN = "280"


def check_assignments(can_devices: list[str], buses: dict[str, str], cameras: dict[str, Path]) -> list[str]:
    errors = []
    for role, interface in buses.items():
        if interface not in can_devices:
            errors.append(f"{role} arm: {interface} is not a visible SocketCAN interface")

    resolved_cameras = {}
    for role, path in cameras.items():
        try:
            target = path.resolve(strict=True)
            if not stat.S_ISCHR(target.stat().st_mode) or target.parent != Path("/dev") or not (
                target.name.startswith("video") and target.name[5:].isdigit()
            ):
                raise ValueError("does not resolve to a V4L2 video device")
            if not os.access(target, os.R_OK | os.W_OK):
                raise ValueError("current user lacks read/write access")
            if target in resolved_cameras:
                raise ValueError(f"already assigned to the {resolved_cameras[target]} camera")
            resolved_cameras[target] = role
        except (OSError, ValueError) as error:
            errors.append(f"{role} camera: {path}: {error}")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left-can", help="SocketCAN interface assigned to the left arm")
    parser.add_argument("--right-can", help="SocketCAN interface assigned to the right arm")
    parser.add_argument("--pole-camera", type=Path)
    parser.add_argument("--left-camera", type=Path)
    parser.add_argument("--right-camera", type=Path)
    args = parser.parse_args()
    buses = {"left": args.left_can, "right": args.right_can}
    cameras = {"pole": args.pole_camera, "left wrist": args.left_camera, "right wrist": args.right_camera}
    assignments = [*buses.values(), *cameras.values()]
    if any(assignments) and not all(assignments):
        parser.error("supply both CAN assignments and all three camera paths to validate a workcell")

    interfaces = Path("/sys/class/net")
    can_devices = [
        interface.name
        for interface in sorted(interfaces.iterdir())
        if (interface / "type").read_text().strip() == ARPHRD_CAN
    ]
    print("CAN interfaces:", ", ".join(can_devices) or "none")

    dev = Path("/dev")
    stable_paths = sorted((*dev.glob("v4l/by-id/*"), *dev.glob("v4l/by-path/*")))
    camera_nodes = sorted(dev.glob("video[0-9]*"))
    print("Video devices:", ", ".join(str(path) for path in camera_nodes) or "none")
    for path in stable_paths:
        print(f"  {path} -> {path.resolve()}")

    if all(assignments):
        errors = check_assignments(can_devices, buses, cameras)
        if errors:
            parser.exit(1, "\n".join(errors) + "\n")
        print("Both CAN assignments and all three camera device paths are visible to this user.")


if __name__ == "__main__":
    main()
