"""List candidate OpenYAM CAN interfaces and camera devices on Linux."""

from pathlib import Path

ARPHRD_CAN = "280"


def main() -> None:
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


if __name__ == "__main__":
    main()
