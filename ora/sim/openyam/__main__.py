"""Open the bimanual OpenYAM viewer or exercise its controls headlessly."""

import argparse

import mujoco
import numpy as np

from ora.sim.openyam import load_model
from ora.sim.openyam.ycb import OBJECTS, PACK_OBJECTS


def check_motion(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    mujoco.mj_step(model, data, nstep=1000)
    targets = {
        "left_joint_1": float(data.actuator("left_joint_1").ctrl[0]) + 0.2,
        "right_joint_1": float(data.actuator("right_joint_1").ctrl[0]) - 0.2,
        "left_gripper": 0.05,
        "right_gripper": 0.0,
    }
    for actuator, target in targets.items():
        data.actuator(actuator).ctrl[0] = target
    mujoco.mj_step(model, data, nstep=1000)

    for side in ("left", "right"):
        joint = f"{side}_joint_1"
        gripper = f"{side}_gripper"
        np.testing.assert_allclose(data.joint(joint).qpos, targets[joint], atol=0.02)
        for finger in (1, 2):
            np.testing.assert_allclose(data.joint(f"{side}_finger_joint{finger}").qpos, targets[gripper], atol=0.003)
    if not np.isfinite(data.qpos).all() or data.warning.number.any():
        raise RuntimeError("MuJoCo reported a warning or non-finite joint positions")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", choices=("anvil", "i2rt"), default="anvil", help="simulator to view")
    parser.add_argument("--scene", choices=("cubes", "box", "ycb", "ycb-box"), default="cubes")
    parser.add_argument("--objects", nargs="+", choices=OBJECTS, help="YCB objects to include")
    parser.add_argument("--check", action="store_true", help="verify both arms and grippers without opening a window")
    args = parser.parse_args()
    if args.check and args.robot != "anvil":
        parser.error("--check exercises Anvil actuators; use --robot anvil")

    if args.objects and "ycb" not in args.scene:
        parser.error("--objects requires --scene ycb or ycb-box")
    ycb_objects = None
    if "ycb" in args.scene:
        ycb_objects = args.objects or (PACK_OBJECTS if args.scene == "ycb-box" else OBJECTS)
    model = load_model(args.robot, box_task=args.scene in ("box", "ycb-box"), ycb_objects=ycb_objects)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)

    if args.check:
        check_motion(model, data)
        print("OpenYAM simulation passed: both arms and both grippers reached their test targets.")
        return

    from mujoco import viewer

    viewer.launch(model, data)


if __name__ == "__main__":
    main()
