"""Run the Ora streaming policy through Anvil's bimanual OpenYAM controller."""

import argparse
import asyncio
import sys
import time
from contextlib import ExitStack
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from ora.robot.client import StreamingPolicyClient

CAMERA_LINKS = {
    "base_0_rgb": "pole_cam",
    "left_wrist_0_rgb": "left_wrist_cam",
    "right_wrist_0_rgb": "right_wrist_cam",
}
ACTION_SPACE = "xdof_bimanual_chunk_rel_eef_rot6d_measured_anchor"
ORA_MIDPOINT = np.array([0.2525, 0.0, 0.780])
CONTROL_HZ = 30
HORIZON = 5


def camera_bindings(workcell, configured_names):
    selected = {}
    for (key, link), explicit_name in zip(CAMERA_LINKS.items(), configured_names, strict=True):
        matches = [
            camera for camera in workcell.cameras
            if (camera.name == explicit_name if explicit_name else camera.link == link) and camera.device
        ]
        if len(matches) != 1:
            raise ValueError(f"Expected one physical camera for {key}; assign its workcell name explicitly.")
        selected[key] = matches[0]
    if len({Path(camera.device).resolve() for camera in selected.values()}) != len(CAMERA_LINKS):
        raise ValueError("The three camera roles must use distinct devices.")
    return selected


def read_cameras(readers, shapes):
    frames = [reader.frame(timeout_s=0.5) for reader in readers]
    now = time.monotonic_ns()
    if any(frame is None or not frame.jpeg for frame in frames):
        raise RuntimeError("A required camera stopped producing frames.")
    if any(not 0 <= now - frame.stamps.published_ns <= 250_000_000 for frame in frames):
        raise RuntimeError("Camera feedback is stale.")
    images = []
    for frame, (height, width, _) in zip(frames, shapes, strict=True):
        with Image.open(BytesIO(frame.jpeg)) as jpeg:
            image = jpeg.convert("RGB")
            in_width, in_height = image.size
            crop_width = min(in_width, in_height * width // height)
            crop_height = min(in_height, in_width * height // width)
            x, y = (in_width - crop_width) // 2, (in_height - crop_height) // 2
            image = image.crop((x, y, x + crop_width, y + crop_height))
            images.append(np.asarray(image.resize((width, height), Image.Resampling.BOX)))
    return images


def measured_joints(runtime):
    snapshot = runtime.latest()
    q = np.asarray(snapshot.q)
    if (q.shape != (14,) or not np.isfinite(q).all() or not all(snapshot.measured)
            or snapshot.status_names != ["Enabled"] * 14
            or not 0 <= time.monotonic_ns() - snapshot.t_ns <= 200_000_000):
        raise RuntimeError("Expected fresh feedback from all 14 enabled actuators.")
    return q


def encode_state(arms, q, offset, tool_rotation):
    poses = [arm.tip_pose(q.tolist()) for arm in arms]
    openings = np.array([arm.tuning.gripper.gripper_map.opening_m for arm in arms])
    if not np.isfinite(openings).all() or np.any(openings <= 0):
        raise ValueError("The SDK gripper maps must declare positive jaw openings.")
    widths = np.array([arm.gripper_width_m(q.tolist()) for arm in arms])
    if not np.isfinite(widths).all():
        raise RuntimeError("Non-finite gripper feedback.")
    state = []
    for pose, width, travel in zip(poses, widths, openings, strict=True):
        rotation = Rotation.from_quat(pose.orientation) * tool_rotation
        state.extend(np.asarray(pose.position) + offset)
        state.extend(rotation.as_matrix()[:, :2].T.ravel())
        state.append(np.clip(1 - width / travel, 0, 1))
    state = np.asarray(state, dtype=np.float32)
    if not np.isfinite(state).all():
        raise RuntimeError("The SDK returned a non-finite tool pose.")
    return state, poses, openings


def decode_targets(actions, poses, openings, pose_factory, target_factory, command_factory):
    if actions.shape != (HORIZON, 20) or not np.isfinite(actions).all():
        raise ValueError("Expected five finite 20D policy actions.")
    commands = []
    for row in actions.reshape(HORIZON, 2, 10):
        targets = []
        for action, anchor, opening in zip(row, poses, openings, strict=True):
            first, second = action[3:6].astype(float), action[6:9].astype(float)
            if np.linalg.norm(first) < 1e-6:
                raise ValueError("Degenerate policy rotation.")
            first /= np.linalg.norm(first)
            second -= first * (first @ second)
            if np.linalg.norm(second) < 1e-6:
                raise ValueError("Degenerate policy rotation.")
            second /= np.linalg.norm(second)
            delta = Rotation.from_matrix(np.column_stack((first, second, np.cross(first, second))))
            if np.linalg.norm(action[:3]) > 0.12 or delta.magnitude() > np.pi / 3 or not 0 <= action[9] <= 1:
                raise ValueError("Policy action exceeds the first-run translation, rotation, or gripper bounds.")
            # The action's rotation is world-relative. The constant tool-axis correction cancels on decode.
            orientation = (delta * Rotation.from_quat(anchor.orientation)).as_quat()
            pose = pose_factory((np.asarray(anchor.position) + action[:3]).tolist(), orientation.tolist())
            targets.append(target_factory(pose, grip_m=float((1 - action[9]) * opening), hand_speed_mps=0.06))
        commands.append(command_factory(targets))
    return commands


def wait_for_support():
    while True:
        try:
            if input("Support both arms for drive shutdown, then type DISABLE: ").strip() == "DISABLE":
                return
        except KeyboardInterrupt:
            continue


async def stream(args, workcell, cameras, offset):
    from anvil.camera import Camera
    from anvil.control import ArmTarget, CollisionStop, EePoseCommand, EePoseController, Runtime, control_arms
    from anvil.hw import DamiaoHw, buses
    from anvil.kinematics import Pose

    async with StreamingPolicyClient(args.model, robot_id="anvil-openyam-hardware", timeout_s=15) as policy:
        hello = policy.hello
        keys = hello["camera_keys"]
        shapes = hello["camera_shapes"]
        if (hello["action_space_id"], hello["state_dim"], hello["action_horizon"], hello["action_dim"]) != (
            ACTION_SPACE, 20, HORIZON, 20
        ) or set(keys) != set(CAMERA_LINKS) or len(keys) != 3:
            raise ValueError("The model server does not advertise Ora's bimanual end-effector contract.")
        if len(shapes) != 3 or any(len(shape) != 3 or shape[2] != 3 for shape in shapes):
            raise ValueError("The model server did not advertise three RGB camera shapes.")
        with ExitStack() as stack:
            readers = []
            for key in keys:
                config = cameras[key]
                camera = stack.enter_context(Camera(config.device, config.mode, config.controls))
                readers.append(stack.enter_context(camera.reader()))
            images = read_cameras(readers, shapes)
            for key, image in zip(keys, images, strict=True):
                print(f"{key}: {cameras[key].name} -> {image.shape}")
                if args.preview_dir:
                    args.preview_dir.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(image).save(args.preview_dir / f"{key}.jpg")
            if not args.execute:
                print("Readiness, camera frames and the model interface passed.")
                return

            robot = workcell.robot
            collision_stop = CollisionStop(workcell)
            controller = EePoseController(robot, collision_stop=collision_stop)
            arms = control_arms(robot, EePoseController)
            tool_rotation = Rotation.from_euler("z", args.tool_yaw_deg, degrees=True)
            print("The next step enables the drives. Clear the work area and keep the stop control within reach.")
            if input("Type ENABLE to begin the supervised rollout: ").strip() != "ENABLE":
                return
            hw = DamiaoHw(buses(robot))
            try:
                hw.enable(require_enabled=True, stop_on_dropout=True)
                runtime = Runtime(hw, [controller])
            except BaseException:
                wait_for_support()
                hw.close()
                raise

            try:
                runtime.start()
                if runtime.realtime_refusal:
                    raise RuntimeError(f"Anvil real-time loop refused: {runtime.realtime_refusal}")
                measured_joints(runtime)
                runtime.activate(runtime.controller(EePoseController))
                await policy.start(args.prompt)
                for index in range(args.chunks):
                    images = read_cameras(readers, shapes)
                    q = measured_joints(runtime)
                    state, poses, openings = encode_state(arms, q, offset, tool_rotation)
                    observed = time.monotonic()
                    turn = await asyncio.wait_for(policy.act(images, state), timeout=25)
                    if turn.actions is None:
                        break
                    commands = decode_targets(turn.actions, poses, openings, Pose, ArmTarget, EePoseCommand)
                    await asyncio.sleep(max(0, hello["action_start_offset_steps"] / CONTROL_HZ
                                            - (time.monotonic() - observed)))
                    if np.max(np.abs(measured_joints(runtime) - q)) > 0.03:
                        raise RuntimeError("The robot moved while the model was reasoning. Discarding the chunk.")
                    for command in commands:
                        measured_joints(runtime)
                        if collision_stop.holding():
                            raise RuntimeError("Anvil's collision stop is holding a target.")
                        runtime.send_command(command)
                        await asyncio.sleep(1 / CONTROL_HZ)
                    print(f"Executed chunk {index + 1}/{args.chunks}", flush=True)
                    # Let the SDK's 100 ms stale-command hold engage before observing the next chunk.
                    await asyncio.sleep(0.10)
            finally:
                try:
                    runtime.freeze()
                finally:
                    wait_for_support()
                    runtime.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workcell", required=True, type=Path)
    parser.add_argument("--model", default="ws://127.0.0.1:18379")
    parser.add_argument("--pole-camera", help="workcell name for the pole camera")
    parser.add_argument("--left-camera", help="workcell name for the left wrist camera")
    parser.add_argument("--right-camera", help="workcell name for the right wrist camera")
    parser.add_argument("--preview-dir", type=Path, help="save the three model inputs for operator review")
    parser.add_argument("--prompt", help="task instruction for an enabled rollout")
    parser.add_argument("--chunks", type=int, default=1)
    parser.add_argument("--tool-yaw-deg", type=float, default=90, help="local SDK tool-to-Ora rotation about Z")
    parser.add_argument("--execute", action="store_true", help="enable drives and execute the requested policy rollout")
    args = parser.parse_args()
    if args.chunks < 1 or not np.isfinite(args.tool_yaw_deg):
        parser.error("expected a positive chunk count and finite tool rotation")
    if args.execute and (not args.prompt or not sys.stdin.isatty()):
        parser.error("--execute requires --prompt and an interactive operator terminal")

    from anvil.hw import check_readiness
    from anvil.workcell import WorkcellConfig

    workcell = WorkcellConfig.load(args.workcell)
    robot = workcell.robot
    if (str(robot.variant) not in {"openyam/v1", "openyam/v2"}
            or [str(arm.side) for arm in robot.arms] != ["left", "right"]
            or any(str(arm.role) != "follower" or len(arm.chain_actuators) != 6 or arm.gripper_actuator is None
                   for arm in robot.arms)):
        parser.error("expected two OpenYAM follower arms in left/right order, each with a gripper")
    mounts = {mount.prefix: mount for mount in robot.mounts}
    if not {"left_", "right_"} <= mounts.keys():
        parser.error("expected left_ and right_ arm mounts in the workcell")
    xyz = np.asarray([mounts[side].xyz_m for side in ("left_", "right_")])
    if xyz[0, 1] <= xyz[1, 1] or np.linalg.norm((xyz[0] - xyz[1])[[0, 2]]) > 0.03:
        parser.error("expected the standard OpenYAM frame: arms side by side along the world Y axis")
    offset = ORA_MIDPOINT - xyz.mean(axis=0)
    cameras = camera_bindings(workcell, (args.pole_camera, args.left_camera, args.right_camera))
    report = check_readiness(workcell, configure_buses=False, strict=True)
    print(report.render(), flush=True)
    if not report.ok:
        parser.exit(1, "Anvil hardware readiness check failed.\n")
    try:
        asyncio.run(stream(args, workcell, cameras, offset))
    except KeyboardInterrupt:
        parser.exit(130)


if __name__ == "__main__":
    main()
