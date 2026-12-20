"""Run a headless Ora policy rollout in the bimanual OpenYAM scene."""

import argparse
import asyncio
import json
import subprocess
import time
from collections.abc import Callable
from contextlib import ExitStack, contextmanager
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from ora.playground.presets import PRESETS
from ora.robot.client import StreamingPolicyClient
from ora.robot.controllers import VirtualLeaderEefController
from ora.sim.openyam import load_model
from ora.sim.openyam.ycb import OBJECTS, PACK_OBJECTS
from ora.sim.openyam.ycb import box_placements as ycb_box_placements

SIDES = ("left", "right")
CAMERAS = {
    "base_0_rgb": "pole_cam",
    "left_wrist_0_rgb": "left_wrist_cam",
    "right_wrist_0_rgb": "right_wrist_cam",
}
ACTION_SPACE = "xdof_bimanual_chunk_rel_eef_rot6d_measured_anchor"
CONTROL_HZ = 30
HORIZON = 5
GRIPPERS = [6, 13]
ARM_JOINTS = [*range(6), *range(7, 13)]
HOLD_TICKS = CONTROL_HZ // 2
TASK_PROMPTS = {
    "lift-blue": "Pick up the blue cube.",
    "put-cubes-in-box": (
        "Put both cubes inside the open gray box. Use the left hand for the blue cube first, "
        "then the right hand for the orange cube. Release each cube inside the box."
    ),
    "ycb-lift": "Pick up the selected YCB object.",
    "ycb-pack": "Put the selected YCB objects inside the open gray box and release them.",
}
CAMERA_PIPELINE = dict(zip(CAMERAS, PRESETS["real"]["camera_pipeline"], strict=True))
MODEL_SHAPES = {
    key: tuple(map(int, shape.split("x")))
    for key, shape in zip(CAMERAS, PRESETS["real"]["camera_shapes"], strict=True)
}


def model_frame(image: np.ndarray, key: str, shape: tuple[int, int]) -> np.ndarray:
    """Apply the real station's crop, then resize to the server's model shape."""
    crop = CAMERA_PIPELINE[key]["crop"]
    if crop is not None:
        x, y, width, height = crop
        image = image[y : y + height, x : x + width]
    height, width = shape
    # Preserve the station view if a fixed-contract server requests another aspect.
    h, w = image.shape[:2]
    if w * height > h * width:
        cut = h * width // height
        image = image[:, (w - cut) // 2 : (w - cut) // 2 + cut]
    else:
        cut = w * height // width
        image = image[(h - cut) // 2 : (h - cut) // 2 + cut]
    return np.asarray(Image.fromarray(image).resize((width, height), Image.Resampling.BILINEAR)).copy()


class OpenYamRollout:
    def __init__(
        self, camera_shapes: list[tuple[int, int]], *, robot="anvil", gain=1.0, task="lift-blue", objects=None,
    ) -> None:
        self.task = task
        self.is_ycb = task.startswith("ycb-")
        self.has_box = task in ("put-cubes-in-box", "ycb-pack")
        selected = tuple(objects or PACK_OBJECTS) if self.is_ycb else None
        self.object_names = selected or ("blue_block", "orange_block")
        self.primary_object = self.object_names[0]
        joint_prefix = "joint" if robot == "i2rt" else "joint_"
        arm_joints = [[f"{side}_{joint_prefix}{joint}" for joint in range(1, 7)] for side in SIDES]
        site_suffix = "grasp_site" if robot == "i2rt" else "ora_tcp"
        self.tcp_sites = [f"{side}_{site_suffix}" for side in SIDES]
        model = self.model = load_model(robot, tabletop_task=True, box_task=self.has_box, ycb_objects=selected)
        model.vis.global_.offheight = max(720, *(height for height, _ in camera_shapes))
        model.vis.global_.offwidth = max(1280, *(width for _, width in camera_shapes))
        self.data = mujoco.MjData(model)
        self.controller = VirtualLeaderEefController(
            model,
            [name for joints in arm_joints for name in joints],
            self.tcp_sites,
            continuity_cost=0.2,
        )
        finger_suffix = "left_finger" if robot == "i2rt" else "finger_joint1"
        fingers = [f"{side}_{finger_suffix}" for side in SIDES]
        self.joint_names = [name for joints, finger in zip(arm_joints, fingers, strict=True) for name in (*joints, finger)]
        self.actuator_names = [
            name for side, joints in zip(SIDES, arm_joints, strict=True) for name in (*joints, f"{side}_gripper")
        ]
        self.gripper_openings = np.array([model.joint(name).range[1] for name in fingers])
        self.actuator_ids = [model.actuator(name).id for name in self.actuator_names]
        self.arm_ranges = np.array([model.joint(self.joint_names[i]).range for i in ARM_JOINTS])
        self.home_commands = model.key("home").ctrl[self.actuator_ids].copy()
        self.gain = gain
        self.correction = np.ones(len(ARM_JOINTS))
        self.record_frame: Callable[[], None] | None = None
        self.reset()

    def reset(self) -> None:
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key("home").id)
        mujoco.mj_step(self.model, self.data, nstep=250)
        mujoco.mj_forward(self.model, self.data)
        self.blue_start_z = float(self.data.body(self.primary_object).xpos[2])
        self.blue_max_z = self.blue_start_z
        self.lift_streak = self.max_lift_streak = 0
        self.box_streak = 0
        self.start_time = float(self.data.time)
        self.control_tick = 0
        self.target = self.measured_joints()

    def box_placements(self) -> dict[str, bool]:
        """Count complete cube footprints, stable support and release from robot geoms."""
        if self.is_ycb:
            return ycb_box_placements(self.model, self.data, self.object_names)
        bottom = self.model.geom("box_bottom")
        centre = bottom.pos[:2]
        half_size = np.array([0.10, 0.14])
        floor_z = bottom.pos[2] + bottom.size[2]
        cube_ids = {self.model.geom(f"{colour}_block_geom").id for colour in ("blue", "orange")}
        support_ids = {self.model.geom(f"box_{part}").id for part in ("bottom", "front", "back", "left", "right")}
        placements = {}
        for colour in ("blue", "orange"):
            name = f"{colour}_block"
            geom = self.data.geom(f"{name}_geom")
            extent = np.abs(geom.xmat.reshape(3, 3)) @ self.model.geom(geom.id).size
            inside = np.all(np.abs(geom.xpos[:2] - centre) + extent[:2] <= half_size + 0.002)
            above_floor = floor_z - 0.003 <= geom.xpos[2] - extent[2]
            near_box = geom.xpos[2] <= floor_z + 0.08
            touching = {
                int(contact.geom2 if contact.geom1 == geom.id else contact.geom1)
                for contact in self.data.contact
                if geom.id in (contact.geom1, contact.geom2) and contact.dist <= 0.001
            }
            allowed = support_ids | (cube_ids - {geom.id})
            supported = bool(touching & allowed)
            released = touching <= allowed
            slow = np.linalg.norm(self.data.joint(f"{name}_joint").qvel[:3]) < 0.03
            placements[colour] = bool(inside and above_floor and near_box and supported and released and slow)
        return placements

    def estimate_gain(self) -> np.ndarray:
        """Fit each arm joint's response from two settled, free-space probes."""
        probe = 0.08
        endpoints = []
        for direction in (-1, 1):
            self.reset()
            target = self.target.copy()
            target[ARM_JOINTS] = self.home_commands[ARM_JOINTS] + direction * probe
            samples = []
            for tick in range(CONTROL_HZ):
                self.step(target)
                if tick >= CONTROL_HZ - 6:
                    samples.append(self.measured_joints()[ARM_JOINTS])
            endpoints.append(np.mean(samples, axis=0))
        self.reset()
        return (endpoints[1] - endpoints[0]) / (2 * probe)

    def measured_joints(self) -> np.ndarray:
        measured = np.array([self.data.joint(name).qpos[0] for name in self.joint_names])
        measured[GRIPPERS] = np.clip(1.0 - measured[GRIPPERS] / self.gripper_openings, 0.0, 1.0)
        return measured

    def measured_state(self) -> np.ndarray:
        state = []
        grippers = self.measured_joints()[GRIPPERS]
        for name, gripper in zip(self.tcp_sites, grippers, strict=True):
            site = self.data.site(name)
            state.extend(site.xpos)
            state.extend(site.xmat.reshape(3, 3)[:, :2].T.ravel())
            state.append(gripper)
        return np.asarray(state, dtype=np.float32)

    def step(self, target: np.ndarray) -> None:
        commands = target.copy()
        home = self.home_commands[ARM_JOINTS]
        commands[ARM_JOINTS] = home + self.gain * np.clip(
            self.correction * (commands[ARM_JOINTS] - home),
            self.arm_ranges[:, 0] - home,
            self.arm_ranges[:, 1] - home,
        )
        commands[GRIPPERS] = (1.0 - commands[GRIPPERS]) * self.gripper_openings
        for name, command in zip(self.actuator_names, commands, strict=True):
            self.data.actuator(name).ctrl[0] = command
        self.control_tick += 1
        time_goal = self.start_time + self.control_tick / CONTROL_HZ
        ticks = round((time_goal - self.data.time) / self.model.opt.timestep)
        mujoco.mj_step(self.model, self.data, nstep=ticks)
        mujoco.mj_forward(self.model, self.data)
        if self.data.warning.number.any() or not np.isfinite(self.data.qpos).all():
            raise RuntimeError("MuJoCo reported a numerical warning during action playback")
        self.blue_max_z = max(self.blue_max_z, float(self.data.body(self.primary_object).xpos[2]))
        lift = float(self.data.body(self.primary_object).xpos[2]) - self.blue_start_z
        self.lift_streak = self.lift_streak + 1 if lift >= 0.05 else 0
        self.max_lift_streak = max(self.max_lift_streak, self.lift_streak)
        if self.has_box:
            self.box_streak = self.box_streak + 1 if all(self.box_placements().values()) else 0
        if self.record_frame is not None:
            self.record_frame()

    def execute(self, actions: np.ndarray, anchor: np.ndarray) -> None:
        if actions.shape != (HORIZON, 20) or not np.isfinite(actions).all():
            raise ValueError(f"expected finite Ora actions with shape ({HORIZON}, 20), got {actions.shape}")
        for action in actions:
            self.target = self.controller.compute_joint_targets(self.target, action, anchor)
            self.step(self.target)


@contextmanager
def record_video(sim: OpenYamRollout, path: Path):
    width, height = 960, 540
    sim.model.vis.global_.offwidth = max(sim.model.vis.global_.offwidth, width)
    sim.model.vis.global_.offheight = max(sim.model.vis.global_.offheight, height)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [0.48, 0.0, 1.0]
    camera.distance, camera.azimuth, camera.elevation = 2.0, 90.0, -85.0
    command = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{width}x{height}",
        "-framerate",
        str(CONTROL_HZ),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with mujoco.Renderer(sim.model, width=width, height=height) as renderer:
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:

            def write_frame() -> None:
                renderer.update_scene(sim.data, camera=camera)
                encoder.stdin.write(renderer.render().tobytes())

            sim.record_frame = write_frame
            try:
                yield
            finally:
                sim.record_frame = None
                encoder.stdin.close()
            if encoder.wait() != 0:
                raise RuntimeError("ffmpeg failed to encode the rollout video")


async def run_rollout(
    model_url: str, prompt: str, chunks: int, video: Path | None, *,
    robot="anvil", gain=1.0, mode=None, seed=None, task="lift-blue", objects=None, stop_on_success=False,
) -> dict:
    async with StreamingPolicyClient(model_url, robot_id="openyam-sim", timeout_s=45.0) as policy:
        hello = policy.hello
        if (hello["action_space_id"], hello["state_dim"], hello["action_horizon"], hello["action_dim"]) != (
            ACTION_SPACE,
            20,
            HORIZON,
            20,
        ):
            raise ValueError("model server does not use Ora's 20D bimanual end-effector actions")
        if hello["action_start_offset_steps"] != HORIZON:
            raise ValueError("model server does not predict one five-step chunk ahead")
        camera_keys = hello["camera_keys"]
        if set(camera_keys) != set(CAMERAS) or len(camera_keys) != len(CAMERAS):
            raise ValueError(f"unexpected model camera keys: {camera_keys}")
        camera_shapes = (
            [MODEL_SHAPES[key] for key in camera_keys]
            if hello.get("max_image_tokens") is not None
            else [tuple(shape[:2]) for shape in hello["camera_shapes"]]
        )
        sim = OpenYamRollout(camera_shapes, robot=robot, gain=gain, task=task, objects=objects)
        estimated = sim.estimate_gain() if mode is not None else None
        if mode == "adaptive":
            # Limit amplification when the probe has weak or non-monotonic motion.
            sim.correction = 1.0 / np.clip(estimated, 0.5, 1.0)
        start = sim.measured_joints()
        await policy.start(prompt, seed=seed, camera_shapes=[(*shape, 3) for shape in camera_shapes])
        pending = None
        executed = 0
        with ExitStack() as stack:
            if video is not None:
                stack.enter_context(record_video(sim, video))
            renderer = stack.enter_context(mujoco.Renderer(sim.model, height=720, width=1280))
            for index in range(chunks):
                frames = []
                for key, shape in zip(camera_keys, camera_shapes, strict=True):
                    renderer.update_scene(sim.data, camera=CAMERAS[key])
                    frames.append(model_frame(renderer.render(), key, shape))
                anchor = sim.measured_state()
                t0 = time.monotonic()
                turn = await policy.act(frames, anchor)
                for reasoning in turn.reasoning:
                    print(f"Ora: {reasoning.strip()}", flush=True)
                if pending is None:
                    # The first observation predicts controls starting five ticks after capture.
                    for _ in range(HORIZON):
                        sim.step(sim.target)
                else:
                    sim.execute(*pending)
                    executed += 1
                if stop_on_success and sim.has_box and sim.box_streak >= CONTROL_HZ:
                    pending = None
                    print("All requested objects placed and released for one second.", flush=True)
                    break
                if turn.actions is None:
                    pending = None
                    break
                pending = (turn.actions, anchor)
                print(f"Received chunk {index + 1} in {time.monotonic() - t0:.2f}s", flush=True)
            if pending is not None:
                sim.execute(*pending)
                executed += 1
        if not executed:
            raise RuntimeError("The policy closed before producing an action chunk")
        delta = np.max(np.abs((sim.measured_joints() - start)[ARM_JOINTS]))
        print(f"Executed {executed} chunks ({sim.data.time - sim.start_time:.3f}s simulated)")
        print(f"Largest final arm-joint change: {delta:.4f} rad")
        print(f"{sim.primary_object} peak lift: {sim.blue_max_z - sim.blue_start_z:.4f} m")
        print(f"Longest hold above 5 cm: {sim.max_lift_streak / CONTROL_HZ:.2f}s")
        placements = sim.box_placements() if sim.has_box else None
        success = sim.box_streak >= HOLD_TICKS if placements is not None else sim.max_lift_streak >= HOLD_TICKS
        if placements is not None:
            print(f"Released objects inside box: {sum(placements.values())}/{len(placements)}; task success: {success}")
        return {
            "robot": robot,
            "mode": mode,
            "injected_joint_gain": gain,
            "estimated_joint_gains": estimated.tolist() if estimated is not None else None,
            "command_multipliers": sim.correction.tolist(),
            "arm_joints": [sim.joint_names[i] for i in ARM_JOINTS],
            "prompt": prompt,
            "task": task,
            "objects": list(sim.object_names),
            "primary_object": sim.primary_object,
            "policy_seed": seed,
            "requested_chunks": chunks,
            "executed_chunks": executed,
            "sim_seconds": float(sim.data.time - sim.start_time),
            "peak_lift_m": sim.blue_max_z - sim.blue_start_z,
            "final_lift_m": float(sim.data.body(sim.primary_object).xpos[2]) - sim.blue_start_z,
            "longest_hold_s": sim.max_lift_streak / CONTROL_HZ,
            "box_placements": placements,
            "final_box_hold_s": sim.box_streak / CONTROL_HZ,
            "final_object_positions": {
                name: sim.data.body(name).xpos.tolist() for name in sim.object_names
            },
            "success": success,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Ora streaming WebSocket URL")
    parser.add_argument("--prompt", help="override the selected task's instruction")
    parser.add_argument("--task", choices=tuple(TASK_PROMPTS), default="lift-blue")
    parser.add_argument("--objects", nargs="+", choices=OBJECTS, help="selected YCB objects; first is the lift target")
    parser.add_argument(
        "--stop-on-success", action="store_true", help="stop after all objects stay placed for one second"
    )
    parser.add_argument("--chunks", type=int, default=8)
    parser.add_argument("--video", type=Path, help="record the simulator view as an MP4 with ffmpeg")
    parser.add_argument("--robot", choices=("i2rt", "anvil"), default="anvil")
    parser.add_argument("--gain", type=float, default=1.0, help="simulated arm command gain around home")
    parser.add_argument("--mode", choices=("baseline", "adaptive"), help="run the calibration probes with or without correction")
    parser.add_argument("--seed", type=int, help="policy sampling seed")
    parser.add_argument("--report", type=Path, help="write settings and outcome to JSON")
    args = parser.parse_args()
    if args.chunks < 1:
        parser.error("--chunks must be positive")
    if not 0.0 < args.gain <= 1.0:
        parser.error("--gain must be in (0, 1]")
    if (args.task == "put-cubes-in-box" or args.task.startswith("ycb-")) and args.robot != "anvil":
        parser.error("box and YCB tasks currently use --robot anvil")
    if args.objects and not args.task.startswith("ycb-"):
        parser.error("--objects requires --task ycb-lift or ycb-pack")
    objects = tuple(args.objects or PACK_OBJECTS) if args.task.startswith("ycb-") else None
    prompt = args.prompt or TASK_PROMPTS[args.task]
    if args.prompt is None and args.task == "ycb-pack":
        names = ", ".join(name.replace("_", " ") for name in objects)
        prompt = f"Put the following objects inside the open gray box: {names}. Release every object inside the box."
    elif args.prompt is None and args.task == "ycb-lift":
        prompt = f"Pick up the {objects[0].replace('_', ' ')}."
    for path in (args.video, args.report):
        if path is not None and path.exists():
            parser.error(f"output already exists: {path}")
    report = asyncio.run(run_rollout(
        args.model, prompt, args.chunks, args.video,
        robot=args.robot, gain=args.gain, mode=args.mode, seed=args.seed, task=args.task,
        objects=objects, stop_on_success=args.stop_on_success,
    ))
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("x") as output:
            json.dump(report, output, indent=2)
            output.write("\n")


if __name__ == "__main__":
    main()
