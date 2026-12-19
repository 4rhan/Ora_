"""Run a headless Ora policy rollout in the bimanual OpenYAM scene."""

import argparse
import asyncio
import subprocess
import time
from collections.abc import Callable
from contextlib import ExitStack, contextmanager
from pathlib import Path

import mujoco
import numpy as np

from ora.robot.client import StreamingPolicyClient
from ora.robot.controllers import VirtualLeaderEefController
from ora.sim.openyam import SCENE_PATH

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
# Match the origin used by Ora's reference real YAM Box station.
REFERENCE_MIDPOINT = np.array([0.2525, 0.0, 0.780])


class OpenYamRollout:
    def __init__(self, camera_shapes: list[tuple[int, int]]) -> None:
        spec = mujoco.MjSpec.from_file(str(SCENE_PATH))
        arm_joints = [[f"{side}_joint_{joint}" for joint in range(1, 7)] for side in SIDES]
        self.tcp_sites = [f"{side}_ora_tcp" for side in SIDES]
        for side, site in zip(SIDES, self.tcp_sites, strict=True):
            # Anvil's hand is rotated 90° about flange Z. Ora's grasp axes are rotated 180°.
            spec.body(f"{side}_hand_tcp").add_site(
                name=site, quat=[np.sqrt(0.5), 0, 0, np.sqrt(0.5)], group=4, size=[0.003, 0.003, 0.003]
            )
        model = self.model = spec.compile()
        model.vis.global_.offheight = max(height for height, _ in camera_shapes)
        model.vis.global_.offwidth = max(width for _, width in camera_shapes)
        self.data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, self.data, model.key("home").id)
        mujoco.mj_step(model, self.data, nstep=250)

        base_midpoint = np.mean([self.data.body(f"{side}_base_link").xpos for side in SIDES], axis=0)
        self.frame_offset = REFERENCE_MIDPOINT - base_midpoint
        self.controller = VirtualLeaderEefController(
            model,
            [name for joints in arm_joints for name in joints],
            self.tcp_sites,
            ik_frame_origins=(self.frame_offset, self.frame_offset),
            continuity_cost=0.2,
        )
        self.joint_names = [
            name for side, joints in zip(SIDES, arm_joints, strict=True) for name in (*joints, f"{side}_finger_joint1")
        ]
        self.actuator_names = [
            name for side, joints in zip(SIDES, arm_joints, strict=True) for name in (*joints, f"{side}_gripper")
        ]
        self.gripper_openings = np.array([model.joint(f"{side}_finger_joint1").range[1] for side in SIDES])
        self.blue_start_z = float(self.data.body("blue_block").xpos[2])
        self.blue_max_z = self.blue_start_z
        self.start_time = float(self.data.time)
        self.control_tick = 0
        self.target = self.measured_joints()
        self.record_frame: Callable[[], None] | None = None

    def measured_joints(self) -> np.ndarray:
        measured = np.array([self.data.joint(name).qpos[0] for name in self.joint_names])
        measured[GRIPPERS] = np.clip(1.0 - measured[GRIPPERS] / self.gripper_openings, 0.0, 1.0)
        return measured

    def measured_state(self) -> np.ndarray:
        state = []
        grippers = self.measured_joints()[GRIPPERS]
        for name, gripper in zip(self.tcp_sites, grippers, strict=True):
            site = self.data.site(name)
            state.extend(site.xpos + self.frame_offset)
            state.extend(site.xmat.reshape(3, 3)[:, :2].T.ravel())
            state.append(gripper)
        return np.asarray(state, dtype=np.float32)

    def step(self, target: np.ndarray) -> None:
        commands = target.copy()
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
        self.blue_max_z = max(self.blue_max_z, float(self.data.body("blue_block").xpos[2]))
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
    camera.lookat[:] = [0.36, 0.0, 0.18]
    camera.distance, camera.azimuth, camera.elevation = 1.48, 140.0, -37.0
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


async def run_rollout(model_url: str, prompt: str, chunks: int, video: Path | None) -> None:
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
        camera_shapes = [tuple(shape[:2]) for shape in hello["camera_shapes"]]
        sim = OpenYamRollout(camera_shapes)
        start = sim.measured_joints()
        await policy.start(prompt)
        pending = None
        executed = 0
        with ExitStack() as stack:
            if video is not None:
                stack.enter_context(record_video(sim, video))
            renderers = {
                shape: stack.enter_context(mujoco.Renderer(sim.model, height=shape[0], width=shape[1]))
                for shape in dict.fromkeys(camera_shapes)
            }
            for index in range(chunks):
                frames = []
                for key, shape in zip(camera_keys, camera_shapes, strict=True):
                    renderer = renderers[shape]
                    renderer.update_scene(sim.data, camera=CAMERAS[key])
                    frames.append(renderer.render().copy())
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
        delta = np.max(np.abs((sim.measured_joints() - start)[[i for i in range(14) if i not in GRIPPERS]]))
        print(f"Executed {executed} chunks ({sim.data.time - sim.start_time:.3f}s simulated)")
        print(f"Largest final arm-joint change: {delta:.4f} rad")
        print(f"Blue block peak lift: {sim.blue_max_z - sim.blue_start_z:.4f} m")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Ora streaming WebSocket URL")
    parser.add_argument("--prompt", default="Pick up the blue cube.")
    parser.add_argument("--chunks", type=int, default=8)
    parser.add_argument("--video", type=Path, help="record the simulator view as an MP4 with ffmpeg")
    args = parser.parse_args()
    if args.chunks < 1:
        parser.error("--chunks must be positive")
    if args.video is not None and args.video.exists():
        parser.error(f"video already exists: {args.video}")
    asyncio.run(run_rollout(args.model, args.prompt, args.chunks, args.video))


if __name__ == "__main__":
    main()
