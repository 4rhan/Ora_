# Anvil OpenYAM in Ora's YAM Box layout

Run the MuJoCo tabletop scene from the Ora repository root. The viewer opens
at the I2RT station's home arm angles with both Anvil grippers open.

```bash
uv run --no-project --python 3.12 --with mujoco==3.2.6 python -m ora.sim.openyam
```

Use the viewer's **Control** panel to move either arm and gripper. Use **Simulation → Key**
to reload the `home` keyframe. The camera selector offers `pole_cam`,
`left_wrist_cam`, and `right_wrist_cam`.

For a comparison, run these in separate terminals from the repository root:

```bash
MUJOCO_GL=glfw ora/sim/openyam/.venv/bin/python -m ora.sim.openyam --robot anvil
MUJOCO_GL=glfw ora/sim/openyam/.venv/bin/python -m ora.sim.openyam --robot i2rt
```

Both launchers load the default pre-inference arm targets, `HOME_Q` in `ora/robot/poses.py`,
and start with fully open grippers, using each model's own gripper travel. Startup
and the viewer's `home` reset use these targets. The Ora Anvil rollout uses the
same loader. Matching joint angles does not make the tool poses exactly equal:
the two robots retain their own link dimensions, grippers and simulated dynamics.

Run the same scene headlessly to check that both arms and both coupled grippers respond.

```bash
uv run --no-project --python 3.12 --with mujoco==3.2.6 python -m ora.sim.openyam --check
```

For a Python controller, load `ora.sim.openyam.SCENE_PATH` with
`mujoco.MjModel.from_xml_path` and initialize data with the `home` keyframe.
The 14 position controls are ordered as six left arm joints, left gripper,
six right arm joints, and right gripper. Arm targets are in radians. Each
gripper target is one finger's travel in metres, from 0 (closed) to 0.05 (open).
MuJoCo couples the opposing finger to it.

The robot geometry comes from [Anvil Hardware at a081f84](https://github.com/anvil-robotics/anvil-hw/tree/a081f845bef0cfe5ae1ccccf84cf6ac57e4ac16a/openyam)
under the [Apache-2.0 license](assets/LICENSE). The [MJCF](assets/openyam-bimanual.xml)
is adapted to Ora's checked-in
[YAM Box reference](../../../serving/sglang/omni_yam/data/mujoco/yam/yam_box_visual.xml):

- Bases at `(0.2525, ±0.310, 0.780)` metres: **620 mm** apart, with parallel base axes.
- White work surface at 780 mm, with the reference cell walls and gantry envelope.
- Reference D405 optical mounts and 58° vertical field of view; wrist mounts are
  expressed in the Anvil hand frame. Camera housings are simple visual proxies.
- Default pre-inference arm angles from [Ora's shared HOME_Q](../../robot/poses.py).
- Ora tool axes on Anvil's actual TCP, with Anvil link geometry, travel and joint
  limits retained. The TCP is 130 mm along flange Z; I2RT's reference is 134.7 mm.

The [camera manifest](assets/openyam-bimanual-cameras.yaml) describes the adapted
optical mounts. The [URDF](assets/openyam-bimanual.urdf) remains the unmodified
upstream Anvil model with its original 610 mm spacing and camera mounts; it does
**not** describe the adapted simulation. These are nominal configurations, not
measurements of a physical station. See [physical mounting and deployment](HARDWARE_ALIGNMENT.md).

See the [Anvil SDK setup](../../../envs/anvil-hardware/README.md) for the
vendor simulator and scripts to inspect the physical workcell configuration.

## Run an Ora policy in simulation

Install the rollout dependencies in the OpenYAM environment:

```bash
uv pip install --python ora/sim/openyam/.venv/bin/python -r ora/sim/openyam/requirements-rollout.txt
```

Point the controller at an Ora streaming WebSocket. Use a local SSH forward
if the model server is on the GPU host.

```bash
source ora/sim/openyam/.venv/bin/activate
MUJOCO_GL=egl python -m ora.sim.openyam.rollout --model ws://127.0.0.1:18379 --chunks 8
```

To record the overview camera, add `--video outputs/openyam-ora.mp4` with
`ffmpeg` installed.

For the harder task, add an open gray box and ask Ora to place both cubes inside:

```bash
MUJOCO_GL=egl ora/sim/openyam/.venv/bin/python -m ora.sim.openyam.rollout \
  --model ws://127.0.0.1:18379 --robot anvil --task put-cubes-in-box \
  --seed 0 --chunks 180 --report outputs/two-cubes-box.json --video outputs/two-cubes-box.mp4
```

Success requires both complete cube footprints inside the box, supported by the
box or the other cube, moving below 3 cm/s, and without contact with the robot,
for at least the final 0.5 seconds. A pickup or one cube in the box does not pass.

## YCB objects

The repository includes six textured YCB objects with convex collision meshes:
mustard bottle, tomato soup can, cracker box, gelatin box, banana, and lemon.
View all six, or a box task with one to three selected objects:

```bash
MUJOCO_GL=glfw ora/sim/openyam/.venv/bin/python -m ora.sim.openyam --scene ycb
MUJOCO_GL=glfw ora/sim/openyam/.venv/bin/python -m ora.sim.openyam \
  --scene ycb-box --objects tomato_soup_can gelatin_box lemon
```

Run packing tasks against Ora by changing the object selection. These commands
use the local SSH tunnel; on SRA itself, use `ws://127.0.0.1:18060`:

```bash
MUJOCO_GL=egl ora/sim/openyam/.venv/bin/python -m ora.sim.openyam.rollout \
  --model ws://127.0.0.1:18379 --task ycb-pack --objects tomato_soup_can \
  --seed 0 --chunks 120 --stop-on-success --report outputs/ycb-1.json --video outputs/ycb-1.mp4
```

For two objects use `--objects tomato_soup_can gelatin_box --chunks 180`; for
three add `lemon` and use `--chunks 240`. Give each run unique report/video names.
The default instruction names every selected object. `--prompt` overrides it.
Use `--task ycb-lift --objects mustard_bottle` for a single-object lift instead;
the first selected object is its target. Custom instructions retain the selected
task's measured goal criteria.

Packing counts complete collision footprints, stable support, and release from
the robot. `--stop-on-success` stops after all selected objects stay placed for
one second; otherwise the report evaluates the final half-second. Objects are
real size and retain their source masses; collision and friction approximations
are described in the [asset notes](assets/ycb/README.md).

This headless rollout sends the top and two wrist views and both measured
tool poses. It applies Ora's 30 Hz action chunks through the existing Ora IK
controller and reports joint movement and peak blue-block lift. It uses a
shared YAM Box world frame and advances simulation in lockstep, so
rollout wall time does not measure real-time hardware performance.

### Test-time system identification

Run the blue cube lift four times in order, using the same prompt, policy seed,
and chunk budget. In each run, the simulator multiplies arm joint commands
relative to home by 0.70. Both modes measure the response to two small joint
probes and reset the scene before the lift. Only adaptive mode uses those
measurements to compensate the commands. Ora's weights stay frozen.

| Run | Robot | Mode |
| --- | --- | --- |
| 1 | `i2rt` | `baseline` |
| 2 | `i2rt` | `adaptive` |
| 3 | `anvil` | `baseline` |
| 4 | `anvil` | `adaptive` |

Run 1 from the rollout environment with the Ora model tunnel open:

```bash
MUJOCO_GL=egl python -m ora.sim.openyam.rollout \
  --model ws://127.0.0.1:18379 --robot i2rt --mode baseline --gain 0.7 \
  --seed 0 --chunks 60 --report outputs/system-id/01-i2rt-baseline.json \
  --video outputs/system-id/01-i2rt-baseline.mp4
```

Use the matching robot, mode, and fresh output paths for each subsequent run.
Compare peak lift and longest hold within each robot's pair. A run counts as
successful if the cube stays at least 5 cm above its starting height for at
least 0.5 seconds. The two pairs are a pilot to check the setup and look for a
behavior change. Repeated trials would be needed to estimate success rates.

All cameras render at 1280×720. The head uses the real preset's crop
`(x=160, y=180, width=960, height=540)`; wrist frames resize to 640×360.
Servers supporting per-session camera shapes receive those sizes. Fixed-shape
servers retain their advertised sizes, with an aspect-preserving crop/resize
after the same station crop. Resizing uses Pillow bilinear interpolation.

Check the base placement, camera transforms across multiple poses, crop pixels,
and Ora's no-op and Cartesian action coordinates without a model server:

```bash
ora/sim/openyam/.venv/bin/python -m unittest ora.tests.sim.test_openyam_alignment -v
```
