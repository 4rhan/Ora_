# Anvil OpenYAM bimanual simulation

Run the MuJoCo tabletop scene from the Ora repository root. The viewer opens
at the station's home arm angles with both grippers half open.

```bash
uv run --no-project --python 3.12 --with mujoco==3.2.6 python -m ora.sim.openyam
```

Use the viewer's **Control** panel to move either arm and gripper. Use **Simulation → Key**
to reload the `home` keyframe. The camera selector offers `pole_cam`,
`left_wrist_cam`, and `right_wrist_cam`.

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

The [URDF](assets/openyam-bimanual.urdf), [MJCF](assets/openyam-bimanual.xml),
[camera poses](assets/openyam-bimanual-cameras.yaml), and their referenced meshes
come from [Anvil Hardware at a081f84](https://github.com/anvil-robotics/anvil-hw/tree/a081f845bef0cfe5ae1ccccf84cf6ac57e4ac16a/openyam)
under the [Apache-2.0 license](assets/LICENSE). Anvil's model sets the arm
spacing to 610 mm and supplies the nominal camera poses and pinhole projection.
Ora adds the tabletop, two blocks, position controls and a home pose based on
the [hardware station configuration](../../../envs/yam-hardware/station/home.json).
The scene uses nominal dimensions and camera settings. It runs directly in MuJoCo
with manual or Python control.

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

This headless rollout sends the top and two wrist views and both measured
tool poses. It applies Ora's 30 Hz action chunks through the existing Ora IK
controller and reports joint movement and peak blue-block lift. It uses a
nominal station-frame alignment and advances simulation in lockstep, so
rollout wall time does not measure real-time hardware performance.
