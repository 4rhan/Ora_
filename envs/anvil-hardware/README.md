# Anvil OpenYAM Python SDK

This environment is for the Anvil SDK and its bundled MuJoCo backend. It is
separate from Ora's `yam-hardware` environment for i2rt arms and from the
[standalone OpenYAM scene](../../ora/sim/openyam/README.md).
That scene now uses Ora's YAM Box mounting and camera layout. The SDK's stock
presets remain unchanged; see the [mounting targets and deployment boundary](../../ora/sim/openyam/HARDWARE_ALIGNMENT.md).

From the Ora checkout, set up the environment once:

```bash
uv venv --python 3.12 envs/anvil-hardware/.venv
source envs/anvil-hardware/.venv/bin/activate
uv pip install -r envs/anvil-hardware/requirements.txt
```

On Linux x86-64 the [Anvil 2.2.0 wheel](https://pypi.org/project/anvil-robotics/2.2.0/)
requires glibc 2.39 or newer. Check the robot host as well as the development
machine.

## Check the SDK

```bash
python envs/anvil-hardware/check_sdk.py
MUJOCO_GL=egl ANVIL_SIM_RENDERER=mujoco python envs/anvil-hardware/check_sdk.py --cameras
```

The first command launches Anvil's local simulator and checks joint feedback
and both tool poses. The second probes the SDK's pole and wrist camera streams.
On this development host, SDK camera capture timed out waiting for the first
frame. The separate Ora MuJoCo scene rendered all three views.

The script defaults to the stock V2 bimanual
workcell. Use `--variant v1` for the stock V1. These simulated checks leave
the drives disabled.

## Inspect the robot host

On the Linux robot host, list CAN and camera device candidates before assigning
the two arm roles and three camera roles. If you have an Anvil workcell JSON
from that host, inspect its configuration separately.

```bash
python envs/anvil-hardware/devices.py
python envs/anvil-hardware/check_sdk.py --workcell /path/to/workcell.json --inspect-only
```

The inventory reads Linux device names and symlinks. The configuration check
prints the SDK buses and configured camera assignments. Both commands are
read-only on the robot host. The stock SDK presets have camera mount links
but use the saved workcell configuration for physical camera device paths.

After identifying the devices, validate the proposed mapping on the robot
host as the account that will run Ora. Replace the example paths with the
stable paths reported by the inventory:

```bash
python envs/anvil-hardware/devices.py \
  --left-can can0 --right-can can1 \
  --pole-camera /dev/v4l/by-id/POLE_CAMERA \
  --left-camera /dev/v4l/by-id/LEFT_WRIST_CAMERA \
  --right-camera /dev/v4l/by-id/RIGHT_WRIST_CAMERA
```

The mapping check verifies that the configured CAN interfaces are visible
and that the camera roles resolve to distinct video devices with usable
permissions. It does not validate camera frames or motor feedback.

## Run Ora on a real Anvil OpenYAM

Run these steps on the Ubuntu 24.04 or newer robot host with the two OpenYAM
follower arms and three cameras attached. Use the workcell JSON saved for
that physical station. It must contain the arm mounts, motor configuration,
camera device paths, and keep-out geometry for that station. Complete the
Anvil host setup and bring up the CAN links before running Ora. Stop any
other app that currently owns the arm buses or cameras.

```bash
uv venv --python 3.12 envs/anvil-hardware/.venv
source envs/anvil-hardware/.venv/bin/activate
uv pip install -r envs/anvil-hardware/requirements-ora.txt
```

The checkpoint runs on a GPU server. Keep this SSH tunnel open on the robot
host, replacing the SSH target if the model server is on a different machine:

```bash
ssh -N -o ExitOnForwardFailure=yes -L 18379:127.0.0.1:18379 sra@10.27.100.101
```

If the model server needs to be started, run this on the GPU host from an
Ora checkout with the SGLang runtime installed. Substitute the path to its
local FP8 checkpoint:

```bash
bash serving/sglang/run.sh /path/to/ora-fp8-main 0 18379 \
  --quantization fp8 --max-clients 1 --max-context-tokens 32768 \
  --camera base_0_rgb=540x960 --camera left_wrist_0_rgb=360x640 \
  --camera right_wrist_0_rgb=360x640
```

From the Ora checkout on the robot host, check the Anvil readiness report,
camera images, and model interface with the drives disabled:

```bash
source envs/anvil-hardware/.venv/bin/activate
export PYTHONPATH="$PWD"
python envs/anvil-hardware/run_ora.py --workcell /path/to/workcell.json \
  --preview-dir outputs/openyam-hardware-preview
```

Open the three preview JPEGs and verify the pole and wrist views. The runner
selects the cameras by their workcell links by default. If the links differ
or are unset, pass their workcell names using `--pole-camera`,
`--left-camera`, and `--right-camera`.

For the first live run, use an empty workspace with both arms supported at
startup and an operator at the physical stop. Confirm the workcell's base
orientation and tool calibration on the actual station. The runner uses the
simulator's nominal +90° local tool rotation for policy observations.
Use `--tool-yaw-deg` only if the station's SDK tool axes require a different
rotation. Start with one chunk and observe the direction of movement:

```bash
python envs/anvil-hardware/run_ora.py --workcell /path/to/workcell.json \
  --execute --chunks 1 --prompt 'Move the left gripper a little toward the center of the table.'
```

The live runner asks for `ENABLE` before enabling both arms. It uses Anvil's
end-effector controller, collision stop, and motor-dropout handling. Stop
policy motion with Ctrl-C. At the end it requests a freeze and waits for the
operator to support both arms and type `DISABLE`. **Disabling removes torque
and the arms can fall under gravity.** A hardware fault or loss of power can
also remove the hold. Do the first run at the station with the stop available.
Increase the chunk limit only after verifying the first motion and the stop.

The policy path has been checked without connected hardware. Live camera
selection, tool calibration, collision geometry, and motion still need the
operator's verification on the robot.
