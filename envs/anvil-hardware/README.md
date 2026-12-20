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
