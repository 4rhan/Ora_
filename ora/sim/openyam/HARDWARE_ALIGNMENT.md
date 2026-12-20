# Mounting OpenYAM to match Ora's YAM Box reference

The adapted MuJoCo scene is a target layout for physical assembly. Changing it
does not change the Anvil SDK's stock workcell or move physical arms. The model
source is Anvil's checked-in `openyam-bimanual` asset; compatibility with a
particular V1/V2 hardware revision still needs verification.

Use the frame of Ora's checked-in `yam_box_visual.xml`: +Z is up, +X extends
from the arm bases into the task area, and +Y points toward the left arm.
Coordinates below are metres. Base heights refer to the model's base-link
origins; measure the physical mounting face offset before positioning brackets.

| Item | Target in the common station frame |
| --- | --- |
| Left base-link origin | `(0.2525, +0.310, 0.780)` |
| Right base-link origin | `(0.2525, −0.310, 0.780)` |
| Base axes | Parallel, same orientation on both arms |
| Separation | 620 mm, measured between base-link origins |
| Work surface | Z = 0.780; X from 0.3025 to 0.8975; Y from −0.650 to +0.650 |
| Top camera optical centre | `(0.0860051, 0, 1.7043205)` |
| Top camera optical quaternion, WXYZ | `(0.183011972491, −0.683012897334, 0.683012897334, −0.183011972491)` |
| Wrist camera optical centre in Anvil hand frame | Approximately `(0.0950000, 0.0016996, 0.0120000)` on each hand |
| Wrist camera optical quaternion in hand frame, WXYZ | Approximately `(0.6407153, −0.2991423, −0.2991410, 0.6407125)` |

Camera frames above use +Z out of the lens, +X image-right and +Y image-down.
Full-precision transforms are in [the camera manifest](assets/openyam-bimanual-cameras.yaml).
Mounts must clear the gripper throughout its motion. Anvil's wider hand remains
visible in the wrist images; identical camera transforms cannot make its
appearance identical to I2RT's gripper.

The target camera model is the reference D405 projection: 1280×720 and a 58°
vertical field of view. Reproduce the real preset's head crop (160, 180, 960, 540)
and halve wrist images to 640×360. Anvil's stock cameras have a different nominal
lens. To use them, measure their intrinsics and extrinsics and use those in both
the simulator and observation pipeline, or fit D405 cameras with matching mounts.
A resolution change alone does not match field of view.

Use Anvil's own kinematics, actuator order, joint limits and gripper travel when
connecting hardware. The adapted model exposes `left_ora_tcp` / `right_ora_tcp`
at the actual Anvil TCP (130 mm along flange Z) with Ora's grasp orientation
(180° about flange Z). Its 4.7 mm difference from I2RT's nominal grasp location
is retained. Canonical Ora gripper values are 0 open and 1 closed; the simulator
maps these to 50 mm and 0 mm finger travel respectively. The SDK's physical
gripper calibration and command units must be mapped separately.

The existing `ora.playground.stations.yam_real` adapter drives the I2RT SDK.
The OpenYAM rollout in this directory drives MuJoCo. Physical Anvil operation
still requires an Anvil SDK adapter that reads measured joints, computes TCP
poses using the calibrated workcell, captures all three cameras, and applies
Ora's targets with the robot's existing stop and drive-limit behavior. Do not
select the I2RT hardware adapter for Anvil arms.

Before that integration, use the [Anvil SDK tools](../../../envs/anvil-hardware/README.md)
to identify the hardware revision, saved workcell, two arm buses and three camera
devices. Update the physical workcell with measured transforms rather than
assuming the simulation's nominal mounts were reproduced exactly. Successful
simulation checks do not establish policy success on physical hardware.
