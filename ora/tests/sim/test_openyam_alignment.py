"""Check the OpenYAM adaptation against Ora's actual YAM Box reference."""

import importlib.util
import unittest
from pathlib import Path

import numpy as np

HAS_SIM = all(importlib.util.find_spec(name) is not None for name in ("mujoco", "mink"))


@unittest.skipUnless(HAS_SIM, "requires the OpenYAM rollout environment")
class OpenYamAlignmentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import mujoco

        from ora.sim.openyam import SCENE_PATH

        cls.mj = mujoco
        root = Path(__file__).resolve().parents[3]
        cls.reference = mujoco.MjModel.from_xml_path(
            str(root / "serving/sglang/omni_yam/data/mujoco/yam/yam_box_visual.xml")
        )
        cls.model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))

    def test_bases_and_camera_mounts_match_reference_across_poses(self):
        """Compare wrist cameras in flange coordinates, retaining Anvil link lengths."""
        m, ref = self.model, self.reference
        d, rd = self.mj.MjData(m), self.mj.MjData(ref)
        for angles in ([0] * 6, [-0.5, 0.5, 1, -1, 0.2, 0.1], [0.4, 1.2, 2, 0.3, -0.4, -0.5]):
            for side in ("left", "right"):
                for i, q in enumerate(angles, 1):
                    d.joint(f"{side}_joint_{i}").qpos[0] = q
                    rd.joint(f"{side}_joint{i}").qpos[0] = q
            self.mj.mj_forward(m, d)
            self.mj.mj_forward(ref, rd)
            for side in ("left", "right"):
                np.testing.assert_allclose(d.body(f"{side}_base_link").xpos, rd.body(f"{side}_arm").xpos)
                cam, rcam = d.camera(f"{side}_wrist_cam"), rd.camera(side)
                body, rbody = d.body(f"{side}_link_6"), rd.body(f"{side}_link_6")
                rot, rrot = body.xmat.reshape(3, 3), rbody.xmat.reshape(3, 3)
                np.testing.assert_allclose(
                    rot.T @ (cam.xpos - body.xpos), rrot.T @ (rcam.xpos - rbody.xpos), atol=1e-10
                )
                np.testing.assert_allclose(
                    rot.T @ cam.xmat.reshape(3, 3), rrot.T @ rcam.xmat.reshape(3, 3), atol=1e-10
                )
                # Ora's grasp axes are flange Z rotated 180 degrees.
                np.testing.assert_allclose(
                    d.site(f"{side}_ora_tcp").xmat.reshape(3, 3), rot @ np.diag([-1, -1, 1]), atol=1e-5
                )
            np.testing.assert_allclose(d.camera("pole_cam").xpos, rd.camera("top").xpos, atol=1e-10)
            np.testing.assert_allclose(d.camera("pole_cam").xmat, rd.camera("top").xmat, atol=1e-10)
        np.testing.assert_allclose(m.cam_fovy, 58)

    def test_shared_home_on_start_and_repeated_reset(self):
        from ora.robot.poses import HOME_Q
        from ora.sim.openyam import load_model

        arm_positions = []
        for robot in ("anvil", "i2rt"):
            model = load_model(robot)
            data = self.mj.MjData(model)
            for _ in range(2):
                self.mj.mj_resetDataKeyframe(model, data, model.key("home").id)
                values = []
                for side in ("left", "right"):
                    for i in range(1, 7):
                        name = f"{side}_joint_{i}" if robot == "anvil" else f"{side}_joint{i}"
                        values.append(data.joint(name).qpos[0])
                        self.assertEqual(data.joint(name).qpos[0], data.actuator(name).ctrl[0])
                    finger = f"{side}_finger_joint1" if robot == "anvil" else f"{side}_left_finger"
                    self.assertEqual(data.joint(finger).qpos[0], 0.05 if robot == "anvil" else 0.0475)
                arm_positions.append(values)
                np.testing.assert_array_equal(values, HOME_Q[[*range(6), *range(7, 13)]])
                self.assertFalse(data.qvel.any())
                self.assertEqual(data.time, 0)
                data.qpos[:] = 0.1
                data.qvel[:] = 0.2
                data.ctrl[:] = 0.3
                data.time = 10
        np.testing.assert_allclose(arm_positions, np.tile(arm_positions[0], (4, 1)), atol=0)
        ref_table = self.reference.geom(self.reference.body("play_table").geomadr[0])
        np.testing.assert_allclose(self.model.geom("table").pos, ref_table.pos)
        np.testing.assert_allclose(self.model.geom("table").size, ref_table.size)

    def test_real_camera_crop_keeps_correct_pixels(self):
        from ora.sim.openyam.rollout import model_frame

        image = np.zeros((720, 1280, 3), dtype=np.uint8)
        image[180:720, 160:1120] = [30, 80, 160]
        top = model_frame(image, "base_0_rgb", (540, 960))
        np.testing.assert_array_equal(top, image[180:720, 160:1120])
        wrist = model_frame(image, "left_wrist_0_rgb", (360, 640))
        self.assertEqual(wrist.shape, (360, 640, 3))
        np.testing.assert_array_equal(wrist[0, 0], [0, 0, 0])
        np.testing.assert_array_equal(wrist[200, 200], [30, 80, 160])

    def test_ora_noop_and_small_cartesian_action(self):
        from ora.sim.openyam.rollout import OpenYamRollout

        sim = OpenYamRollout([(540, 960), (360, 640), (360, 640)])
        anchor, joints = sim.measured_state(), sim.measured_joints()
        action = np.zeros(20)
        for offset in (0, 10):
            action[offset + 3 : offset + 9] = [1, 0, 0, 0, 1, 0]
            action[offset + 9] = anchor[offset + 9]
        target = sim.controller.compute_joint_targets(joints, action, anchor)
        np.testing.assert_allclose(target, joints, atol=1e-5)
        for side, offset in (("left", 0), ("right", 10)):
            np.testing.assert_allclose(
                anchor[offset : offset + 3], sim.data.site(f"{side}_ora_tcp").xpos, atol=1e-7
            )
        action[0] = 0.01
        target = sim.controller.compute_joint_targets(joints, action, anchor)
        fk = self.mj.MjData(sim.model)
        for name, value in zip(sim.joint_names, target, strict=True):
            if "finger" not in name:
                fk.joint(name).qpos[0] = value
        self.mj.mj_forward(sim.model, fk)
        self.assertGreater(fk.site("left_ora_tcp").xpos[0], anchor[0] + 0.003)
        np.testing.assert_allclose(fk.site("right_ora_tcp").xpos, anchor[10:13], atol=1e-4)
        sim.execute(np.tile(action, (5, 1)), anchor)
        self.assertFalse(sim.data.warning.number.any())
        self.assertTrue(np.isfinite(sim.measured_state()).all())

    def test_box_task_counts_released_settled_cubes_and_rejects_partial_placement(self):
        from ora.sim.openyam.rollout import MODEL_SHAPES, OpenYamRollout

        sim = OpenYamRollout(list(MODEL_SHAPES.values()), task="put-cubes-in-box")
        self.assertEqual(sim.box_placements(), {"blue": False, "orange": False})
        for colour, y in (("blue", 0.05), ("orange", -0.05)):
            sim.data.joint(f"{colour}_block_joint").qpos[:] = [0.75, y, 0.8101, 1, 0, 0, 0]
        self.mj.mj_forward(sim.model, sim.data)
        for _ in range(30):
            sim.step(sim.target)
        self.assertEqual(sim.box_placements(), {"blue": True, "orange": True})
        self.assertGreaterEqual(sim.box_streak, 15)
        joint = sim.data.joint("blue_block_joint")
        # Its centre is inside, but the rotated cube protrudes through the box wall.
        joint.qpos[:] = [0.67, 0.05, 0.81, np.cos(np.pi / 8), 0, 0, np.sin(np.pi / 8)]
        joint.qvel[:] = 0
        self.mj.mj_forward(sim.model, sim.data)
        self.assertFalse(sim.box_placements()["blue"])
        # A cube above the opening without support is not a completed placement.
        joint.qpos[:] = [0.75, 0.05, 0.86, 1, 0, 0, 0]
        self.mj.mj_forward(sim.model, sim.data)
        self.assertFalse(sim.box_placements()["blue"])


if __name__ == "__main__":
    unittest.main()
