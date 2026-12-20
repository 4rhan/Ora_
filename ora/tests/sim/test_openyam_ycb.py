"""Physical and goal checks for the 1/2/3-object YCB packing scenes."""

import importlib.util
import unittest

import numpy as np

HAS_SIM = all(importlib.util.find_spec(name) is not None for name in ("mujoco", "mink"))


@unittest.skipUnless(HAS_SIM, "requires the OpenYAM simulation environment")
class YcbSceneTest(unittest.TestCase):
    def test_showcase_has_six_textured_objects_with_source_masses(self):
        import mujoco

        from ora.sim.openyam import load_model
        from ora.sim.openyam.ycb import OBJECTS, metadata

        model = load_model(ycb_objects=OBJECTS)
        info = metadata()
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
        mujoco.mj_step(model, data, nstep=1000)
        mujoco.mj_forward(model, data)
        for name in OBJECTS:
            np.testing.assert_allclose(model.body(name).mass[0], info[name]["mass_kg"], rtol=1e-6)
            self.assertGreaterEqual(data.body(name).xpos[2], 0.78)
            visual = model.geom(f"{name}_visual_geom")
            self.assertEqual(visual.contype[0], 0)
            self.assertGreaterEqual(visual.matid[0], 0)
        self.assertGreaterEqual(model.ntex, len(OBJECTS))
        self.assertFalse(data.warning.number.any())

    def test_one_two_three_released_placements_and_reset(self):
        import mujoco

        from ora.sim.openyam.rollout import MODEL_SHAPES, OpenYamRollout
        from ora.sim.openyam.ycb import PACK_OBJECTS, metadata

        info = metadata()
        positions = {"tomato_soup_can": (0.70, -0.07), "gelatin_box": (0.77, 0.07), "lemon": (0.81, -0.07)}
        for count in (1, 2, 3):
            with self.subTest(count=count):
                objects = PACK_OBJECTS[:count]
                sim = OpenYamRollout(list(MODEL_SHAPES.values()), task="ycb-pack", objects=objects)
                self.assertFalse(any(sim.box_placements().values()))
                for name in objects:
                    x, y = positions[name]
                    low = np.array(info[name]["collision_vertices_m"])[:, 2].min()
                    sim.data.joint(f"{name}_joint").qpos[:] = [x, y, 0.79 - low + 0.002, 1, 0, 0, 0]
                mujoco.mj_forward(sim.model, sim.data)
                for _ in range(60):
                    sim.step(sim.target)
                self.assertTrue(all(sim.box_placements().values()))
                self.assertGreaterEqual(sim.box_streak, 15)
                self.assertFalse(sim.data.warning.number.any())
                # Being above the box without released support must not pass.
                sim.data.joint(f"{objects[0]}_joint").qpos[2] += 0.2
                mujoco.mj_forward(sim.model, sim.data)
                self.assertFalse(sim.box_placements()[objects[0]])
                sim.reset()
                self.assertFalse(any(sim.box_placements().values()))


if __name__ == "__main__":
    unittest.main()
