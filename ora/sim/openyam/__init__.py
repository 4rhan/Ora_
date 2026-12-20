"""MuJoCo model and tabletop scene for Anvil's bimanual OpenYAM."""

from pathlib import Path

from ora.robot.poses import HOME_Q

SCENE_PATH = Path(__file__).with_name("scene.xml")
BOX_SCENE_PATH = Path(__file__).with_name("box_scene.xml")
REPO_ROOT = Path(__file__).resolve().parents[3]
I2RT_SCENE_PATH = REPO_ROOT / "serving/sglang/omni_yam/data/mujoco/yam/yam_box_visual.xml"


def load_model(robot="anvil", *, tabletop_task=False, box_task=False, ycb_objects=None):
    """Load either simulator with the same station home targets and open jaws."""
    import mujoco

    if robot not in ("anvil", "i2rt"):
        raise ValueError(f"unknown robot: {robot}")
    if (box_task or ycb_objects is not None) and robot != "anvil":
        raise ValueError("box and YCB tasks currently use the Anvil scene")
    path = (BOX_SCENE_PATH if box_task else SCENE_PATH) if robot == "anvil" else I2RT_SCENE_PATH
    if ycb_objects is not None:
        from ora.sim.openyam.ycb import load_ycb_model

        model = load_ycb_model(ycb_objects, box=box_task)
    elif robot == "i2rt" and tabletop_task:
        spec = mujoco.MjSpec.from_file(str(path))
        table = spec.body("play_table").first_geom()
        table.contype = table.conaffinity = 1
        # Use the same props as the Anvil scene.
        props = mujoco.MjSpec.from_file(str(SCENE_PATH))
        for name in ("blue_block", "orange_block"):
            source = props.body(name)
            body = spec.worldbody.add_body(name=name, pos=source.pos)
            body.add_freejoint(name=f"{name}_joint")
            geom = source.first_geom()
            body.add_geom(name=geom.name, type=geom.type, size=geom.size, mass=geom.mass, rgba=geom.rgba, group=0)
        model = spec.compile()
        # Populate the added free joints in the original station's home key.
        for name in ("blue_block", "orange_block"):
            offset = model.joint(f"{name}_joint").qposadr[0]
            model.key("home").qpos[offset : offset + 7] = model.qpos0[offset : offset + 7]
    else:
        model = mujoco.MjModel.from_xml_path(str(path))
    rest = HOME_Q
    home = model.key("home")
    for arm, side in enumerate(("left", "right")):
        for index in range(1, 7):
            name = f"{side}_joint_{index}" if robot == "anvil" else f"{side}_joint{index}"
            target = rest[arm * 7 + index - 1]
            home.qpos[model.joint(name).qposadr[0]] = target
            home.ctrl[model.actuator(name).id] = target
        # Match normalized opening, accounting for each gripper's joint convention.
        fingers = (
            ((f"{side}_finger_joint1", 0.05), (f"{side}_finger_joint2", 0.05))
            if robot == "anvil"
            else ((f"{side}_left_finger", 0.0475), (f"{side}_right_finger", -0.0475))
        )
        for name, target in fingers:
            home.qpos[model.joint(name).qposadr[0]] = target
        home.ctrl[model.actuator(f"{side}_gripper").id] = fingers[0][1]
    return model
