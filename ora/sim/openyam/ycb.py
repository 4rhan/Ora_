"""Textured YCB objects with measured masses and convex collision components."""

import copy
import json
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import numpy as np

ASSET_DIR = Path(__file__).with_name("assets") / "ycb"
OBJECTS = ("mustard_bottle", "tomato_soup_can", "cracker_box", "gelatin_box", "banana", "lemon")
PACK_OBJECTS = ("tomato_soup_can", "gelatin_box", "lemon")


@lru_cache(maxsize=1)
def metadata():
    path = ASSET_DIR / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError("YCB assets missing: run python3 scripts/setup_openyam_ycb.py")
    return json.loads(path.read_text())["objects"]


def load_ycb_model(objects, *, box=False):
    import mujoco

    objects = tuple(objects)
    if not objects or len(objects) > (3 if box else 6) or len(set(objects)) != len(objects):
        raise ValueError("select 1–3 distinct YCB objects for box tasks, or 1–6 for the tabletop")
    if any(name not in OBJECTS for name in objects):
        raise ValueError(f"unknown YCB selection: {objects}")
    info = metadata()
    directory = Path(__file__).parent
    root = ET.parse(directory / "scene.xml").getroot()
    root.attrib["model"] = "Anvil OpenYAM YCB box task" if box else "Anvil OpenYAM YCB tabletop"
    for include in root.findall("include"):
        include.attrib["file"] = str((directory / include.attrib["file"]).resolve())
    world = root.find("worldbody")
    for body in list(world.findall("body")):
        if body.attrib.get("name") in ("blue_block", "orange_block"):
            world.remove(body)
    if box:
        world.append(copy.deepcopy(ET.parse(directory / "box_scene.xml").find("worldbody/body")))
    assets = ET.SubElement(root, "asset")
    table = world.find("geom[@name='table']")
    table_z = float(table.attrib["pos"].split()[2]) + float(table.attrib["size"].split()[2])
    if len(objects) <= 3:
        ys = {1: [0.17], 2: [0.19, -0.19], 3: [0.23, 0.0, -0.23]}[len(objects)]
        positions = [(0.55 if box else 0.58, y) for y in ys]
    else:
        positions = [(x, y) for x in (0.55, 0.76) for y in (0.24, 0.0, -0.24)]
    home = root.find("keyframe/key[@name='home']")
    qpos = home.attrib["qpos"].split()[:16]  # 12 arm joints and four coupled finger joints
    for name, (x, y) in zip(objects, positions, strict=False):
        source = ET.parse(ASSET_DIR / f"{name}.xml").getroot()
        for element in source.find("asset"):
            element = copy.deepcopy(element)
            if "file" in element.attrib:
                element.attrib["file"] = str((ASSET_DIR / element.attrib["file"]).resolve())
            assets.append(element)
        body = copy.deepcopy(source.find("worldbody/body"))
        body.remove(body.find("inertial"))
        z = table_z - info[name]["visual_bounds_m"][0][2] + 0.003
        body.attrib["pos"] = f"{x} {y} {z}"
        volumes = {hull["mesh"]: hull["volume_m3"] for hull in info[name]["collision_hulls"]}
        volume_sum = sum(volumes.values())
        for geom in body.findall("geom"):
            if geom.attrib.get("contype") == "0":
                geom.attrib.update(density="0", group="1")
            else:
                mass = info[name]["mass_kg"] * volumes[geom.attrib["mesh"]] / volume_sum
                geom.attrib.update(mass=str(mass), friction="1 0.01 0.001", condim="4", solref="0.01 1")
        world.append(body)
        qpos.extend(map(str, (x, y, z, 1, 0, 0, 0)))
    home.attrib["qpos"] = " ".join(qpos)
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def box_placements(model, data, objects):
    """Require complete collision footprints, support, release, and low velocity."""
    info = metadata()
    bottom = model.geom("box_bottom")
    centre = bottom.pos[:2]
    half_size = np.array([0.10, 0.14])
    floor_z = bottom.pos[2] + bottom.size[2]
    supports = {model.geom(f"box_{part}").id for part in ("bottom", "front", "back", "left", "right")}
    object_geoms = {
        name: {index for index, body_id in enumerate(model.geom_bodyid) if body_id == model.body(name).id}
        for name in objects
    }
    results = {}
    for name in objects:
        body = data.body(name)
        points = np.array(info[name]["collision_vertices_m"]) @ body.xmat.reshape(3, 3).T + body.xpos
        low, high = points.min(axis=0), points.max(axis=0)
        inside = np.all(low[:2] >= centre - half_size - 0.002) and np.all(high[:2] <= centre + half_size + 0.002)
        above_floor = low[2] >= floor_z - 0.004
        own = object_geoms[name]
        allowed = supports | set().union(*(ids for other, ids in object_geoms.items() if other != name))
        touching = set()
        for contact in data.contact:
            if contact.dist <= 0.001:
                if int(contact.geom1) in own and int(contact.geom2) not in own:
                    touching.add(int(contact.geom2))
                if int(contact.geom2) in own and int(contact.geom1) not in own:
                    touching.add(int(contact.geom1))
        velocity = data.joint(f"{name}_joint").qvel
        slow = np.linalg.norm(velocity[:3]) < 0.03 and np.linalg.norm(velocity[3:]) < 0.5
        results[name] = bool(inside and above_floor and touching & allowed and touching <= allowed and slow)
    return results
