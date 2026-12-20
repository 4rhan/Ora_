"""Fetch the pinned, textured YCB subset and record its collision geometry."""

import argparse
import hashlib
import json
import struct
import time
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REVISION = "9e8c6488a2ff673d9aa48a91492fb89423c1b106"
BASE = f"https://raw.githubusercontent.com/elpis-lab/YCB_Dataset/{REVISION}"
OBJECTS = ("mustard_bottle", "tomato_soup_can", "cracker_box", "gelatin_box", "banana", "lemon")
DESTINATION = Path(__file__).resolve().parents[1] / "ora/sim/openyam/assets/ycb"


def fetch(source, target):
    if target.is_file():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            with urllib.request.urlopen(f"{BASE}/{source}", timeout=60) as response:
                payload = response.read()
            temporary = target.with_suffix(target.suffix + ".download")
            temporary.write_bytes(payload)
            temporary.replace(target)
            return
        except (OSError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(1 + attempt)


def stl_geometry(path):
    payload = path.read_bytes()
    count = struct.unpack_from("<I", payload, 80)[0]
    if len(payload) != 84 + count * 50:
        raise ValueError(f"Expected binary STL: {path}")
    points, signed_volume = set(), 0.0
    for index in range(count):
        values = struct.unpack_from("<12fH", payload, 84 + index * 50)
        a, b, c = values[3:6], values[6:9], values[9:12]
        points.update((a, b, c))
        cross = (b[1] * c[2] - b[2] * c[1], b[2] * c[0] - b[0] * c[2], b[0] * c[1] - b[1] * c[0])
        signed_volume += sum(x * y for x, y in zip(a, cross, strict=True)) / 6
    return sorted(points), abs(signed_volume)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--objects", nargs="+", choices=OBJECTS, default=list(OBJECTS))
    args = parser.parse_args()
    fetch("LICENSE", DESTINATION / "LICENSE.elpis")
    fetch("scripts/ycb_mass.json", DESTINATION / "masses.json")
    models = {}
    for name in args.objects:
        fetch(f"ycb/{name}.xml", DESTINATION / f"{name}.xml")
        models[name] = ET.parse(DESTINATION / f"{name}.xml").getroot()
    files = sorted({
        element.attrib["file"] for model in models.values() for element in model.iter() if "file" in element.attrib
    })
    files += [f"{name}/textured.mtl" for name in args.objects]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda file: fetch(f"ycb/{file}", DESTINATION / file), files))
    manifest_path = DESTINATION / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"objects": {}}
    manifest.update(source="https://github.com/elpis-lab/YCB_Dataset", revision=REVISION)
    masses = json.loads((DESTINATION / "masses.json").read_text())
    for name, model in models.items():
        hulls, vertices = [], []
        for mesh in model.findall("asset/mesh"):
            if "collision" in mesh.attrib["name"]:
                points, volume = stl_geometry(DESTINATION / mesh.attrib["file"])
                hulls.append({"mesh": mesh.attrib["name"], "volume_m3": volume})
                vertices.extend(points)
        visual_vertices = []
        for line in (DESTINATION / name / "textured.obj").read_text().splitlines():
            if line.startswith("v "):
                visual_vertices.append([float(value) for value in line.split()[1:4]])
        bounds = [[min(point[i] for point in visual_vertices) for i in range(3)],
                  [max(point[i] for point in visual_vertices) for i in range(3)]]
        manifest["objects"][name] = {
            "mass_kg": masses[name], "visual_bounds_m": bounds,
            "collision_hulls": hulls, "collision_vertices_m": sorted(set(vertices)),
        }
        print(f"{name}: {masses[name]:.3f} kg, {len(hulls)} collision hulls", flush=True)
    manifest["sha256"] = {
        str(path.relative_to(DESTINATION)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(DESTINATION.rglob("*"))
        if path.is_file() and path.name not in ("manifest.json", "README.md") and not path.name.endswith(".download")
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
