"""Build the two small SimpleRUA scenes in a fresh directory. See docs/evaluation.md."""

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import open3d as o3d

TASKS = ("oi_0636", "oi_0777")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def credits(path, rows, key, selected):
    if not selected <= {r[key] for r in rows}:
        raise ValueError(f"Missing credits in {path.name}")
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(r for r in rows if r[key] in selected)


def visual(src, dst, *, textured):
    # SAPIEN loads ordinary glTF buffers. Avoid Draco and quantized vertex extensions.
    with tempfile.TemporaryDirectory() as tmp:
        if textured:
            small = Path(tmp) / "small.glb"
            subprocess.run(["gltf-transform", "resize", src, small, "--width", "256",
                            "--height", "256"], check=True)
            src = small
        subprocess.run(["gltfpack", "-i", src, "-o", dst, "-noq", "-sp", "-si",
                        "0.40" if textured else "0.55", "-se", "0.003"], check=True)


def pack_panda(root, dest):
    dest.mkdir()
    for ext in ("urdf", "srdf"):
        shutil.copyfile(root / f"panda_v3.{ext}", dest / f"panda_v3.{ext}")
    meshes = {m.attrib["filename"] for m in ET.parse(root / "panda_v3.urdf").iter("mesh")}
    for name in sorted(meshes):
        src, dst = root / name, dest / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.name == "d415.stl":
            # The wrist camera has its own primitive collision shape in the URDF.
            m = o3d.io.read_triangle_mesh(str(src))
            m.remove_duplicated_vertices().remove_degenerate_triangles()
            m = m.simplify_vertex_clustering(.001).simplify_quadric_decimation(2200)
            m.compute_vertex_normals()
            if len(m.triangles) == 0 or not o3d.io.write_triangle_mesh(str(dst), m):
                raise ValueError(f"Failed to simplify {src}")
        elif dst.suffix == ".glb" and "visual" in dst.parts:
            visual(src, dst, textured=False)
        else:
            shutil.copyfile(src, dst)


def pack_scenes(root, out, tasks):
    lib = root / "asset_library"
    index = {r["asset_id"]: r for r in read_csv(root / "metadata/asset_index.csv")}
    ids, tables = set(), set()
    for task in TASKS:
        (tasks / task).mkdir(parents=True)
        for filename in ("messy.json", "tidy.json"):
            src = root / "organize_it_dataset" / task / filename
            data = json.loads(src.read_text())
            ids.update(item["asset_id"] for item in data["items"])
            tables.add(data["table_texture"])
            shutil.copyfile(src, tasks / task / filename)

    for name in sorted(tables):
        src, dst = root / "assets/textures/table" / name, out / "tables" / name
        dst.mkdir(parents=True)
        shutil.copyfile(src / "meta.json", dst / "meta.json")
        for layer, size in (("albedo", 512), ("normal", 256), ("roughness", 256)):
            filename = layer + ".jpg"
            subprocess.run(["convert", src / filename, "-resize", f"{size}x{size}>", "-strip",
                            "-sampling-factor", "4:4:4", "-quality", "90", dst / filename], check=True)

    objects = {}
    for key in sorted(ids):
        row = index[key]
        meta = json.loads((lib / row["asset_json"]).read_text())
        geo = meta["geometry"]
        if (geo.get("collision_shape") not in (None, "compound_convex")
                or "com_height_frac" in meta["physics"] or not row["visual_mesh"].endswith(".glb")):
            raise ValueError(f"Unsupported geometry or physics for {key}")
        folder = out / "objects" / Path(row["asset_json"]).parent.name
        folder.mkdir(parents=True)
        mesh = folder / "visual.glb"
        visual(lib / row["visual_mesh"], mesh, textured=True)
        collision = lib / row["collision_mesh"]
        shape = folder / ("collision" + collision.suffix)
        shutil.copyfile(collision, shape)
        objects[key] = dict(visual=mesh.relative_to(out).as_posix(), collision=shape.relative_to(out).as_posix(),
                            scale=geo["scale"], stable_rotation=geo["stable_rotation"], physics=meta["physics"])
    (out / "objects.json").write_text(json.dumps(objects, indent=2) + "\n")
    credits(out / "asset_licenses.csv", read_csv(root / "asset_licenses.csv"), "asset_id", ids)
    credits(out / "table_textures.csv", read_csv(root / "metadata/table_textures.csv"), "texture_id", tables)
    for name in ("LICENSE", "NOTICES.md"):
        shutil.copyfile(root / name, out / ("ORGANIZEIT_" + name))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("panda", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir()
    assets = args.out / "assets"
    assets.mkdir()
    pack_scenes(args.dataset, assets, args.out / "tasks")
    pack_panda(args.panda, assets / "panda")
    shutil.copyfile(args.panda.parents[3] / "mani_skill-3.0.0b20.dist-info/LICENSE", assets / "MANISKILL_LICENSE")
    with (assets / "SHA256SUMS").open("x") as f:
        for p in sorted(args.out.rglob("*")):
            if p.is_file() and p.name != "SHA256SUMS":
                print(hashlib.sha256(p.read_bytes()).hexdigest(), " " + p.relative_to(args.out).as_posix(), file=f)
