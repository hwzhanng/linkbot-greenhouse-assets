"""Read the four delivered Blender scenes. Run with Blender in background mode."""
from collections import Counter
from pathlib import Path
import hashlib
import json

import bpy
import numpy as np
from mathutils import Vector

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "农业机器人"
OUT = HERE / "build"
OUT.mkdir(exist_ok=True)


def fruit_id(obj):
    return obj.get("organ_id") or obj.get("fruit_id") or obj.name.split(" |")[0]


def extract(key, path):
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False, use_scripts=False)
    scene = bpy.data.scenes["01 | Greenhouse"] if key == "greenhouse_pick" else bpy.context.scene
    bpy.context.window.scene = scene
    bpy.context.view_layer.update()
    assert scene.unit_settings.scale_length == 1 and scene.unit_settings.system == "METRIC"
    objects = list(scene.objects)
    source_fruit = [o for o in objects if o.get("organ") == "berry"]
    counts = Counter()
    inventory = []
    for obj in source_fruit:
        entry = {"id": fruit_id(obj), "world_origin_m": list(obj.matrix_world.translation),
                 "world_matrix": np.array(obj.matrix_world).tolist(), "maturity": obj.get("maturity")}
        if "pick_joint_truss_m" in obj:
            entry["pick_point_world_m"] = list(obj.parent.matrix_world @ Vector(obj["pick_joint_truss_m"]))
            ped = next(c for c in obj.children if c.name.startswith("Pedicel |"))
            center = sum((v.co for v in ped.data.vertices[:8]), Vector()) / 8
            entry["anchor_error_m"] = (ped.matrix_world @ center - Vector(entry["pick_point_world_m"])).length
            counts["attached"] += 1
        else:
            counts["free"] += 1
        inventory.append(entry)
    assert len({e["id"] for e in inventory}) == len(inventory)
    attached = {o for o in source_fruit if "pick_joint_truss_m" in o}
    if key == "greenhouse_pick":
        plant = next(o for o in attached if fruit_id(o) == "R03-P04/T01.03").parent.parent
        objects = list(plant.children_recursive)
    berries = {o for o in objects if o.get("organ") == "berry"}
    dg = bpy.context.evaluated_depsgraph_get()
    arrays, parts, bodies = {}, [], {}
    for obj in sorted(berries, key=fruit_id):
        rec = {"center": list(obj.matrix_world.translation), "maturity": obj.get("maturity")}
        if obj in attached:
            rec["anchor"] = list(obj.parent.matrix_world @ Vector(obj["pick_joint_truss_m"]))
        bodies[fruit_id(obj)] = rec

    for obj in sorted(objects, key=lambda o: o.name):
        if obj.type not in {"MESH", "FONT", "CURVE"} or obj.hide_render:
            continue
        if any("photograph" in c.name.lower() or "catalogue lighting" in c.name.lower()
               or "studio and cameras" in c.name.lower() for c in obj.users_collection):
            continue
        if obj.name.startswith("Sweep"):
            continue
        owner = obj
        while owner and owner not in berries:
            owner = owner.parent
        body = fruit_id(owner) if owner else None
        evaluated = obj.evaluated_get(dg)
        mesh = evaluated.to_mesh()
        try:
            if not mesh or not mesh.polygons:
                continue
            mesh.calc_loop_triangles()
            xyz = np.empty((len(mesh.vertices), 3), dtype='f')
            mesh.vertices.foreach_get('co', xyz.ravel())
            transform = np.asarray(evaluated.matrix_world)
            offset = transform[:3, 3].copy()
            if owner:
                offset -= np.array(bodies[body]["center"])
            xyz = xyz @ transform[:3, :3].T + offset
            tris = np.empty((len(mesh.loop_triangles), 3), dtype='i')
            slots = np.empty(len(tris), dtype='i')
            mesh.loop_triangles.foreach_get('vertices', tris.ravel())
            mesh.loop_triangles.foreach_get('material_index', slots)
            i = str(len(parts))
            arrays[i+"p"] = xyz.astype('f')
            arrays[i+"t"] = tris
            arrays[i+"m"] = slots
            materials = [m.name if m else "" for m in mesh.materials]
            colors = [list(m.diffuse_color[:3]) if m else [.4]*3 for m in mesh.materials]
            parts.append({"name": obj.name, "body": body, "pericarp": obj in berries,
                          "materials": materials, "colors": colors})
        finally:
            evaluated.to_mesh_clear()
    np.savez_compressed(OUT / (key+".npz"), **arrays)
    (OUT / (key+".json")).write_text(json.dumps({"bodies": bodies, "parts": parts}, ensure_ascii=False))
    (OUT / (key+"_fruit.json")).write_text(json.dumps(inventory, ensure_ascii=False))
    return {"file": str(path.relative_to(SOURCE)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "blender": bpy.app.version_string, "scene": scene.name, "unit_m": scene.unit_settings.scale_length,
            "plants": sum("architecture_seed" in o for o in scene.objects),
            "rigid_bodies_in_source": sum(bool(o.rigid_body) for o in scene.objects),
            "fruits": counts, "modelled_fruits": len(bodies), "meshes_exported": len(parts),
            "max_pick_anchor_error_m": max((e.get("anchor_error_m", 0) for e in inventory), default=0)}


paths = {"fruit_library": SOURCE/"assets/Tomato_Fruit_Library.blend",
         "sorting": SOURCE/"assets/Tomato_Sorting_Workstation.blend",
         "plant": SOURCE/"assets/LA-017_Tomato_Plant.blend",
         "greenhouse_pick": SOURCE/"LinkAgent_Tomato_Greenhouse.blend"}
report = {key: extract(key, path) for key, path in paths.items()}
(OUT/"inventory.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
