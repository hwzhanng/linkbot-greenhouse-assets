"""Render the clean CAD in an assembly view and a right-hand detail with Blender."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
out = ROOT / "rebuilt"
if "--label-views" in sys.argv:
    from PIL import Image, ImageDraw, ImageFont

    page = Image.new("RGB", (1320, 750), (239, 241, 243))
    draw = ImageDraw.Draw(page)
    font = ImageFont.truetype(
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 22
    )
    for i, (file, title) in enumerate(
        [
            ("assembly", "LKLS73 双臂与 L20_8 双手"),
            ("right_hand", "右手外壳 · 装配参考姿态"),
        ]
    ):
        with Image.open(ROOT / ".work" / (file + ".png")) as raw:
            view = raw.convert("RGBA")
            page.paste(view, (660 * i, 45), view)
        draw.text((30 + 660 * i, 14), title, font=font, fill="#222e36")
    draw.line((660, 18, 660, 724), fill="#cdd3d7", width=1)
    page.save(out / "asset_overview.jpg", quality=92)
    raise SystemExit

import bpy
from mathutils import Vector

(ROOT / ".work").mkdir(exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.wm.usd_import(filepath=str(out / "shells.usdc"), merge_parent_xform=False)
scene = bpy.context.scene
objects = [x for x in scene.objects if x.type == "MESH"]
assert len(objects) == 71


def owner(x):
    while x is not None:
        if "_Link" in x.name or "_hand_" in x.name or x.name == "base_link":
            return x.name
        x = x.parent
    return ""


def mat(label, color):
    m = bpy.data.materials.new(label)
    m.use_nodes = True
    p = m.node_tree.nodes.get("Principled BSDF")
    p.inputs["Base Color"].default_value = (*color, 1)
    p.inputs["Metallic"].default_value = 0.34
    p.inputs["Roughness"].default_value = 0.42
    return m


shell = mat("Equipment shells", (0.47, 0.54, 0.6))
palm = mat("Hand shells", (0.58, 0.67, 0.71))
for obj in objects:
    obj.data.materials.clear()
    obj.data.materials.append(palm if "_hand_" in owner(obj) else shell)
scene.render.engine = "CYCLES"
scene.cycles.samples = 12
scene.cycles.use_denoising = True
scene.render.threads_mode = "FIXED"
scene.render.threads = 12
scene.render.film_transparent = True
scene.render.resolution_x = 660
scene.render.resolution_y = 690
scene.render.resolution_percentage = 100
world = bpy.data.worlds.new("Studio")
scene.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (0.74, 0.78, 0.83, 1)
world.node_tree.nodes["Background"].inputs[1].default_value = 0.9
bpy.ops.object.camera_add()
camera = bpy.context.object
camera.data.type = "ORTHO"
camera.data.clip_start = 0.001
scene.camera = camera


def shot(name, items, direction):
    for o in objects:
        o.hide_render = o not in items
    corners = [o.matrix_world @ Vector(c) for o in items for c in o.bound_box]
    center = Vector(
        [
            (min(p[i] for p in corners) + max(p[i] for p in corners)) / 2
            for i in range(3)
        ]
    )
    direction = Vector(direction).normalized()
    camera.rotation_euler = (-direction).to_track_quat("-Z", "Y").to_euler()
    u = camera.rotation_euler.to_matrix() @ Vector((1, 0, 0))
    v = camera.rotation_euler.to_matrix() @ Vector((0, 1, 0))
    span = lambda a: max(a.dot(p) for p in corners) - min(a.dot(p) for p in corners)
    center += u * (
        (max(u.dot(p) for p in corners) + min(u.dot(p) for p in corners)) / 2
        - u.dot(center)
    )
    center += v * (
        (max(v.dot(p) for p in corners) + min(v.dot(p) for p in corners)) / 2
        - v.dot(center)
    )
    scale = max(span(v), span(u) * 690 / 660) * 1.08
    camera.data.ortho_scale = scale
    camera.location = center + direction * scale * 3
    lamps = []
    for offset, power in [((2, -3, 4), 280), ((-3, 1, 2), 170), ((2, 2, 1), 115)]:
        bpy.ops.object.light_add(type="AREA", location=center + Vector(offset) * scale)
        light = bpy.context.object
        light.data.energy = power * scale**2
        light.data.shape = "DISK"
        light.data.size = scale * 2
        light.rotation_euler = (
            (center - light.location).to_track_quat("-Z", "Y").to_euler()
        )
        lamps.append(light)
    scene.render.filepath = str(ROOT / ".work" / (name + ".png"))
    bpy.ops.render.render(write_still=True)
    for o in lamps:
        bpy.data.objects.remove(o, do_unlink=True)


shot("assembly", objects, (2.5, -0.9, 0.36))
shot(
    "right_hand", [o for o in objects if "right_hand_" in owner(o)], (0.45, -1.0, -0.16)
)

subprocess.run(["python3", __file__, "--label-views"], check=True)
