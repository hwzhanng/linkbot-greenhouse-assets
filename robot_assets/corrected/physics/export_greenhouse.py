"""Export the context surrounding the two active work areas, preserving instancing."""
from pathlib import Path
import json

import bpy
import numpy as np

HERE = Path(__file__).resolve().parent
source = HERE.parent / "农业机器人"
station = "TS-01 | WORKSTATION"
bpy.ops.wm.open_mainfile(filepath=str(source/"assets/Tomato_Sorting_Workstation.blend"), use_scripts=False)
local = np.array(bpy.data.objects[station].matrix_world)
bpy.ops.wm.open_mainfile(filepath=str(source/"LinkAgent_Tomato_Greenhouse.blend"), use_scripts=False)
scene = bpy.data.scenes["01 | Greenhouse"]
bpy.context.window.scene = scene
bpy.context.view_layer.update()
# Preserve the artist's pigment ramps, which the Blender USD exporter bypasses.
ramps = {}
for material in bpy.data.materials:
    if not material.name.startswith("Leaflet "):
        continue
    pigment = next(n for n in material.node_tree.nodes if n.type == "TEX_IMAGE" and "pigment" in n.image.name)
    ramp = next(link.to_node.color_ramp for link in pigment.outputs["Color"].links if link.to_node.type == "VALTORGB")
    ramps[Path(pigment.image.name).stem] = [list(ramp.evaluate(i/255))[:3] for i in range(256)]
(HERE/"build/leaf_pigment_ramps.json").write_text(json.dumps(ramps))
bench = scene.objects[station]
transform = np.array(bench.matrix_world) @ np.linalg.inv(local)
sample = next(o for o in scene.objects if o.get("organ_id") == "R03-P04/T01.03")
plant = sample.parent.parent
# These two subtrees will be referenced from their physics layers.
bpy.data.batch_remove([bench, *bench.children_recursive, plant, *plant.children_recursive])
(HERE/"scenes").mkdir(exist_ok=True)
bpy.ops.wm.usd_export(filepath=str(HERE/"scenes/greenhouse_background.usdc"), use_instancing=True,
                      root_prim_path="/Context", export_materials=True, export_custom_properties=True,
                      convert_world_material=False, export_animation=False, export_hair=False)
(HERE/"build/station_placement.json").write_text(json.dumps(transform.tolist()))
