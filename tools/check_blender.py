"""Run with Blender --background --factory-startup --disable-autoexec --python-exit-code 1 -P tools/check_blender.py."""
import json
from pathlib import Path
import bpy

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "source" / "农业机器人"
files = [SRC / "LinkAgent_Tomato_Greenhouse.blend", *sorted((SRC / "assets").glob("*.blend")), SRC / ".build" / "pre-sorting-master.blend"]
assert len(files) == 5
rows = []
for file in files:
    bpy.ops.wm.open_mainfile(filepath=str(file), load_ui=False, use_scripts=False)
    d = bpy.data
    scenes = {s.name: len(s.objects) for s in d.scenes}
    images = [i for i in d.images if i.source in ("FILE", "TILED")]
    missing = [i.name for i in images if not i.packed_file and not Path(bpy.path.abspath(i.filepath, library=i.library)).is_file()]
    libs = [lib.name for lib in d.libraries if not lib.packed_file and not Path(bpy.path.abspath(lib.filepath)).is_file()]
    row = dict(path=file.relative_to(ROOT).as_posix(), scenes=scenes, meshes=len(d.meshes), objects=len(d.objects), file_images=len(images), packed_images=sum(bool(i.packed_file) for i in images), linked_files=len(d.libraries), missing_images=missing, missing_libraries=libs)
    if "01 | Greenhouse" in d.scenes:
        objs = d.scenes["01 | Greenhouse"].objects
        fruits = [o for o in objs if "pick_joint_truss_m" in o]
        row.update(plants=sum("architecture_seed" in o for o in objs), fruit_bodies=len(fruits), distinct_fruit_ids=len({o.get("organ_id") for o in fruits}))
    print("ASSET", json.dumps(row, ensure_ascii=False), flush=True)
    rows.append(row)
assert all(not (r["missing_images"] or r["missing_libraries"]) for r in rows)
assert rows[0]["plants"]==132 and rows[0]["distinct_fruit_ids"]==rows[0]["fruit_bodies"]==2992
print("BLENDER_VERIFIED", bpy.app.version_string)
