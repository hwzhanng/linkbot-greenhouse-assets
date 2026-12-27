import bpy, sys
from pathlib import Path
root=Path(sys.argv[sys.argv.index("--")+1]).resolve()
projects=sorted(root.rglob("*.blend"))
assert len(projects)==4
for path in projects:
    bpy.ops.wm.open_mainfile(filepath=str(path))
    assert not len(bpy.data.libraries),path
    for im in bpy.data.images:
        if im.source in {"FILE","TILED","SEQUENCE","MOVIE"}:
            assert len(im.packed_files)>0,(path,im.name,im.filepath)
    assert all(s.camera is not None for s in bpy.data.scenes),path
    if path.name.startswith("LinkAgent_"):
        assert len(bpy.data.scenes)==5
        assert "05 | Harvest and sorting" in bpy.data.scenes
    print("OK",path.name,len(bpy.data.scenes),"scene(s)",flush=True)
