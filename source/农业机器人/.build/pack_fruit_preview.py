from pathlib import Path
import bpy, sys
dest=Path(sys.argv[sys.argv.index("--")+1]).resolve()
prefs=bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type="OPTIX"
prefs.get_devices()
for device in prefs.devices:
    device.use=device.type=="OPTIX"
s=bpy.context.scene
s.cycles.device="GPU" if any(d.use for d in prefs.devices) else "CPU"
s.render.filepath=str(dest)
print("Fruit catalogue",s.camera.name,s.render.resolution_x,s.render.resolution_y,flush=True)
bpy.ops.render.render(write_still=True)
