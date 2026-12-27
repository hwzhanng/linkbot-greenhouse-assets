"""Render isolated mechanisms from time-stamped whole-greenhouse PhysX tensors."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile
from isaacsim import SimulationApp
import numpy as np
here=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument("report",type=Path)
args=parser.parse_args()
report=json.loads(args.report.read_text())
data=np.load(args.report.with_name(args.report.stem+"_replay.npz"))
records=json.loads((here/"build/canopy_organs.json").read_text())
vals=json.loads((here/"build/canopy_physics_values.json").read_text())
app=SimulationApp({"headless":True,"multi_gpu":False,"renderer":"RayTracedLighting","width":1000,"height":600})
import omni.usd
import omni.replicator.core as rep
from pxr import Gf, Usd, UsdGeom, UsdLux, UsdShade
from PIL import Image,ImageDraw,ImageFont

def run():
    stage=omni.usd.get_context().get_stage()
    asset=UsdGeom.Xform.Define(stage,"/World/Asset")
    asset.GetPrim().GetReferences().AddReference(str(here/"scenes/greenhouse.usda"))
    ctx=stage.GetPrimAtPath("/World/Asset/Context")
    for p in ctx.GetChildren():
        if not(p.GetName().startswith("Sim") or p.GetName()=="_materials"):p.SetActive(False)
    stage.GetPrimAtPath("/World/Asset/Station").SetActive(False)
    hero=next(k for k,o in records.items() if o.get("id")==report["hero"] and o["kind"]=="Fruit")
    ped="P_"+hero[2:]
    truss=records[ped]["parent"]
    leaf=report["probes"]["Leaf"]["body"];branch=report["probes"]["Branch"]["body"]
    probed_truss=report["probes"]["Truss"]["body"]
    show={hero,ped,truss,leaf,branch,probed_truss}
    xforms={}
    for kind in ("Fruit","Leaf","Branch","Truss","Pedicel"):
        group=stage.GetPrimAtPath(ctx.GetPath().AppendChild("Sim"+kind))
        group_xf=UsdGeom.Imageable(group)
        group_xf.MakeInvisible()
        # Pull only inspected render meshes from this layer into the replay.
        # Internal references carry the composed material bindings.
        for k in data[kind+"_keys"]:
            if k not in show: continue
            original=group.GetPath().AppendChild(str(k))
            holder=UsdGeom.Xform.Define(stage,"/World/Detail/"+str(k))
            holder.GetPrim().GetReferences().AddInternalReference(original)
            holder.MakeVisible()
            for source in Usd.PrimRange(stage.GetPrimAtPath(original)):
                if not (source.IsA(UsdGeom.Mesh) or source.IsA(UsdGeom.Subset)):continue
                material,_=UsdShade.MaterialBindingAPI(source).ComputeBoundMaterial()
                if material:
                    destination=stage.GetPrimAtPath(source.GetPath().ReplacePrefix(original,holder.GetPath()))
                    UsdShade.MaterialBindingAPI.Apply(destination).Bind(material)
            # Guide-purpose colliders have no role in the rendered replay.
            xforms[str(k)]=(holder.MakeMatrixXform(),kind,list(data[kind+"_keys"]).index(k))
    for k in ["Leaf","Branch","Truss"]:
        sphere=UsdGeom.Sphere.Define(stage,"/World/P"+k)
        sphere.CreateRadiusAttr(.018 if k=="Leaf" else .010)
        sphere.CreateDisplayColorAttr([Gf.Vec3f(.03,.38,.85)])
        xforms[k]=sphere.AddTranslateOp()
    sky=UsdLux.DomeLight.Define(stage,"/World/Sky")
    sky.CreateIntensityAttr(900)
    sky.CreateColorAttr(Gf.Vec3f(.82,.87,.94))
    key=UsdLux.DistantLight.Define(stage,"/World/Key")
    key.CreateIntensityAttr(1650)
    key.AddRotateXYZOp().Set(Gf.Vec3f(30,-25,-20))
    panels=[
        ("Pedicel",np.asarray(records[hero]["center"])+[0,0,-.02],[.23,-.36,.11],"目标果与离层"),
        ("Leaf",(np.array(records[leaf]["center"])+np.array(vals[leaf]["tip_m"]))/2,[.30,-.48,.30],"复叶碰撞让位"),
        ("Branch",(np.array(records[branch]["center"])+np.array(vals[branch]["tip_m"]))/2,[.12,-.21,.09],"侧枝碰撞让位"),
        ("Truss",(np.array(records[probed_truss]["center"])+np.array(vals[probed_truss]["tip_m"]))/2,[.27,-.36,.19],"果穗枝侧摆")]
    offsets={"Leaf":np.array([4.,0.,0.]),"Branch":np.array([8.,0.,0.]),"Pedicel":np.zeros(3),"Truss":np.array([12.,0.,0.])}
    annotators=[]
    cameras={}
    for name,center,offset,label in panels:
        center=center+offsets[name]
        camera=UsdGeom.Camera.Define(stage,"/World/Cam"+name)
        camera.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*(center+offset)),Gf.Vec3d(*center),Gf.Vec3d(0,0,1)).GetInverse())
        cameras[name]=Gf.Matrix4d().SetLookAt(Gf.Vec3d(*(center+offset)),Gf.Vec3d(*center),Gf.Vec3d(0,0,1))
        camera.CreateClippingRangeAttr((.015,1.5))
        camera.CreateFocalLengthAttr(38)
        camera.CreateHorizontalApertureAttr(36)
        product=rep.create.render_product(str(camera.GetPath()),(480,400))
        rgb=rep.AnnotatorRegistry.get_annotator("rgb")
        rgb.attach([product])
        annotators.append((rgb,product))
    rep.orchestrator.set_capture_on_play(False)
    fontbase="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    font=ImageFont.truetype(fontbase,23)
    small=ImageFont.truetype(fontbase,17)
    held={}
    for k in ("Fruit","Pedicel","Truss","Leaf","Branch"):
        for name in data[k+"_keys"]:
            if name in show:held[str(name)]=data[k][:,list(data[k+"_keys"]).index(name)]
    break_step=next(e["step"] for e in report["events"] if e["joint"]=="AZ_"+hero[2:])
    out=here/"results"
    target=out/"greenhouse_harvest_replay.mp4"
    frames=[]
    with tempfile.TemporaryDirectory(prefix="greenhouse-replay-") as tmp:
        outfile=Path(tmp)/"movie.mp4"
        encoder=subprocess.Popen(["ffmpeg","-hide_banner","-loglevel","error","-f","rawvideo","-pixel_format","rgb24",
                       "-video_size","960x932","-framerate","12","-i","-","-c:v","libx264","-preset","fast",
                       "-pix_fmt","yuv420p","-movflags","+faststart",str(outfile)],stdin=subprocess.PIPE)
        for i,sample in enumerate(report["samples"]):
            if sample["step"]/report["hz"]>1.84:break
            for name,poses in held.items():
                pose=poses[i].tolist()
                mat=Gf.Matrix4d(1).SetRotate(Gf.Quatd(pose[6],Gf.Vec3d(*pose[3:6])))
                shift=offsets["Truss"] if name==probed_truss else (offsets[xforms[name][1]] if xforms[name][1] in ("Leaf","Branch") else offsets["Pedicel"])
                mat.SetTranslateOnly(Gf.Vec3d(*(pose[:3]+shift)))
                xforms[name][0].Set(mat)
            for role in ("Leaf","Branch","Truss"):xforms[role].Set(Gf.Vec3d(*(sample[role+"_probe"]+offsets[role])))
            if not i:
                for _ in range(45):app.update()
            rep.orchestrator.step(rt_subframes=3,delta_time=0,pause_timeline=True)
            canvas=Image.new("RGB",(960,932),(23,32,37))
            draw=ImageDraw.Draw(canvas)
            for j,(rgb,product) in enumerate(annotators):
                frame=np.asarray(rgb.get_data())
                if frame.shape[:2]!=(400,480) or frame[:,:,:3].std()<3:raise RuntimeError("Empty RTX panel")
                canvas.paste(Image.fromarray(frame[:,:,:3]),(480*(j%2),440*(j//2)+40))
                draw.text((480*(j%2)+14,440*(j//2)+3),panels[j][3],font=font,fill="white")
            pc=cameras["Pedicel"].Transform(Gf.Vec3d(*sample["fruit"][:3]))
            if pc[2]<0:
                px=240+480*38/36*pc[0]/(-pc[2])
                py=240-480*38/36*pc[1]/(-pc[2])
                if 8<px<460 and 50<py<418:
                    draw.ellipse((px-5,py-5,px+5,py+5),outline="white",width=2)
                    draw.line([(px+5,py-5),(px+22,py-20)],fill="white",width=2)
            t=sample["step"]/report["hz"]
            state="已断离" if sample["step"]>=break_step else ("侧向加载" if t>=.98 else "连接中")
            draw.text((12,890),f'Isaac Lab · {report["hero"]} · {report["hz"]} Hz    仿真时间 {t:.3f} s    果柄{state}    白圈为目标果 · 蓝球为接触探针 · 0.3 倍速',font=small,fill="white")
            encoder.stdin.write(canvas.tobytes())
            if abs(t-.60)<.012 or abs(t-1.725)<.012:frames.append(canvas.copy())
        encoder.stdin.close()
        if encoder.wait()!=0:raise RuntimeError("ffmpeg failed")
        target.write_bytes(outfile.read_bytes())
        if frames:frames[-1].save(out/"greenhouse_harvest_frame.png")
    for rgb,product in annotators:rgb.detach([product]);product.destroy()
try:
    run()
except Exception:
    import traceback,os,sys
    traceback.print_exc();sys.stderr.flush();os._exit(1)
app.close()
