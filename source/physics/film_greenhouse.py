"""Film the assembled greenhouse and replay recorded Isaac Lab poses in the same world frame."""
import argparse
import json
import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from isaacsim import SimulationApp
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
OUT = HERE/"results"
FPS = 24
parser = argparse.ArgumentParser()
parser.add_argument("--proofs", type=Path, help="Render framing checks instead of the film.")
args = parser.parse_args()
SIZE = (768, 432) if args.proofs else (1920, 1080)
app = SimulationApp({"headless": True, "renderer": "RayTracedLighting", "multi_gpu": False,
                     "width": SIZE[0], "height": SIZE[1], "hide_ui": True})

import carb
import omni.replicator.core as rep
import omni.usd
from pxr import Gf, UsdGeom, UsdLux


@dataclass
class Shot:
    name: str
    title: str
    detail: str
    duration: float
    start: tuple
    end: tuple
    lens: float
    motion: str = ""
    interval: tuple = (0, 0)


def shots():
    # Eye and look-at points are in metres in the greenhouse coordinate system.
    return [
        Shot("exterior", "番茄温室", "整棚外观  ·  18.1 × 8.8 米", 4.5,
             ((16,-24,11), (0,-1.85,1.35)), ((13.6,-23.5,9.5), (0,-1.85,1.35)), 32),
        Shot("plan", "整棚布局", "移开棚膜观察种植区与分拣区", 3.5,
             ((13.6,-23.5,9.5), (0,-1.85,1.35)), ((12.4,-15.8,13.6),(0,-1.8,1.04)), 32),
        Shot("aisle", "种植区", "中央通道  ·  六行吊蔓番茄", 5,
             ((.19,-7.02,2.40), (.02,.4,1.38)), ((.02,-3.55,1.85), (-.08,1.5,1.33)), 24),
        Shot("irrigation", "根区灌溉", "滴灌支管与椰糠栽培槽", 3,
             ((-.08,-6.15,.68), (-.84,-5.63,.36)), ((-.19,-5.55,.59), (-.85,-5.17,.38)), 39),
        Shot("canopy", "行间采摘区", "果穗与复叶", 3.5,
             ((-.10,-4.70,1.33), (-.86,-4.00,1.20)), ((-.18,-4.38,1.20), (-.86,-3.89,1.05)), 32),
        Shot("leaf", "复叶让位", "慢动作  ·  蓝色探针接触叶片并撤回", 4,
             ((-.33,-3.49,1.21), (-.75,-3.77,1.01)), ((-.37,-3.47,1.17), (-.75,-3.77,1.01)), 46,
             "Leaf", (.29,1.19)),
        Shot("harvest", "果柄与离层", "R03-P04 / T01.03   ·   慢动作", 6,
             ((-.999,-3.653,.861), (-.755,-3.897,.800)), ((-.999,-3.653,.861), (-.755,-3.897,.800)), 39,
             "Fruit", (.92,1.82)),
        Shot("bench", "采后分拣区", "TS-01 分拣工作台", 4,
             ((-2.94,-10.33,1.88), (-1.50,-7.66,1.05)), ((-2.26,-9.99,1.76), (-1.63,-7.73,1.02)), 31),
        Shot("infeed", "来料与滚筒", "从接果盘移向单果检查位", 4,
             ((-2.71,-8.47,1.65), (-2.37,-7.76,1.00)), ((-1.94,-8.43,1.57), (-1.89,-7.76,1.00)), 40),
        Shot("inspection", "单果检查", "TS-F021  ·  10 厘米落果慢动作", 4,
             ((-1.20,-8.35,1.38), (-1.545,-7.815,1.06)), ((-1.23,-8.30,1.35), (-1.545,-7.815,1.052)), 64,
             "Drop", (0,.78)),
        Shot("grading", "成熟度分级", "红熟、转色与绿熟收集筐", 4,
             ((-.68,-8.68,1.88), (-.90,-7.78,1.00)), ((-.45,-8.31,1.80), (-.86,-7.66,1.00)), 43),
        Shot("outro", "从采摘行到分拣台", "温室作业全景", 3.5,
             ((-1.70,-9.93,1.60), (-1.47,-7.70,1.00)), ((-2.94,-10.49,2.25), (-1.10,-6.50,1.18)), 26)
    ]


def vector(v):
    return Gf.Vec3d(*map(float, v))


def smooth(x):
    return x*x*(3-2*x)


class Replay:
    def __init__(self, stage, prefix):
        self.report = json.loads((OUT/"canopy_240hz_cpu_all.json").read_text())
        assert self.report["pass"]
        canopy = np.load(OUT/"canopy_240hz_cpu_all_replay.npz")
        station = np.load(OUT/"inspection_drop_240hz.npz")
        self.crop_time = canopy["steps"]/float(canopy["hz"])
        self.bench_time = np.arange(len(station["poses"]))/float(station["hz"])
        self.ops = {"crop": [], "bench": []}
        self.series = {"crop": [], "bench": []}
        cache = UsdGeom.XformCache()
        def add(group, path, trajectory):
            xf = UsdGeom.Xformable(stage.GetPrimAtPath(path))
            inv_parent = cache.GetParentToWorldTransform(xf.GetPrim()).GetInverse()
            self.ops[group].append((xf.MakeMatrixXform(), inv_parent))
            self.series[group].append(trajectory)
        for role in ("Fruit", "Leaf", "Pedicel", "Truss", "Branch"):
            for i, key in enumerate(canopy[role+"_keys"]):
                add("crop", f"{prefix}/Context/Sim{role}/{key}", canopy[role][:,i])
        for i, name in enumerate(station["paths"]):
            add("bench", f"{prefix}/Station/Fruit/{name}", station["poses"][:,i])
        self.series = {k: np.stack(v, axis=1) for k,v in self.series.items()}
        self.probe = UsdGeom.Sphere.Define(stage, "/World/ContactProbe")
        self.probe.CreateRadiusAttr(.018)
        self.probe.CreateDisplayColorAttr([Gf.Vec3f(.018,.36,.85)])
        self.probe_pos = self.probe.AddTranslateOp()
        self.probe_track = np.array([s["Leaf_probe"] for s in self.report["samples"]])
        self.hero = np.array([s["fruit"][:3] for s in self.report["samples"]])
        self.az_time = self.report["hero_break"]["step"]/self.report["hz"]
        self.last = {}
        # Show the rest of the station at equilibrium until the drop close-up.
        self.place("bench", self.bench_time[-1])
        self.place("crop", 0.)

    def place(self, group, t):
        if self.last.get(group) == t:
            return
        times = self.crop_time if group == "crop" else self.bench_time
        upper = int(np.clip(times.searchsorted(t), 1, len(times)-1))
        lower = upper-1
        u = np.clip((t-times[lower])/(times[upper]-times[lower]),0,1)
        a,b = self.series[group][[lower,upper]]
        loc = a[:,:3]*(1-u) + b[:,:3]*u
        qa,qb = a[:,3:],b[:,3:]
        q = (1-u)*qa + u*np.where((qa*qb).sum(axis=1,keepdims=True)<0,-qb,qb)
        q /= np.linalg.norm(q,axis=1,keepdims=True)
        for (op, inverse), p, rot in zip(self.ops[group],loc,q):
            m = Gf.Matrix4d(1).SetRotate(Gf.Quatd(float(rot[3]),vector(rot[:3])))
            op.Set(m.SetTranslateOnly(vector(p)) * inverse)
        if group == "crop":
            self.probe_pos.Set(vector(self.probe_track[lower]*(1-u)+self.probe_track[upper]*u))
        self.last[group] = t

    def at(self, shot, u):
        t = shot.interval[0]+(shot.interval[1]-shot.interval[0])*u
        visible = shot.motion == "Leaf"
        self.probe.GetVisibilityAttr().Set("inherited" if visible else "invisible")
        if shot.motion in ("Leaf","Fruit"):
            self.place("crop",t)
        if shot.motion == "Drop":
            self.place("bench",t)
        return t


class Captions:
    def __init__(self):
        w,h=SIZE
        font="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
        self.title=ImageFont.truetype(font,round(h*.045))
        self.small=ImageFont.truetype(font,round(h*.0235))
        # A local feathered backing keeps the rest of the sensor frame unobstructed.
        H,W=round(h*.175),round(w*.48)
        y,x=np.mgrid[:H,:W]
        mask=(np.clip(1-(x/W)**2,0,1)*smooth(np.clip(y/(H*.75),0,1))*175).astype(np.uint8)
        self.mask=Image.fromarray(mask)
        self.plate=Image.new("RGB",(W,H),(13,23,26))

    def apply(self, img, shot, t, break_time):
        w,h=img.size
        img.paste(self.plate,(0,h-self.plate.height),self.mask)
        draw=ImageDraw.Draw(img)
        x,y=int(w*.039),int(h*.858)
        detail=shot.detail
        if shot.motion=="Fruit":
            detail += "   ·   "+("已断离" if t>=break_time else "果柄受弯" if t>=1.2 else "连接中")
        draw.text((x,y),shot.title,font=self.title,fill=(255,255,252),stroke_width=1,stroke_fill=(47,49,46))
        draw.text((x,y+int(h*.058)),detail,font=self.small,fill=(248,247,239),stroke_width=1,stroke_fill=(55,56,52))
        return img


def encode(path):
    return subprocess.Popen(["ffmpeg","-nostdin","-y","-loglevel","error","-f","rawvideo","-pixel_format",
        "rgb24","-video_size",f"{SIZE[0]}x{SIZE[1]}","-framerate",str(FPS),"-i","-","-an","-c:v",
        "libx264","-threads","8","-preset","fast","-crf","18","-pix_fmt","yuv420p",
        "-movflags","+faststart",str(path)],stdin=subprocess.PIPE)


def film():
    stage=omni.usd.get_context().get_stage()
    prefix="/World/Greenhouse"
    node=UsdGeom.Xform.Define(stage,prefix)
    node.GetPrim().GetReferences().AddReference(str(HERE/"scenes/greenhouse.usda"))
    # The imported world has no Blender environment. Light the existing greenhouse
    # and extend the ground only outside its authored plot for the aerial shot.
    backdrop=UsdGeom.Cube.Define(stage,"/World/Surround")
    backdrop.CreateSizeAttr(1)
    backdrop.AddTranslateOp().Set((0,0,-.103))
    backdrop.AddScaleOp().Set((400,400,.10))
    backdrop.CreateDisplayColorAttr([Gf.Vec3f(.25,.21,.155)])
    sky=UsdLux.DomeLight.Define(stage,"/World/Daylight")
    sky.CreateIntensityAttr(1600)
    sky.CreateColorAttr(Gf.Vec3f(.87,.935,1.0))
    key=UsdLux.DistantLight.Define(stage,"/World/Sun")
    key.CreateIntensityAttr(900)
    key.CreateAngleAttr(4)
    key.CreateColorAttr(Gf.Vec3f(1,.91,.78))
    key.AddRotateXYZOp().Set((29,-35,-28))
    fill=UsdLux.RectLight.Define(stage,"/World/CropFill")
    fill.AddTranslateOp().Set((0,-1,3.55))
    fill.CreateWidthAttr(4);fill.CreateHeightAttr(14);fill.CreateIntensityAttr(160)
    soft=UsdLux.RectLight.Define(stage,"/World/CameraSoftbox")
    soft_op=soft.AddTransformOp()
    soft.CreateColorAttr(Gf.Vec3f(1.,.955,.885))
    # A broad off-axis fill reveals the shaded undersides of leaves and stems.
    soft.CreateNormalizeAttr(False)
    cam=UsdGeom.Camera.Define(stage,"/World/TourCamera")
    op=cam.AddTransformOp()
    cam.CreateHorizontalApertureAttr(36)
    cam.CreateVerticalApertureAttr(36*SIZE[1]/SIZE[0])
    cam.CreateClippingRangeAttr((.007,250))
    settings=carb.settings.get_settings()
    settings.set("/rtx/post/tonemap/op",4)
    settings.set("/rtx/post/tonemap/enabled",True)
    settings.set("/rtx/post/aa/op",3)
    player=Replay(stage,prefix)
    captions=Captions()
    rep.orchestrator.set_capture_on_play(False)
    product=rep.create.render_product(str(cam.GetPath()),SIZE)
    rgb=rep.AnnotatorRegistry.get_annotator("rgb");rgb.attach([product])
    skins = [UsdGeom.Imageable(p) for p in stage.GetPrimAtPath(prefix+"/Context").GetChildren()
             if p.GetName().startswith(("Roof_membrane_","Roof_hems_","Service_roof___",
                "Service_sidewall_","Side_curtain_","End_wall_film_","Twinwall_door_glazing"))]
    if len(skins)<15: raise RuntimeError("Greenhouse membrane pieces missing")
    cutaway = False
    def render(shot,u,subframes):
        nonlocal cutaway
        if cutaway != (shot.name=="plan"):
            cutaway=shot.name=="plan"
            for skin in skins:
                skin.GetVisibilityAttr().Set("invisible" if cutaway else "inherited")
        t=player.at(shot,u)
        start,end=np.array(shot.start),np.array(shot.end)
        eye,look=start+(end-start)*smooth(u)
        if shot.motion=="Fruit":
            position=np.array([np.interp(t,player.crop_time,player.hero[:,d]) for d in range(3)])
            shift=(position-player.hero[0])*.60
            look=look+shift
            eye=eye+shift*.45
        reach=np.linalg.norm(look-eye)
        forward=(look-eye)/reach
        right=np.cross(forward,[0,0,1]);right/=np.linalg.norm(right)
        light_eye=eye+reach*(.24*right+np.array([0,0,.34]))
        soft_op.Set(Gf.Matrix4d().SetLookAt(vector(light_eye),vector(look),Gf.Vec3d(0,0,1)).GetInverse())
        soft.GetWidthAttr().Set(reach*.95);soft.GetHeightAttr().Set(reach*.7)
        soft.GetIntensityAttr().Set(0 if shot.name in ("exterior","plan") else 3300 if shot.name in ("harvest","irrigation","leaf","canopy") else 1400)
        op.Set(Gf.Matrix4d().SetLookAt(vector(eye),vector(look),Gf.Vec3d(0,0,1)).GetInverse())
        cam.GetFocalLengthAttr().Set(shot.lens)
        rep.orchestrator.step(rt_subframes=subframes,delta_time=0,pause_timeline=True)
        frame=np.asarray(rgb.get_data())
        if frame.shape[:2]!=(SIZE[1],SIZE[0]) or frame[::8,::8,:3].std()<4:
            raise RuntimeError(f"Missing RTX image for {shot.name} {u}")
        img=Image.fromarray(np.ascontiguousarray(frame[:,:,:3]))
        return captions.apply(img,shot,t,player.az_time)
    storyboard=shots()
    for _ in range(35):app.update()
    if args.proofs:
        args.proofs.mkdir(parents=True,exist_ok=True)
        for shot in storyboard:
            for u in (0,.55,1):
                img=render(shot,u,8)
                img.save(args.proofs/f"{shot.name}_{u:.2f}.jpg",quality=92)
            print("Proof",shot.name,flush=True)
    else:
        # Keep per-shot masters temporary. Short dissolves bridge changes in scale;
        # any single pose used in a dissolve still comes from one of its two shots.
        overlap=6
        with tempfile.TemporaryDirectory(prefix="greenhouse-film-",dir=OUT) as tmp:
            movie=Path(tmp)/"tour.mp4"
            encoder=encode(movie)
            held=[]
            try:
                for i,shot in enumerate(storyboard):
                    count=round(shot.duration*FPS)
                    print(f"Filming {shot.name}: {count} frames",flush=True)
                    previous,held=held,[]
                    for j in range(count):
                        im=render(shot,j/(count-1),10 if j==0 else 2)
                        if i and j<overlap:
                            im=Image.blend(previous[j],im,(j+1)/(overlap+1))
                        if j>=count-overlap and i<len(storyboard)-1:
                            held.append(im)
                        else:
                            encoder.stdin.write(im.tobytes())
                encoder.stdin.close()
                if encoder.wait():raise RuntimeError("ffmpeg encode failed")
                # Embed seekable chapters, with each boundary at the midpoint of its dissolve.
                starts=[0]
                for n,part in enumerate(storyboard[:-1]):
                    starts.append(starts[-1]+round(part.duration*FPS)-(overlap if n else overlap//2))
                total=sum(round(part.duration*FPS) for part in storyboard)-(len(storyboard)-1)*overlap
                metadata=Path(tmp)/"chapters.txt"
                with metadata.open("w",encoding="utf-8") as handle:
                    handle.write(";FFMETADATA1\n")
                    for part,start,end in zip(storyboard,starts,starts[1:]+[total]):
                        handle.write(f"[CHAPTER]\nTIMEBASE=1/{FPS}\nSTART={start}\nEND={end}\ntitle={part.title}\n")
                final=Path(tmp)/"chaptered.mp4"
                subprocess.run(["ffmpeg","-hide_banner","-loglevel","error","-y","-i",str(movie),
                    "-i",str(metadata),"-map","0:v","-map_metadata","1","-map_chapters","1",
                    "-c","copy","-movflags","+faststart",str(final)],check=True)
                os.replace(final,OUT/"greenhouse_isaac_sim_tour.mp4")
            finally:
                if encoder.poll() is None:
                    encoder.kill();encoder.wait()
    rgb.detach([product]);product.destroy()


try:
    film()
except Exception:
    import sys, traceback
    traceback.print_exc();sys.stderr.flush();os._exit(1)
app.close()
