"""Open a greenhouse USD in Isaac Sim 6 RTX or render a measured Lab pose."""
import argparse
import json
import time
from pathlib import Path

from isaacsim import SimulationApp

HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--scene", choices=["fruit_library", "sorting", "plant", "greenhouse_pick", "greenhouse_rigid", "greenhouse", "greenhouse_hand"], default="greenhouse")
parser.add_argument("--snapshot", action="store_true")
parser.add_argument("--poses", type=Path, help="Optional recorded Isaac Lab world poses.")
parser.add_argument("--play-steps",type=int,default=0,help="Run this many interactive physics updates and exit.")
parser.add_argument("--soft-plant",action="append",default=[],help="Enable nonlinear contact surfaces for every fruit on this plant.")
parser.add_argument("--soft-all",action="store_true",help="Enable nonlinear surfaces throughout the canopy and station.")
parser.add_argument("--soft-fruit", action="append", default=[], help="Fruit ID with a moving skin during playback. Repeatable.")
args = parser.parse_args()
if (args.soft_fruit or args.soft_all or args.soft_plant) and (args.scene not in ("greenhouse","greenhouse_hand") or args.snapshot or args.poses):
    parser.error("--soft-fruit requires live greenhouse playback.")
app = SimulationApp({"headless": args.snapshot or bool(args.play_steps), "width": 1080, "height": 720, "multi_gpu": False,
                     "renderer": "RayTracedLighting"})

import numpy as np
import omni.usd
import omni.replicator.core as rep
from pxr import Gf, UsdGeom, UsdLux, UsdPhysics, PhysxSchema
from PIL import Image


def show():
    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    live_crop=args.scene in ("greenhouse","greenhouse_hand")
    whole = live_crop or args.scene=="greenhouse_rigid"
    asset = HERE/"scenes"/(args.scene+(".usda" if whole else ".usdc"))
    node = UsdGeom.Xform.Define(stage, "/World/Asset")
    node.GetPrim().GetReferences().AddReference(str(asset))
    active = {}
    if args.soft_fruit or args.soft_plant or args.soft_all:
        from soft_fruit import activate_fruits, FruitSurface, selected_fruits
        ids=selected_fruits(args.soft_fruit,args.soft_plant,args.soft_all)
        if args.scene=="greenhouse_hand":
            from hand_greenhouse import baked_visual_data
            active=baked_visual_data(stage,"/World/Asset",ids)
        else:
            active=activate_fruits(stage,"/World/Asset",ids)
    scene = UsdPhysics.Scene.Define(stage, "/World/Physics")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(9.81)
    physx = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
    physx.CreateSolverTypeAttr("TGS")
    physx.CreateTimeStepsPerSecondAttr(480 if args.scene=="greenhouse_hand" else 240)
    physx.CreateEnableGPUDynamicsAttr(False)
    if args.scene=="greenhouse_hand":
        from hand_greenhouse import configure_contact_capacity
        configure_contact_capacity(scene.GetPrim())

    if args.poses:
        state = json.loads(args.poses.read_text())
        if state["scene"] != args.scene:
            raise ValueError("Pose file and scene must match.")
        for path in state["broken_joints"]:
            UsdPhysics.Joint(stage.GetPrimAtPath(path)).CreateJointEnabledAttr(False)
        local = UsdGeom.XformCache()
        for path, pose in state["world_poses_xyzw"].items():
            xf = UsdGeom.Xformable(stage.GetPrimAtPath(path))
            world_mat = Gf.Matrix4d(1).SetRotate(Gf.Quatd(pose[6], Gf.Vec3d(*pose[3:6])))
            world_mat.SetTranslateOnly(Gf.Vec3d(*pose[:3]))
            parent = local.GetParentToWorldTransform(xf.GetPrim())
            xf.MakeMatrixXform().Set(world_mat*parent.GetInverse())

    if not whole:
        floor = UsdGeom.Cube.Define(stage, "/World/Floor")
        floor.CreateSizeAttr(1)
        floor.AddTranslateOp().Set(Gf.Vec3d(0, 0, -.05))
        floor.AddScaleOp().Set(Gf.Vec3f(24, 32, .1))
        floor.CreateDisplayColorAttr([Gf.Vec3f(.19, .20, .19)])
        UsdPhysics.CollisionAPI.Apply(floor.GetPrim())
    # The source's Blender world shader does not transfer to USD.
    UsdLux.DomeLight.Define(stage, "/World/Sky").CreateIntensityAttr(2200 if whole else 420)
    if whole:
        fill = UsdLux.RectLight.Define(stage, "/World/InspectionFill")
        fill.AddTranslateOp().Set(Gf.Vec3d(0, 0, 3.25))
        fill.CreateWidthAttr(4.0)
        fill.CreateHeightAttr(14.0)
        fill.CreateIntensityAttr(180)
    else:
        light = UsdLux.DistantLight.Define(stage, "/World/Key")
        light.CreateIntensityAttr(1500)
        light.AddRotateXYZOp().Set(Gf.Vec3f(35, -25, -20))
    if whole:
        # Use the source artist's aisle overview for the assembled scene.
        camera = UsdGeom.Camera.Get(stage, "/World/Asset/Context/_01___Aisle_overview/_01___Aisle_overview")
        if not camera:
            raise ValueError("The aisle overview camera is missing from the greenhouse.")
    else:
        if args.scene == "sorting":
            center, offset = (0, 0, .78), (1.35, -3.05, 1.4)
        elif args.scene == "fruit_library":
            center, offset = (0, 0, .05), (0, -1.35, .45)
        elif args.scene == "plant":
            center, offset = (.11, -.04, .56), (.25, -.71, .16)
        else:
            center, offset = (-.75, -3.90, .80), (.49, -.62, .24)
        camera = UsdGeom.Camera.Define(stage, "/World/InspectionView")
        eye, target = Gf.Vec3d(*map(float, np.add(center, offset))), Gf.Vec3d(*center)
        camera.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0, 0, 1)).GetInverse())
        camera.CreateFocalLengthAttr(31)
        camera.CreateClippingRangeAttr((.01, 200))
        camera.CreateHorizontalApertureAttr(36)
    if args.snapshot:
        # Keep playback paused to preserve the recorded state, including broken joints.
        rep.orchestrator.set_capture_on_play(False)
        product = rep.create.render_product(str(camera.GetPath()), (1080, 720))
        rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        rgb.attach([product])
        for _ in range(35):
            app.update()
        deadline = time.monotonic() + 150
        while True:
            rep.orchestrator.step(rt_subframes=8, delta_time=0, pause_timeline=True)
            frame = np.asarray(rgb.get_data())
            if frame.shape[:2] == (720, 1080) and frame[:, :, :3].std() >= 3:
                break
            if time.monotonic() >= deadline:
                raise RuntimeError(f"RTX frame did not become ready. Last shape {frame.shape}.")
            for _ in range(10):
                app.update()
        out = HERE/"results"
        out.mkdir(exist_ok=True)
        tag = "lab_pose" if args.poses else "initial"
        Image.fromarray(frame[:, :, :3]).save(out/(args.scene+"_"+tag+"_rtx.png"))
        rgb.detach([product])
        product.destroy()
    else:
        from omni.kit.viewport.utility import get_active_viewport
        from omni import timeline as timeline_api
        viewport=get_active_viewport()
        if viewport: viewport.camera_path = str(camera.GetPath())
        print(f"Opened {asset.name} in the viewport at {camera.GetPath()}", flush=True)
        if live_crop:
            from canopy_fracture import CanopyFracture,TrussFlexure
            import omni.physics.tensors as tensors
            from omni.physx import get_physx_interface
            from omni.physx.bindings._physx import SimulationEvent
            from pxr import PhysicsSchemaTools
            import carb
            carb.settings.get_settings().set_bool("/physics/disableContactProcessing",False)
            records=json.loads((HERE/"build/canopy_organs.json").read_text())
            values=json.loads((HERE/"build/canopy_physics_values.json").read_text())
            config=json.loads((HERE/"canopy_parameters.json").read_text())
        timeline=timeline_api.get_timeline_interface()
        live=None
        cleared=[]
        nsteps=0
        issue=[]
        def update(dt):
            nonlocal nsteps
            try:
                fracture,flexure=live[:2]
                for name,_,_ in fracture.update(flexure,dt):
                    flexure.release(name);cleared.append(name)
                flexure.integrate(dt)
                if nsteps%12==0:rearm.update()
                nsteps+=1
            except Exception as exc:
                issue.append(exc)
        def native(event):
            if live and event.type==int(SimulationEvent.JOINT_BREAK):
                name=str(PhysicsSchemaTools.decodeSdfPath(*event.payload["jointPath"])).rsplit("/",1)[-1]
                live[0].native_break(name);live[1].release(name)
        if args.play_steps:timeline.play()
        while app.is_running():
            app.update()
            if issue:raise issue[0]
            if live_crop and timeline.is_playing() and live is None:
                sv=tensors.create_simulation_view("torch",stage_id=omni.usd.get_context().get_stage_id(),backend="physx")
                sv.set_subspace_roots("/")
                ctx="/World/Asset/Context"
                views={k:sv.create_rigid_body_view(ctx+"/Sim"+k+"/*") for k in ("Fruit","Truss","Pedicel","Branch","Leaf")}
                fracture=CanopyFracture(stage,ctx,views["Fruit"],views["Truss"],records,values)
                physics_shells=active
                if args.scene=="greenhouse_hand":
                    from hand_greenhouse import shell_paths
                    physics_shells=shell_paths("/World/Asset",(p.rsplit("/",1)[-1] for p in views["Fruit"].prim_paths))
                flexure=TrussFlexure(stage,ctx,views,records,values,config,views["Fruit"].get_transforms().device,physics_shells)
                surface = FruitSurface(sv,active) if active else None
                from crop_recontact import Recontact
                rearm=Recontact(stage,views,records,physics_shells)
                events=get_physx_interface().get_simulation_event_stream_v2().create_subscription_to_pop(native)
                live=(fracture,flexure,sv,events,get_physx_interface().subscribe_physics_step_events(update))
            if live and active and timeline.is_playing():
                surface.update()
            if live and timeline.is_stopped():
                rearm.reset()
                if active: surface.restore()
                live[1].close()
                live=None
                for name in cleared:
                    UsdPhysics.Joint.Get(stage,"/World/Asset/Context/Joints/"+name).GetJointEnabledAttr().Clear()
                cleared.clear()
            if args.play_steps and (nsteps>=args.play_steps or not live_crop):
                print(f"Validated {nsteps} greenhouse physics callbacks in the viewer.",flush=True)
                timeline.stop()
                app.update()
                break
        if live:live[1].close()



try:
    show()
except Exception:
    import os
    import traceback
    traceback.print_exc()
    os._exit(1)
app.close()
