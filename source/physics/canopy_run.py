"""Exercise the complete greenhouse in Isaac Lab and record native PhysX states."""
import argparse
from collections import Counter
import json
from pathlib import Path
from importlib.metadata import version
from isaaclab.app import AppLauncher
here=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument("--scene", choices=["greenhouse"],default="greenhouse")
parser.add_argument("--hz",type=int,default=240)
parser.add_argument("--soft-plant",action="append",default=[],help="Enable nonlinear contact surfaces for every fruit on this plant.")
parser.add_argument("--soft-all",action="store_true",help="Enable nonlinear surfaces throughout the canopy and station.")
parser.add_argument("--soft-fruit", action="append", default=[], help="Fruit ID to promote to a spring-supported contact surface before startup; repeatable.")
parser.add_argument("--test",action="store_true")
parser.add_argument("--results-dir",type=Path,default=here/"results")
parser.add_argument("--save-poses",action="store_true")
parser.add_argument("--pick",action="append",help="Exact organ ID. Repeat to select multiple fruits.")
parser.add_argument("--all-fruits",action="store_true",help="After selective picking, load every remaining fruit.")
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(device="cpu")
args=parser.parse_args()
if args.hz<120: parser.error("Use at least 120 Hz for this canopy.")
app=AppLauncher(args).app
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics as P, PhysicsSchemaTools
from omni.physx import get_physx_interface, get_physx_simulation_interface
from omni.physx.bindings._physx import SimulationEvent
from isaaclab.sim import SimulationCfg, SimulationContext
from canopy_fracture import CanopyFracture,TrussFlexure,GpuCropContacts

def simulate():
    records=json.loads((here/"build/canopy_organs.json").read_text())
    values=json.loads((here/"build/canopy_physics_values.json").read_text())
    config=SimulationCfg(dt=1/args.hz,device=args.device,gravity=(0,0,-9.81))
    config.physx.solver_type=1
    config.physx.gpu_max_rigid_contact_count=2**21
    config.physx.gpu_max_rigid_patch_count=2**20
    config.physx.enable_external_forces_every_iteration=True
    sim=SimulationContext(config)
    sim.carb_settings.set_bool("/physics/disableContactProcessing",False)
    stage=sim.stage
    UsdGeom.Xform.Define(stage,"/World/Asset").GetPrim().GetReferences().AddReference(str(here/"scenes/greenhouse.usda"))
    soft_bodies={}
    from soft_fruit import selected_fruits
    detailed_ids = selected_fruits([*(args.pick or []),*args.soft_fruit],args.soft_plant,args.soft_all)
    if detailed_ids:
        from soft_fruit import activate_fruits
        soft_bodies=activate_fruits(stage,"/World/Asset",detailed_ids)
    ctx="/World/Asset/Context"
    picks=sorted(k for k,o in records.items() if o["kind"]=="Fruit")
    by_id={records[k]["id"]:k for k in picks}
    if args.pick:
        unknown=set(args.pick)-by_id.keys()
        if unknown: raise ValueError("Unknown organ ID: "+", ".join(sorted(unknown)))
        selected=[by_id[id_] for id_ in dict.fromkeys(args.pick)]
    else:
        first={}
        # Cycle through the trusses across plants. This samples the range of
        # stages and avoids loading the largest berry on every single vine.
        for n,plant in enumerate(sorted({records[k]["plant"] for k in picks})):
            local=[k for k in picks if records[k]["plant"]==plant]
            first[plant]=local[(n*7+2)%len(local)]
        first["R03-P04"]=by_id["R03-P04/T01.03"]
        selected=sorted(first.values())
    hero=by_id["R03-P04/T01.03"] if by_id["R03-P04/T01.03"] in selected else selected[0]
    # Probe the distal lamina on one compound leaf and the tip of a side shoot
    # using force-servoed spheres. The organs receive contact impulses only.
    probe_keys={}
    for kind in ("Leaf","Branch"):
        candidates=[k for k,o in records.items() if o["kind"]==kind and o["plant"]=="R03-P04" and not o.get("parent")]
        k=max(candidates,key=lambda k:np.linalg.norm(np.array(values[k]["tip_m"])-records[k]["center"]))
        probe_keys[kind]=k
    truss_keys=[k for k,o in records.items() if o["kind"]=="Truss" and o["plant"]=="R06-P22"]
    probe_keys["Truss"]=max(truss_keys,key=lambda k:records[k]["center"][2])
    def probe_motion(kind,k):
        if kind=="Leaf":return np.array([0.,0.,-1.]),.071
        if kind=="Branch":return np.array([1.,0.,0.]),.055
        arm=np.array(values[k]["tip_m"])-records[k]["center"]
        tangent=np.array([-arm[1],arm[0],0])
        return tangent/np.linalg.norm(tangent),.045
    probes={}
    if args.test:
        for kind,k in probe_keys.items():
            x=UsdGeom.Sphere.Define(stage,"/World/Probe"+kind)
            radius=.018 if kind=="Leaf" else .010
            x.CreateRadiusAttr(radius)
            x.CreateDisplayColorAttr([Gf.Vec3f(.05,.55,.95)])
            op=x.AddTranslateOp()
            op.Set(Gf.Vec3d(0,0,-3))
            P.CollisionAPI.Apply(x.GetPrim())
            P.RigidBodyAPI.Apply(x.GetPrim())
            P.MassAPI.Apply(x.GetPrim()).CreateMassAttr(.08)
            probe_api=PhysxSchema.PhysxRigidBodyAPI.Apply(x.GetPrim())
            probe_api.CreateDisableGravityAttr(True)
            probe_api.CreateLockedRotAxisAttr(7)
            PhysxSchema.PhysxContactReportAPI.Apply(x.GetPrim()).CreateThresholdAttr(0)
            target=stage.GetPrimAtPath(ctx+"/Sim"+kind+"/"+k)
            PhysxSchema.PhysxContactReportAPI.Apply(target).CreateThresholdAttr(0)
            probes[kind]=(k,op,radius)
    events=[]
    fracture=None
    flexure=None
    step=-1
    stream=get_physx_interface().get_simulation_event_stream_v2()
    def event(e):
        if e.type==int(SimulationEvent.JOINT_BREAK):
            p=str(PhysicsSchemaTools.decodeSdfPath(*e.payload["jointPath"]))
            name=p.rsplit("/",1)[-1]
            if fracture is not None:fracture.native_break(name)
            if flexure is not None:flexure.release(name)
            events.append({"step":step,"joint":name,"mechanism":"native_force"})
    subscription=stream.create_subscription_to_pop(event)
    peak_contact={kind:0. for kind in probes}
    contact_steps={kind:set() for kind in probes}
    from pxr import Sdf
    probe_ids={PhysicsSchemaTools.sdfPathToInt(Sdf.Path("/World/Probe"+role)) for role in probes}
    def probe_contact(headers,data):
        for h in headers:
            if h.actor0 not in probe_ids and h.actor1 not in probe_ids:continue
            if not h.num_contact_data:continue
            actors={str(PhysicsSchemaTools.intToSdfPath(h.actor0)),str(PhysicsSchemaTools.intToSdfPath(h.actor1))}
            if not .35<=step/args.hz<=.95:continue
            for kind,(target,_,_) in probes.items():
                if actors!={"/World/Probe"+kind,ctx+"/Sim"+kind+"/"+target}:continue
                # Only actual positive normal impulses between this exact pair.
                impulse=sum(np.linalg.norm(np.asarray(data[i].impulse)) for i in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data))
                if impulse>0:
                    contact_steps[kind].add(step)
                    peak_contact[kind]=max(peak_contact[kind],float(impulse)*args.hz)
    contact_subscription=get_physx_simulation_interface().subscribe_contact_report_events(probe_contact) if args.device=="cpu" else None
    print("Starting native PhysX...",flush=True)
    sim.reset()
    simview=sim.physics_sim_view
    if soft_bodies:
        from soft_fruit import FruitSurface
        fruit_surface=FruitSurface(simview,soft_bodies)
    kinds=sorted(set(o["kind"] for o in records.values()))
    views={t:simview.create_rigid_body_view(ctx+"/Sim"+t+"/*") for t in kinds}
    keys={t:[p.rsplit("/",1)[-1] for p in v.prim_paths] for t,v in views.items()}
    index={k:i for t,items in keys.items() for i,k in enumerate(items)}
    assert set(index)==set(records)
    from crop_recontact import Recontact
    recontact=Recontact(stage,views,records,soft_bodies)
    station=simview.create_rigid_body_view("/World/Asset/Station/Fruit/*")
    assert station.count==36
    station_data=json.loads((here/"build/sorting.json").read_text())["bodies"]
    station_stats=json.loads((here/"scenes/mass_properties.json").read_text())["sorting"]
    densities=json.loads((here/"canopy_parameters.json").read_text())["fruit_density_kg_m3"]
    old_density=json.loads((here/"parameters.json").read_text())["density_kg_m3"]
    expected_station={k.replace("-","_"):o["mass_kg"]*densities[station_data[k]["maturity"]]/old_density for k,o in station_stats.items()}
    station_masses=np.array([expected_station[p.split("/")[-1]]-soft_bodies.get(p.split("/")[-1],{}).get("flesh_mass",0.) for p in station.prim_paths])
    station_mass_error=float(np.max(np.abs(station.get_masses().cpu().numpy().ravel()-station_masses)))
    print("Loaded", {t:v.count for t,v in views.items()},flush=True)
    pv={t:simview.create_rigid_body_view("/World/Probe"+t) for t in probes}
    for v in pv.values(): assert v.count==1
    fruit=views["Fruit"]
    device=args.device
    def tensor(x,dtype=torch.float32): return torch.as_tensor(x,dtype=dtype,device=device)
    fracture=CanopyFracture(stage,ctx,views["Fruit"],views["Truss"],records,values)
    cfg=json.loads((here/"canopy_parameters.json").read_text())
    flexure=TrussFlexure(stage,ctx,views,records,values,cfg,args.device,soft_bodies)
    gpu_contacts=None
    if not flexure.cpu:
        flexure.close()
        gpu_contacts=GpuCropContacts(simview,ctx,views,flexure,records,values,
                                     {role:("/World/Probe"+role,k) for role,k in probe_keys.items() if role in probes},soft_bodies)
    for e in events:
        fracture.native_break(e["joint"])
        flexure.release(e["joint"])
    def check_fracture():
        if step%max(1,args.hz//20)==0:recontact.update()
        if gpu_contacts is not None:
            for kind,impulse in gpu_contacts.poll().items():
                if impulse>0 and .35<=step/args.hz<=.95:
                    contact_steps[kind].add(step)
                    peak_contact[kind]=max(peak_contact[kind],impulse*args.hz)
        for name,moment,angle in fracture.update(flexure,1/args.hz):
            flexure.release(name)
            events.append({"step":step,"joint":name,**fracture.failure[name],"moment_Nm":moment,"elastic_swing_rad":angle})
    warmup=2*args.hz
    for n in range(warmup):
        step=n-warmup
        flexure.integrate(1/args.hz)
        sim.step(render=False)
        stream.pump()
        check_fracture()
    print("Full-gravity settling complete. Breaks",len(events),flush=True)
    initial={t:v.get_transforms().cpu().numpy().copy() for t,v in views.items()}
    mass_error=max(float(np.abs(v.get_masses().cpu().numpy().ravel()-[values[k]["mass_kg"]-soft_bodies.get(k,{}).get("flesh_mass",0.) for k in keys[t]]).max()) for t,v in views.items())
    rows=tensor([index[k] for k in selected],torch.int32)
    others=sorted(set(picks)-set(selected))
    f=torch.zeros((fruit.count,3),device=device)
    steps=(int(2.15*args.hz) if args.all_fruits else int(1.85*args.hz)) if args.test else args.hz
    selected_names={"AZ_"+k[2:] for k in selected}
    fg=hero[2:]
    parent_truss=records["P_"+fg]["parent"]
    watch={"Fruit":hero,"Pedicel":"P_"+fg,"Truss":parent_truss,**probe_keys}
    tip_local={t:np.asarray(values[k]["tip_m"])-records[k]["center"] for t,k in probe_keys.items()}
    def tip(p,kind):return Rotation.from_quat(p[3:]).apply(tip_local[kind])+p[:3]
    samples=[]
    rest_tip={}
    trace_keys={t:[k for k in ks if records[k]["plant"]==records[hero]["plant"] or k in watch.values() or k==parent_truss] for t,ks in keys.items()}
    trace_ids={t:tensor([index[k] for k in ks],torch.long) for t,ks in trace_keys.items()}
    trace={t:[] for t in keys}
    frame_steps=[]
    selected_az=["AZ_"+k[2:] for k in selected]
    hero_idx=index[hero]
    torque=torch.zeros_like(f)
    hero_row=tensor([hero_idx],torch.int32)
    open_rest={k:index[k] for k in others}
    departure={}
    release_positions={}
    masses=tensor([[values[k]["mass_kg"]] for k in keys["Fruit"]])
    for step in range(steps):
        t=step/args.hz
        if args.test:
            for kind,(k,op,radius) in probes.items():
                placing=kind not in rest_tip and t>=.30
                if placing:
                    actual=views[kind].get_transforms()[index[k]].cpu().numpy()
                    rest_tip[kind]=tip(actual,kind)
                if kind in rest_tip:
                    axis,stroke=probe_motion(kind,k)
                    progress=np.clip((t-.35)/.25,0,1)-np.clip((t-.70)/.25,0,1)
                    pos=rest_tip[kind]+axis*(-radius-.018+stroke*progress)
                    pose=tensor([list(pos)+[0,0,0,1]])
                    probe_index=tensor([0],torch.int32)
                    if placing:
                        pv[kind].set_transforms(pose,probe_index)
                    velocity=axis*stroke*(
                        (1 if .35<t<.60 else 0)-(1 if .70<t<.95 else 0))/.25
                    force=800*(pose[:,:3]-pv[kind].get_transforms()[:,:3])+16*(tensor(velocity)-pv[kind].get_velocities()[:,:3])
                    pv[kind].apply_forces(force,probe_index,True)
            if .98<=t<1.20:
                f.zero_(); f[rows.long(),0]=.55
                positions=fruit.get_transforms().cpu().numpy()
                for k in selected:flexure.fruit_load(k,positions[index[k]],(.55,0))
                fruit.apply_forces(f,rows,True)
            elif 1.20<=t:
                broken={e["joint"] for e in events}
                f.zero_()
                for j,k in enumerate(selected):
                    if selected_az[j] in broken and index[k] not in departure:
                        departure[index[k]]=t
                        release_positions[index[k]]=fruit.get_transforms()[index[k],:3].clone()
                f[rows.long(),2]=-min(85,(t-1.20)*450)
                # Detach the observed specimen by a pure bending couple; all other
                # selected fruits receive the downward traction ramp.
                if hero_idx not in departure:
                    f[hero_idx]=0.
                    torque[hero_idx,0]=min(.45,(t-1.20)*2.8)
                    fruit.apply_forces_and_torques_at_position(None,torque,None,hero_row,True)
                if departure:
                    idx=tensor(list(departure),torch.long)
                    elapsed=tensor([t-start for start in departure.values()])
                    goal=torch.stack(list(release_positions.values()))
                    goal[:,2]-=(elapsed*.16).clamp(max=.075)
                    velocity=torch.zeros_like(goal)
                    velocity[:,2]=torch.where(elapsed<.075/.16,-.16,0.)
                    f[idx]=masses[idx]*(300*(goal-fruit.get_transforms()[idx,:3])+33*(velocity-fruit.get_velocities()[idx,:3]))
                    f[idx,2]+=masses[idx,0]*9.81
                fruit.apply_forces(f,rows,True)
            if args.all_fruits and t>=1.85 and others:
                for e in events:
                    open_rest.pop("F_"+e["joint"][3:],None)
                if open_rest:
                    remaining=tensor(list(open_rest.values()),torch.int32)
                    f.zero_(); f[remaining.long(),2]=-min(110,(t-1.85)*1100)
                    fruit.apply_forces(f,remaining,True)
        flexure.integrate(1/args.hz)
        sim.step(render=False)
        stream.pump()
        check_fracture()
        if step%max(1,round(args.hz/40))==0 or step==steps-1:
            if soft_bodies:fruit_surface.update()
            states={t:v.get_transforms() for t,v in views.items()}
            if not all(torch.isfinite(p).all().item() for p in states.values()): raise ValueError("Nonfinite organ pose")
            for kind in trace:trace[kind].append(states[kind][trace_ids[kind]].cpu().numpy().copy())
            frame_steps.append(step)
            row={"step":step,"fruit":states["Fruit"][index[hero]].cpu().tolist(),"pedicel":states["Pedicel"][index["P_"+fg]].cpu().tolist(),"truss":states["Truss"][index[parent_truss]].cpu().tolist()}
            for kind in probes:
                pose=states[kind][index[probe_keys[kind]]].cpu().numpy()
                row[kind+"_tip"]=tip(pose,kind).tolist()
                row[kind+"_probe"]=pv[kind].get_transforms()[0,:3].cpu().tolist()
            samples.append(row)
    out=args.results_dir
    out.mkdir(parents=True,exist_ok=True)
    tag=f"canopy_{args.hz}hz_{device.replace(':','')}"
    if args.all_fruits: tag+="_all"
    if args.pick: tag+="_selected"
    if soft_bodies: tag+="_soft"
    def breakset(until):return {e["joint"] for e in events if e["step"]/args.hz<until}
    selective=breakset(1.85)
    all_az={"AZ_"+k[2:] for k in picks}
    before=breakset(1.20)
    report={"versions":{"isaaclab":version("isaaclab"),"isaacsim":version("isaacsim")},"device":device,
            "hz":args.hz,"steps":steps,"warmup_steps":warmup,"plants":len({o["plant"] for o in records.values()}),
            "rearmed_pairs":recontact.restored,"surface_moment_impulse_Nms":flexure.surface_moment_impulse,"runtime_counts":{**{k:v.count for k,v in views.items()},"station_fruit":station.count},
            "max_mass_error_kg":mass_error,"station_max_mass_error_kg":station_mass_error,"target_ids":[records[k]["id"] for k in selected],
            "before_pull_breaks":sorted(before),"selective_target_breaks":len(selective&selected_names),
            "selective_unintended":sorted(selective-selected_names),"total_unique_breaks":len(breakset(999)),
            "missing_all_ids":sorted(all_az-breakset(999)) if args.all_fruits else None,
            "probes":{},"hero":records[hero]["id"],"events":events,"samples":samples}
    for kind in probes:
        base=rest_tip[kind]
        during=[np.linalg.norm(s[kind+"_tip"]-base) for s in samples if .35<=s["step"]/args.hz<.85]
        recovered=[np.linalg.norm(s[kind+"_tip"]-base) for s in samples if .96<=s["step"]/args.hz<1.2]
        report["probes"][kind]={"body":probe_keys[kind],"peak_contact_N":peak_contact[kind],"contact_steps":len(contact_steps[kind]),"peak_tip_travel_m":max(during),"post_release_min_offset_m":min(recovered)}
    def angles(s):
        return (Rotation.from_quat(s["truss"][3:]).inv()*Rotation.from_quat(s["fruit"][3:]))
    base=angles(min(samples,key=lambda s:abs(s["step"]/args.hz-.97)))
    report["pre_break_bend_change_deg"]=max((base.inv()*angles(s)).magnitude()*180/np.pi for s in samples if .98<=s["step"]/args.hz<1.20) if args.test else None
    hero_break=next((e for e in events if e["joint"]=="AZ_"+fg),None)
    report["hero_break"]=hero_break
    if hero_break:
        original=np.array(min(samples,key=lambda x:abs(x["step"]-hero_break["step"]))["fruit"][:3])
        report["hero_withdrawal_m"]=max(np.linalg.norm(np.asarray(x["fruit"][:3])-original) for x in samples if hero_break["step"]<=x["step"]<1.85*args.hz)
    report["break_mechanisms"]=dict(Counter(e["mechanism"] for e in events))
    report["pass"]=bool(args.test and not before and selected_names==selective and
        (not args.all_fruits or breakset(999)==all_az) and max(mass_error,station_mass_error)<1e-5 and report["pre_break_bend_change_deg"]>.2 and hero_break and hero_break["mechanism"]=="bending" and report["hero_withdrawal_m"]>.035 and
        all(r["peak_contact_N"]>.001 and r["peak_tip_travel_m"]>.003 for r in report["probes"].values()))
    if soft_bodies:
        report["soft_surfaces"]={}
        for data,delta in fruit_surface.offsets():
            key=data["rigid_path"].rsplit("/",1)[-1]
            extent=float(np.linalg.norm(delta,axis=1).max())
            report["soft_surfaces"][key]={"maturity":data["maturity"],"moving_patches":len(delta),"max_final_patch_displacement_m":extent}
            if not np.isfinite(delta).all() or extent>.02:raise RuntimeError("Fruit contact surface diverged: "+key)
        print("Soft fruit surfaces",report["soft_surfaces"],flush=True)
    if args.test:
        (out/(tag+".json")).write_text(json.dumps(report,indent=2))
        if args.save_poses:
            np.savez_compressed(out/(tag+"_replay.npz"),steps=frame_steps,hz=args.hz,
                                **{k:np.array(v) for k,v in trace.items()},**{k+"_keys":v for k,v in trace_keys.items()})
        print(json.dumps({k:v for k,v in report.items() if k not in ["target_ids","events","samples","missing_all_ids","before_pull_breaks","selective_unintended"]}),flush=True)
        print("Unintended before pull",len(before),"selective",len(selective-selected_names),flush=True)
        if not report["pass"]:raise RuntimeError("Whole-canopy validation failed; see "+tag)
try:
    simulate()
except Exception:
    import traceback,sys,os
    traceback.print_exc();sys.stderr.flush();os._exit(1)
app.close(skip_cleanup=True)
