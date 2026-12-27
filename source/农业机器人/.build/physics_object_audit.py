import bpy, sys, json, math, re
from pathlib import Path
from collections import defaultdict, Counter
from mathutils import Vector
from bpy import data as B
from statistics import median
base=Path(sys.argv[sys.argv.index('--')+1])
def topo(o):
    me=o.data
    import bmesh
    bm=bmesh.new();bm.from_mesh(me)
    vs=list(bm.verts);seen=set();islands=[]
    for v in vs:
        if v in seen:continue
        seen.add(v);q=[v];n=0
        while q:
            v=q.pop();n+=1
            for e in v.link_edges:
                v2=e.other_vert(v)
                if v2 not in seen:seen.add(v2);q.append(v2)
        islands.append(n)
    info={'object':o.name,'verts':len(vs),'faces':len(bm.faces),'islands':len(islands),'open_boundary_edges':sum(e.is_boundary for e in bm.edges),'nonmanifold_edges':sum(not e.is_manifold for e in bm.edges),'mats':[m.name for m in me.materials if m]}
    bm.free();return info
def segstats(os):
    use=Counter(o.data.as_pointer() for o in os)
    return [len(os),len(use),max(use.values(),default=0)]
def delta(o):
    return o.matrix_world.translation.copy()
def move_test(sc,a,b,c):
    orig=a.location.copy();d=Vector((.02,0,0));layer=bpy.context.view_layer;layer.update()
    pa,pb,pc=map(delta,[a,b,c]);a.location+=d;layer.update()
    res={o.name:round((delta(o)-q).length*1000,4) for o,q in zip([a,b,c],[pa,pb,pc])}
    a.location=orig;layer.update();return res
for path in sorted(base.rglob('*.blend')):
    bpy.ops.wm.open_mainfile(filepath=str(path))
    master=path.name.startswith('LinkAgent')
    sc=B.scenes['01 | Greenhouse'] if master else bpy.context.scene
    bpy.context.window.scene=sc;bpy.context.view_layer.update()
    os=list(sc.objects);phys=Counter()
    for o in B.objects:
        if o.rigid_body:phys['rigid_body']+=1
        if o.rigid_body_constraint:phys['rigid_body_constraint']+=1
        if o.type=='ARMATURE':phys['armatures']+=1
        for m in o.modifiers:
            if m.type in ['SOFT_BODY','CLOTH','COLLISION','ARMATURE']:phys[m.type]+=1
    rec={'file':path.name,'physics':dict(phys),'physics_worlds':sum(s.rigidbody_world is not None for s in B.scenes),'collision_named_objects':sum(bool(re.search(r'collision|collider|^ucx_|physics.?proxy',o.name,re.I)) for o in B.objects),'unit':[sc.unit_settings.system,sc.unit_settings.scale_length]}
    fruits=[o for o in os if o.get('organ')=='berry']
    children=defaultdict(list)
    for o in os:
        if o.parent:children[o.parent.as_pointer()].append(o)
    def kids(o):return children[o.as_pointer()]
    if master or path.name.startswith('LA-017'):
        plants={o for o in os if 'architecture_seed' in o}
        trusses={o for o in os if o.parent in plants and o.name.startswith('Truss ')}
        berries=[o for o in fruits if o.parent in trusses]
        def plmesh(pfx):return [o for o in os if o.parent in plants and o.type=='MESH' and o.name.startswith(pfx)]
        def childmesh(o,pfx):return [c for c in kids(o) if c.type=='MESH' and c.name.startswith(pfx)]
        distals=[c for f in berries for c in childmesh(f,'Pedicel |')]
        calyces=[c for f in berries for c in childmesh(f,'Calyx |')]
        stks=[o for o in os if o.parent in trusses and o.name.startswith('Peduncle |')]
        leaders=plmesh('Leader |');lats=plmesh('Axillary side shoot')
        leaves=plmesh(('Compound leaf','Axillary young leaf'))
        diffs=[];skipped=0
        for f in berries:
            if len(childmesh(f,'Pedicel |'))!=1 or len(childmesh(f,'Calyx |'))!=1 or 'pick_joint_truss_m' not in f:
                skipped+=1;continue
            ped=childmesh(f,'Pedicel |')[0]
            center=sum((v.co for v in list(ped.data.vertices)[:8]),Vector())/8
            point1=ped.matrix_world@center
            point2=f.parent.matrix_world@Vector(f['pick_joint_truss_m'])
            diffs.append((point1-point2).length*1000)
        hero=next(o for o in plants if o.get('architecture_seed')==317)
        exemplar=next(f for f in berries if f.parent.parent==hero and 'T01.03' in f.name)
        idxroot=[o for o in leaves if o.parent==hero][0]
        lead=next(o for o in leaders if o.parent==hero)
        rec['crop']={'plants':len(plants),'trusses':len(trusses),'stalks':segstats(stks),'fruit':segstats(berries),'distal':segstats(distals),'calyx':segstats(calyces),'leader':segstats(leaders),'axillary_stem':segstats(lats),'leaf':segstats(leaves),'truss_has_one_stalk':all(len(childmesh(t,'Peduncle |'))==1 for t in trusses),'sample_leaf_counts':[len(plmesh('Compound leaf')),len(plmesh('Axillary young leaf'))],'attachment_props_and_children_missing':skipped,'unique_ids':len({o.get('organ_id') for o in berries}),'distal_joint_error_max_mm':max(diffs,default=0),'origin_joint_dist_mm':[min(((o.matrix_world.translation-o.parent.matrix_world@Vector(o['pick_joint_truss_m'])).length*1000) for o in berries),max(((o.matrix_world.translation-o.parent.matrix_world@Vector(o['pick_joint_truss_m'])).length*1000) for o in berries)],'fruit_scale_range':[min(f.scale.x for f in berries),max(f.scale.x for f in berries)],'deform_groups':sum(bool(o.vertex_groups) for o in leaders+leaves+lats),'sample_id':exemplar.get('organ_id')}
        rec['motion_berry']=move_test(sc,exemplar,childmesh(exemplar,'Pedicel |')[0],childmesh(exemplar.parent,'Peduncle |')[0])
        rec['motion_stem']=move_test(sc,lead,idxroot,exemplar)
        if not master:
            rec['topology_samples']={k:topo(o) for k,o in {'fruit':exemplar,'distal':childmesh(exemplar,'Pedicel |')[0],'calyx':childmesh(exemplar,'Calyx |')[0],'truss':childmesh(exemplar.parent,'Peduncle |')[0],'leader':lead,'lateral':next(iter(lats)),'leaf':idxroot}.items()}
    if path.name.startswith('Tomato_Fruit') or path.name.startswith('Tomato_Sorting') or master:
        fs=[o for o in fruits if not master or 'station_zone' in o]
        rec['free_fruit']={'objects':segstats(fs),'with_calyx':sum(any('calyx' in c.name.lower() for c in kids(f)) for f in fs),'with_distal':sum(any('pedicel' in c.name.lower() and 'hair' not in c.name.lower() for c in kids(f)) for f in fs),'with_stem_scar':sum(any('healed stem scar' in c.name for c in kids(f)) for f in fs),'nonuniform_scales':sum((max(f.scale)-min(f.scale))>1e-5 for f in fs)}
    print('AUDIT_RECORD '+json.dumps(rec,ensure_ascii=True),flush=True)
