import bpy, math, random, os, sys
from pathlib import Path
from mathutils import Vector, Matrix
from math import sin,cos,pi,sqrt,atan2,exp
D=Path(__file__).resolve().parent
ROOT=D.parent
INPUT=D/'inputs'
S=bpy.context.scene
Z=Vector((0,0,1))
def V(x): return Vector(x)
def rgba(c): return (*c,1)
def collection(name,parent=None):
    c=bpy.data.collections.new(name); (parent or S.collection).children.link(c); return c
def obj(name,data,c,parent=None,pos=None):
    o=bpy.data.objects.new(name,data);c.objects.link(o)
    if parent: o.parent=parent
    if pos is not None: o.location=pos
    if data is None: o.empty_display_size=.035; o.empty_display_type='PLAIN_AXES'
    return o
def material(name,rgb,rough=.55,metal=0):
    m=bpy.data.materials.new(name);m.diffuse_color=rgba(rgb);m.use_nodes=True
    b=next(n for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED')
    b.inputs['Base Color'].default_value=rgba(rgb); b.inputs['Roughness'].default_value=rough;b.inputs['Metallic'].default_value=metal
    return m,b
def node(m,t):return m.node_tree.nodes.new(t)
def link(m,a,b):m.node_tree.links.new(a,b)
def tex(m,path,noncolor=False):
    im=bpy.data.images.load(str(INPUT/path),check_existing=True)
    if noncolor: im.colorspace_settings.name='Non-Color'
    n=node(m,'ShaderNodeTexImage');n.image=im;return n
def ramp(m,socket,points):
    n=node(m,'ShaderNodeValToRGB'); cr=n.color_ramp
    for i,(p,c) in enumerate(points):
        e=cr.elements[i] if i<2 else cr.elements.new(p)
        e.position=p;e.color=rgba(c)
    link(m,socket,n.inputs[0]);return n.outputs[0]
def noise(m,coord,scale,detail=3,rough=.62):
    n=node(m,'ShaderNodeTexNoise');n.inputs['Scale'].default_value=scale;n.inputs['Detail'].default_value=detail;n.inputs['Roughness'].default_value=rough
    if coord is not None:link(m,coord,n.inputs[0])
    return n.outputs['Fac']
def calc(m,op,a,b):
    n=node(m,'ShaderNodeMath');n.operation=op
    for i,x in enumerate([a,b]):
        if isinstance(x,(float,int)):n.inputs[i].default_value=x
        else:link(m,x,n.inputs[i])
    return n.outputs[0]
def bump(m,b,src,strength,dist):
    n=node(m,'ShaderNodeBump');n.inputs['Strength'].default_value=strength;n.inputs['Distance'].default_value=dist;link(m,src,n.inputs['Height']);link(m,n.outputs[0],b.inputs['Normal']);return n
def organic(name,lo,hi,scale=70,rough=.58,dist=.00015):
    m,b=material(name,hi,rough);co=node(m,'ShaderNodeTexCoord').outputs['Object']
    n=noise(m,co,scale,4);link(m,ramp(m,n,[(.18,lo),(.84,hi)]),b.inputs['Base Color'])
    bump(m,b,noise(m,co,scale*10,2),.18,dist);return m
class Geo:
    def __init__(self):self.v=[];self.f=[];self.ids=[];self.uv=[]
    def pt(self,p,uv=(0,0)):
        self.v.append(tuple(p));self.uv.append(uv);return len(self.v)-1
    def face(self,indices,m=0):self.f.append(tuple(indices));self.ids.append(m)
    def mesh(self,name,mats,smooth=True,uv=False):
        me=bpy.data.meshes.new(name);me.from_pydata(self.v,[],self.f);me.update()
        for m in mats:me.materials.append(m)
        if self.f:
            me.polygons.foreach_set('material_index',self.ids)
            if smooth:me.polygons.foreach_set('use_smooth',[True]*len(self.f))
            if uv:
                import numpy as np
                ids=np.empty(len(me.loops),dtype=np.int32);me.loops.foreach_get('vertex_index',ids)
                layer=me.uv_layers.new(name='Blade coordinates')
                layer.data.foreach_set('uv',np.array(self.uv,dtype=np.float32)[ids].ravel())
        return me
    def tube(self,ps,rs,n=8,mat=0,flute=0):
        ps=[V(p) for p in ps];rings=[];frame=None
        for i,p in enumerate(ps):
            tangent=(ps[min(i+1,len(ps)-1)]-ps[max(0,i-1)]).normalized()
            if frame is None:frame=tangent.cross(Z if abs(tangent.z)<.9 else V((1,0,0))).normalized()
            else:frame=(frame-tangent*frame.dot(tangent)).normalized()
            b=tangent.cross(frame).normalized();r=rs[i] if isinstance(rs,(list,tuple)) else rs
            ring=[self.pt(p+r*(1+flute*cos(5*2*pi*j/n))*(cos(2*pi*j/n)*frame+sin(2*pi*j/n)*b)) for j in range(n)]
            if rings:
                for j in range(n):self.face((rings[-1][j],rings[-1][(j+1)%n],ring[(j+1)%n],ring[j]),mat)
            rings.append(ring)
        self.face(reversed(rings[0]),mat);self.face(rings[-1],mat)
    def ball(self,center,radii,mat=0,sections=10,levels=6):
        c=V(center);rings=[]
        for i in range(1,levels):
            t=pi*i/levels
            rings.append([self.pt(c+V((radii[0]*sin(t)*cos(2*pi*j/sections),radii[1]*sin(t)*sin(2*pi*j/sections),radii[2]*cos(t)))) for j in range(sections)])
        top=self.pt(c+Z*radii[2]);bot=self.pt(c-Z*radii[2])
        for j in range(sections):
            k=(j+1)%sections;self.face((top,rings[0][j],rings[0][k]),mat);self.face((bot,rings[-1][k],rings[-1][j]),mat)
            for a,b in zip(rings,rings[1:]):self.face((a[j],b[j],b[k],a[k]),mat)
def bez(a,b,c,d,t):
    return (1-t)**3*a+3*(1-t)**2*t*b+3*(1-t)*t*t*c+t**3*d
def path(a,b,c,d,n=8):return [bez(V(a),V(b),V(c),V(d),i/(n-1)) for i in range(n)]
def lin(a,b,n):return [a+(b-a)*i/(n-1) for i in range(n)]
def point(o,p):o.rotation_euler=(V(p)-o.location).to_track_quat('-Z','Y').to_euler()
def camera(name,pos,target,lens,c,focus=None,stop=5.6):
    cam=bpy.data.cameras.new(name);o=obj(name,cam,c,pos=pos);point(o,target);cam.lens=lens;cam.clip_start=.018;cam.clip_end=150
    if focus is not None:
        cam.dof.use_dof=True;cam.dof.focus_distance=(V(focus)-V(pos)).length;cam.dof.aperture_fstop=stop;cam.dof.aperture_blades=9
    return o
def area(name,pos,target,power,size,color,c,shape='DISK',size_y=1):
    l=bpy.data.lights.new(name,'AREA');l.energy=power;l.shape=shape;l.size=size;l.color=color
    if shape=='RECTANGLE':l.size_y=size_y
    o=obj(name,l,c,pos=pos);point(o,target);return o
def world(strength=.3,environment=False):
    w=bpy.data.worlds.new('Soft daylight');S.world=w;w.use_nodes=True;b=w.node_tree.nodes.get('Background'); b.inputs[0].default_value=(.52,.60,.68,1);b.inputs[1].default_value=strength
    if environment:
        tx=w.node_tree.nodes.new('ShaderNodeTexEnvironment');tx.image=bpy.data.images.load(str(INPUT/'daylight.hdr'),check_existing=True);w.node_tree.links.new(tx.outputs[0],b.inputs[0])
def box(name,center,size,mat,c,bevel=0,parent=None):
    g=Geo();sx,sy,sz=[v/2 for v in size]
    for z in [-sz,sz]:
        for x,y in [(-sx,-sy),(sx,-sy),(sx,sy),(-sx,sy)]:g.pt((x,y,z))
    for f in [(3,2,1,0),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]:g.face(f)
    o=obj(name,g.mesh(name,[mat],False),c,parent,center)
    if bevel:
        b=o.modifiers.new('Rolled edges','BEVEL');b.width=bevel;b.segments=3;o.modifiers.new('Face normals','WEIGHTED_NORMAL')
    return o
def init():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    global S
    S=bpy.context.scene;S.unit_settings.system='METRIC';S.unit_settings.length_unit='METERS'
    S.render.engine='CYCLES';S.cycles.samples=64;S.cycles.use_denoising=True;S.cycles.max_bounces=8;S.cycles.transparent_max_bounces=8;S.cycles.sample_clamp_indirect=4
    setup_gpu();S.render.image_settings.file_format='PNG';S.render.image_settings.color_mode='RGB'
    S.view_settings.view_transform='AgX';S.render.resolution_percentage=100
    bpy.context.preferences.filepaths.save_version=0
def setup_gpu():
    p=bpy.context.preferences.addons['cycles'].preferences
    p.compute_device_type='OPTIX';p.get_devices()
    ok=False
    for d in p.devices:d.use=d.type=='OPTIX';ok=ok or d.use
    S.cycles.device='GPU' if ok else 'CPU'
def render(cam,size,name,samples):
    S.camera=cam;S.render.resolution_x,S.render.resolution_y=size;S.cycles.samples=samples;S.render.filepath=str(name)
    bpy.ops.render.render(write_still=True)
def save(p):
    for s in bpy.data.screens:
        for a in s.areas:
            if a.type=='VIEW_3D':
                a.spaces.active.region_3d.view_perspective='CAMERA';a.spaces.active.overlay.show_overlays=False
                a.spaces.active.shading.color_type='MATERIAL'
    bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(p),compress=True)


