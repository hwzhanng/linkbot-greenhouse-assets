from base import *
from mathutils import Euler
import bmesh

def matlib():
    mats={}
    def brushed(name,base,rough,metal):
        m,b=material('TS | '+name,base,rough,metal)
        tc=node(m,'ShaderNodeTexCoord').outputs['Object']
        scale=node(m,'ShaderNodeVectorMath');scale.operation='MULTIPLY';link(m,tc,scale.inputs[0]);scale.inputs[1].default_value=(12,4200,2600)
        grain=noise(m,scale.outputs[0],1.0,2,.63)
        rr=ramp(m,grain,[(.16,(rough-.075,)*3),(.84,(rough+.085,)*3)])
        link(m,rr,b.inputs['Roughness']);bump(m,b,grain,.16,.000024)
        b.inputs['Anisotropic'].default_value=.38
        return m
    mats['ss']=brushed('304 | satin longitudinal brush',(.59,.60,.58),.32,.91)
    mats['ss2']=brushed('304 | bead-blasted returns',(.41,.435,.423),.43,.84)
    mats['metal']=material('TS | zinc plated fasteners',(.50,.53,.50),.29,.82)[0]
    mats['frame']=organic('TS | deep petrol powder coat',(.035,.091,.083),(.054,.125,.112),750,.38,.00016)
    mats['frame'].node_tree.nodes.get('Principled BSDF').inputs['Metallic'].default_value=.28
    mats['black']=organic('TS | black EPDM',(.015,.019,.018),(.033,.037,.034),950,.78,.00010)
    mats['pad']=organic('TS | inspection silicone, muted jade',(.067,.126,.108),(.088,.149,.130),1400,.74,.00012)
    mats['line']=organic('TS | resilient receiving liner',(.116,.137,.115),(.16,.178,.142),1120,.76,.00014)
    mats['bin']=organic('TS | moulded mineral-green HDPE',(.101,.176,.145),(.132,.211,.178),1000,.54,.00007)
    mats['lug']=organic('TS | returnable crate, oxide teal',(.044,.114,.098),(.072,.158,.132),950,.50,.0001)
    mats['roller']=organic('TS | warm white food-contact acetal',(.57,.574,.478),(.69,.69,.60),1300,.42,.000035)
    for name,col in [('ink',(.035,.048,.044)),('ivory',(.73,.724,.60)),('tomato',(.50,.070,.032)),('amber',(.61,.294,.058)),('leaf',(.247,.385,.122)),('amberlight',(.94,.58,.13))]:
        mats[name]=material('TS | '+name,col,.49)[0]
    mats['lens'],pb=material('TS | diffused inspection lens',(.78,.81,.74),.37);pb.inputs['Emission Color'].default_value=(.93,.95,.88,1);pb.inputs['Emission Strength'].default_value=2.1
    return mats

def rounded_rect(w,d,r,n=8):
    r=min(r,w*.497,d*.497);out=[]
    for cx,cy,start in [(w/2-r,d/2-r,0),(-w/2+r,d/2-r,90),(-w/2+r,-d/2+r,180),(w/2-r,-d/2+r,270)]:
        for j in range(n+1):
            a=math.radians(start+90*j/n);out.append((cx+r*cos(a),cy+r*sin(a)))
    return out
def shell_geo(rings):
    g=Geo();rr=[]
    for w,d,r,z in rings:rr.append([g.pt((x,y,z)) for x,y in rounded_rect(w,d,r)])
    g.face(reversed(rr[0]))
    for a,b in zip(rr,rr[1:]):
        for i in range(len(a)):j=(i+1)%len(a);g.face((a[i],a[j],b[j],b[i]))
    g.face(rr[-1]);return g

def flat(name,pos,w,d,h,rad,mat,c,parent,edge=.001):
    g=shell_geo([(w,d,rad,0),(w,d,rad,h)])
    o=obj(name,g.mesh(name,[mat],False),c,parent,pos)
    if edge:edges(o,edge)
    return o
def edges(o,w,segments=3):
    mod=o.modifiers.new('Formed edge radius','BEVEL');mod.width=w;mod.segments=segments
    no=o.modifiers.new('Weighted face normals','WEIGHTED_NORMAL');no.keep_sharp=True
    return o
def part(name,center,size,mat,c,par,bevel=.002):
    return box(name,center,size,mat,c,bevel,par)
def rod(name,ps,r,mat,c,par,n=20):
    ps=[V(p) for p in ps];origin=ps[0];g=Geo();g.tube([p-origin for p in ps],r,n)
    return obj(name,g.mesh(name,[mat]),c,par,origin)
def turned(name,origin,axis,profile,mat,c,par,n=32):
    g=Geo();z=V(axis).normalized();u=z.cross(V((0,1,0)) if abs(z.y)<.9 else Z).normalized();v=z.cross(u);rings=[]
    for off,r in profile:
        rings.append([g.pt(z*off+r*(u*cos(j*2*pi/n)+v*sin(j*2*pi/n))) for j in range(n)])
    g.face(reversed(rings[0]));g.face(rings[-1])
    for a,b in zip(rings,rings[1:]):
        for i in range(n):k=(i+1)%n;g.face((a[i],a[k],b[k],b[i]))
    me=g.mesh(name,[mat],n>8);o=obj(name,me,c,par,origin)
    me.polygons[0].use_smooth=False;me.polygons[1].use_smooth=False
    return o
def bolt(name,pos,axis,sz,mat,c,par):
    return turned(name,pos,axis,[(0,sz*.94),(.0006,sz),(.0010,sz),(.0013,sz*.73),(.0033,sz*.73),(.0038,sz*.63)],mat,c,par,6)
def bar(name,a,b,width,depth,mat,c,par):
    a,b=V(a),V(b);o=part(name,(a+b)*.5,(width,depth,(b-a).length),mat,c,par,.003);o.rotation_euler=(b-a).to_track_quat('Z','Y').to_euler();return o
def textpart(name,words,pos,size,mat,c,par,rotation=(pi/2,0,0),center=True):
    d=bpy.data.curves.new(name,'FONT');d.body=words;d.size=size;d.align_x='CENTER' if center else 'LEFT';d.align_y='CENTER';d.space_character=1.01
    o=obj(name,d,c,par,pos);d.materials.append(mat);o.rotation_euler=rotation
    return o
def wall_opening(g,span,height,depth,rad,cx,cy,cz,axis):
    # An extruded radiused rectangle crosses both opposed walls in one cut.
    rings=[]
    for dep in [-depth/2,depth/2]:
        ring=[]
        for u,v in rounded_rect(span,height,rad,5):
            p=(cx+u,cy-dep,cz+v) if axis=='Y' else (cx+dep,cy+u,cz+v)
            ring.append(g.pt(p))
        rings.append(ring)
    a,b=rings;g.face(reversed(a));g.face(b)
    for j in range(len(a)):k=(j+1)%len(a);g.face((a[j],a[k],b[k],b[j]))
def molded(name,xyzh,width,depth,height,mat,c,parent,utility=False):
    t=.0045;w=width;d=depth;h=height;r=.024 if utility else .020
    # Continuous radiused base, drafted sides and a thick reverse lip form one moulding.
    rings=[(w-.045,d-.041,r,.001),(w-.042,d-.038,r,.005),(w-.022,d-.021,r,h-.014),(w-.004,d-.004,r+.004,h-.011),(w,d,r+.005,h-.008),(w,d,r+.005,h-.003),(w-.005,d-.005,r+.004,h),(w-.023,d-.023,r,h),(w-.028,d-.028,r-.001,h-.007),(w-.052,d-.047,r-.004,.011),(w-.059,d-.054,r-.006,.006)]
    g=shell_geo(rings);o=obj(name,g.mesh(name,[mat],False),c,parent,xyzh)
    cutters=Geo()
    if utility:
        for side in ['Y','X']:
            length=w if side=='Y' else d
            for i in range(9 if side=='Y' else 5):
                n=9 if side=='Y' else 5;u=(i-(n-1)/2)*(length-.088)/n
                wall_opening(cutters,.028,h*.33,max(w,d)+.08,.008,u if side=='Y' else 0,u if side=='X' else 0,h*.40,side)
            wall_opening(cutters,.113,.027,max(w,d)+.08,.013,0,0,h*.73,side)
    else:
        for i in range(5):
            wall_opening(cutters,.053,.015,d+.05,.007,(i-2)*.087,0,.037,'Y')
        wall_opening(cutters,.076,.021,w+.05,.010,0,0,h-.026,'X')
    tool=obj(name+' machining pattern',cutters.mesh('Temporary die',[],False),c,parent,xyzh)
    m=o.modifiers.new('Handholds and ventilation','BOOLEAN');m.operation='DIFFERENCE';m.solver='EXACT';m.object=tool
    bpy.context.view_layer.objects.active=o;bpy.ops.object.modifier_apply(modifier=m.name)
    bpy.data.objects.remove(tool,do_unlink=True);edges(o,.00095,3)
    return o


