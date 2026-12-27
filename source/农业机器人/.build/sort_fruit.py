from sort_parts import *
from mathutils import noise as mnoise
import numpy as np

class HarvestLot:
    def __init__(self):
        self.rng=random.Random(62735);self.serial=0;self.clearances=[];self.blemishes={};self.cache={}
        with bpy.data.libraries.load(str(ROOT/'assets'/'Tomato_Fruit_Library.blend'),link=False) as (a,b):
            b.collections=[s for s in a.collections if s.startswith('LA-F')]
        self.sources=b.collections
        self.forms={next(o for o in c.objects if o.get('organ')=='berry')['maturity']:next(o for o in c.objects if o.get('organ')=='berry') for c in self.sources}
        self.originals=[o for c in self.sources for o in c.objects]
    def xyz(self,me):
        if me not in self.cache:
            a=np.empty(len(me.vertices)*3,dtype=np.float32);me.vertices.foreach_get('co',a);self.cache[me]=a.reshape((-1,3))
        return self.cache[me]
    def mark(self,fruit,kind):
        me=fruit.data.copy();fruit.data=me;ma=me.materials[0]
        key=(ma.name,kind)
        if key not in self.blemishes:
            m=ma.copy();m.name='TS | '+kind+' | '+ma.name
            b=next(n for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED')
            old=b.inputs['Base Color'].links[0].from_socket
            vc=node(m,'ShaderNodeVertexColor');vc.layer_name='Skin state'
            fac=vc.outputs['Color'];co=node(m,'ShaderNodeTexCoord').outputs['Generated'];pat=noise(m,co,111,3)
            if kind=='cork streak':
                fac=calc(m,'MULTIPLY',fac,ramp(m,pat,[(.35,(.17,)*3),(.65,(1,)*3)]))
                tint=(.27,.16,.059)
            else:tint=(.123,.042,.020)
            mix=node(m,'ShaderNodeMixRGB');link(m,fac,mix.inputs[0]);link(m,old,mix.inputs[1]);mix.inputs[2].default_value=rgba(tint);link(m,mix.outputs[0],b.inputs['Base Color'])
            self.blemishes[key]=m
        attr=me.color_attributes.new(name='Skin state',type='FLOAT_COLOR',domain='POINT')
        a=self.xyz(me);ang=np.arctan2(a[:,1],a[:,0]);t=np.arctan2(np.sin(ang+1.22),np.cos(ang+1.22));z=a[:,2]
        if kind=='cork streak':rr=(t/.48)**2+((z-.28-.20*t-.04*np.sin(16*t))/.037)**2
        else:rr=(t/.32)**2+((z-.32-.15*t)/.19)**2
        w=(np.clip(1-rr,0,1)**.73)*(.83 if kind=='cork streak' else .73)
        cols=np.ones((len(w),4),dtype='float32');cols[:,:3]=w[:,None];attr.data.foreach_set('color',cols.ravel());me.materials[0]=self.blemishes[key]
    def select(self,stage):
        r=self.rng;source=self.forms[stage]
        radius=float(source.scale.x)*r.uniform(.80,1.07)
        if stage=='Immature':radius*=r.uniform(1.22,1.5)
        scale=(radius*r.uniform(.94,1.04),radius*r.uniform(.94,1.03),radius*r.uniform(.91,1.06))
        stem=r.random()>.35
        rot=Euler((r.uniform(-.89,.89) if stem else r.uniform(-1.65,1.65),r.uniform(-.67,.67),r.uniform(-pi,pi)))
        return source,scale,rot,stem
    def transformed(self,form):
        source,scale,rot,stem=form
        basis=np.array(rot.to_matrix(),dtype=float)@np.diag(scale)
        data=self.xyz(source.data)@basis.T
        footprint=np.max(np.linalg.norm(data[:,:2],axis=1))
        return float(footprint),float(-data[:,2].min())
    def set(self,form,center,bottom,c,parent,zone,kind='sound'):
        source,scale,rot,with_stem=form;self.serial+=1
        r,z=self.transformed(form);stage=source['maturity'];label=f'TS-F{self.serial:03d} {zone}'
        f=obj(label+' | '+stage,source.data,c,parent,(*center,bottom+z));f.rotation_euler=rot;f.scale=scale
        f['organ']='berry';f['maturity']=stage;f['surface_condition']=kind;f['station_zone']=zone;f['fruit_id']=f'TS-F{self.serial:03d}';f['support_z_local_m']=bottom
        if kind!='sound':self.mark(f,kind)
        if with_stem:
            for ch in source.children:
                tag='Trichomes' if 'hairs' in ch.name.lower() else ('Calyx' if 'calyx' in ch.name.lower() else 'Pedicel')
                n=obj(label+' | '+tag,ch.data,c,f);n.matrix_basis=ch.matrix_basis.copy()
        else:
            apex=source.data.vertices[3440].co.z
            scar=source.data.materials[1];g=Geo();g.ball((0,0,apex+.005),(.108,.087,.013),0,22,7)
            for k in range(5):
                a=k*2*pi/5+self.rng.uniform(-.16,.16);d=V((cos(a),sin(a),0))
                g.tube([Z*(apex+.006),d*.075+Z*(apex+.010),d*.143+Z*(apex+.022)],[.018,.011,.0025],5)
            obj(label+' | healed stem scar',g.mesh('Stem attachment | cork',[scar]),c,f)
        return f
    def group(self,stages,bounds,bottom,c,parent,zone):
        placed=[];r=self.rng;w,d=bounds
        for i,stage in enumerate(stages):
            form=self.select(stage);rad,z=self.transformed(form)
            # Rejection sampling uses the actual oriented mesh footprint, including asymmetry.
            for attempt in range(1500):
                x=r.uniform(-w/2+rad,w/2-rad);y=r.uniform(-d/2+rad,d/2-rad)
                if all(math.hypot(x-a,y-b)>=rad+rr+.001 for a,b,rr in placed):break
            else:raise ValueError('Fruit cannot fit safely in '+zone)
            kind='sound'
            if zone=='Incoming' and i in (3,8,12,17):kind='cork streak' if i%2 else 'pressure mark'
            f=self.set(form,(x,y),bottom,c,parent,zone,kind);placed.append((x,y,rad))
        return placed
    def cleanup(self):
        for o in self.originals:bpy.data.objects.remove(o,do_unlink=True)
        for c in self.sources:bpy.data.collections.remove(c)

