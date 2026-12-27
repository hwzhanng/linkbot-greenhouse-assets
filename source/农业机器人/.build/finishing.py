from base import *
def material_layout():
    for m in bpy.data.materials:
        if not m.use_nodes:continue
        nodes=m.node_tree.nodes
        output=next((n for n in nodes if n.type=='OUTPUT_MATERIAL'),None)
        if not output:continue
        depth={}
        def visit(n,d):
            if depth.get(n,-1)>=d:return
            depth[n]=d
            for inp in n.inputs:
                for l in inp.links:visit(l.from_node,d+1)
        visit(output,0);height={}
        for n,d in sorted(depth.items(),key=lambda v:v[1]):
            n.location=(-d*260,-height.get(d,0));height[d]=height.get(d,0)+{'BSDF_PRINCIPLED':580,'TEX_NOISE':315,'VALTORGB':235,'TEX_IMAGE':285,'MATH':180}.get(n.type,240)
def new_attachments():
    c=next(c for c in bpy.data.collections if c.name.startswith('03 • Fertigation'))
    cc=collection('High wire | individual lowering hooks',c);mat=bpy.data.materials['Fasteners | satin nickel'];tw=bpy.data.materials['Trellis twine | ecru braided PP']
    g=Geo()
    p=[(-.002,-.034,-.024),(-.002,-.044,-.012),(-.002,-.044,.010),(.001,-.037,.017),(.005,-.030,.008),(.004,-.031,-.003),(.004,-.021,-.008),(.004,.052,-.009),(.002,.060,-.002),(-.002,.059,.009),(-.005,.052,.013),(-.006,.046,.006),(-.006,.048,-.009)]
    g.tube(p,.00145,8)
    for yy in lin(-.020,.025,12):
        g.tube([(.005*cos(t),yy+.00075*sin(t),-.009+.010*sin(t)) for t in lin(0,2*pi,15)],.00085,6,1)
    g.tube([(.003,-.020,-.011),(.004,-.009,-.027),(0,0,-.048),(0,0,-.065)],.0009,7,1)
    me=g.mesh('Crop hook | spool and reserve twine',[mat,tw])
    roots=[o for o in S.objects if o.type=='EMPTY' and 'wire_local_z' in o]
    for o in roots:
        x,y,z=o.location
        ox=min([-3.49,-2.15,-.85,.85,2.15,3.49],key=lambda a:abs(a-x))
        h=obj(o.name.split(' | ')[0]+' | lowering hook',me,cc,pos=(ox,y,2.60))
        gg=Geo()
        if abs(x-ox)>.002:
            gg.tube([(x,y,2.60),(ox,y-.009,2.59)],.00095,6)
            obj('Tie | '+o.name.split(' | ')[0],gg.mesh('Lashing',[tw]),cc)
def membrane():
    m=next(m for m in bpy.data.materials if m.name.startswith('Cladding |'));nd=m.node_tree.nodes
    top=nd.get('Mix Shader.001');b=nd.get('Principled BSDF');b.inputs['Coat Weight'].default_value=.028;b.inputs['Coat Roughness'].default_value=.39;b.inputs['Specular IOR Level'].default_value=.22
    nd.get('Translucent BSDF').inputs[0].default_value=(.54,.58,.56,1)
    tc=nd.get('Texture Coordinate').outputs['Object'];v=node(m,'ShaderNodeVectorMath');v.operation='MULTIPLY';link(m,tc,v.inputs[0]);v.inputs[1].default_value=(1.25,10,.65)
    wrinkle=noise(m,v.outputs[0],1.2,3);mottle=ramp(m,wrinkle,[(.22,(.63,.63,.63)),(.50,(.76,.76,.76)),(.78,(.83,.83,.83))])
    link(m,mottle,top.inputs[0]);normal=bump(m,b,wrinkle,.15,.004)
    # Flattened raised hems, welded along each bow, and alternating diagonal anti-billow webbing.
    c=next(c for c in bpy.data.collections if c.name.startswith('Cladding |'));import structure as st
    g=Geo();hem=material('Film weld | opal folded seam',(.58,.64,.61),.59)[0]
    for i in range(9):
        y=-st.L+2*st.L*i/8
        a=[g.pt((x,y-.004,st.roof(x)+.062)) for x in lin(-st.W,st.W,91)]
        b0=[g.pt((x,y+.004,st.roof(x)+.062)) for x in lin(-st.W,st.W,91)]
        for j in range(90):g.face((a[j],a[j+1],b0[j+1],b0[j]))
    obj('Roof hems | heat-welded film overlaps',g.mesh('Film seams',[hem]),c)
def litter():
    # Sparse removed leaflets near the gutters, kept out of the working aisle.
    r=random.Random(221);cc=collection('Leaf litter | headlands',next(c for c in bpy.data.collections if c.name.startswith('02 • Floor')))
    mat=material('Senescent leaves | olive ochre',(.18,.134,.032),.9)[0]
    g=Geo()
    for _ in range(53):
        x=r.choice([-.85,.85,-2.15,2.15,-3.49,3.49])+r.choice([-1,1])*r.uniform(.16,.50);y=r.uniform(-6.25,6.0)
        z=-.007+.007*sin(y*.81+x*.9)+.005*cos(x*6.8)
        P=V((x,y,z));a=r.uniform(0,2*pi);F=V((cos(a),sin(a),0));B=V((-F.y,F.x,0))
        le=r.uniform(.024,.075);ww=le*r.uniform(.15,.26);rows=[]
        for i in range(18):
            t=i/17;ctr=P+F*le*t+Z*(.002+.004*sin(pi*t)+.005*t*t)
            w=ww*sin(pi*t)**.73*(1+.15*sin(9*pi*t))
            rows.append([g.pt(ctr+B*w*u+Z*(.0018*abs(u)*sin(t*pi+.6))) for u in (-1,0,1)])
        for p,q in zip(rows,rows[1:]):
            for j in [0,1]:g.face((p[j],q[j],q[j+1],p[j+1]))
    obj('Loose leaflets | below crop',g.mesh('Dry leaflets',[mat]),cc)

