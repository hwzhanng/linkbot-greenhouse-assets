from base import *
import cultivation as cu
W=4.42;L=7.25;EAVE=2.30;CROWN=4.28
def roof(x):return EAVE+(CROWN-EAVE)*(1-(x/W)**2)
def cover_material():
    m,b=material('Cladding | diffuse UV-stabilised polythene',(.75,.79,.75),.38)
    tc=node(m,'ShaderNodeTexCoord').outputs['Object'];waves=noise(m,tc,2.1,3); bump(m,b,waves,.21,.007)
    b.inputs['Coat Weight'].default_value=.19;b.inputs['Roughness'].default_value=.41
    tr=node(m,'ShaderNodeBsdfTransparent');tr.inputs[0].default_value=(.94,.97,.94,1)
    ts=node(m,'ShaderNodeBsdfTranslucent');ts.inputs[0].default_value=(.80,.84,.78,1)
    mix=node(m,'ShaderNodeMixShader');mix.inputs[0].default_value=.21;link(m,ts.outputs[0],mix.inputs[1]);link(m,b.outputs[0],mix.inputs[2])
    layers=node(m,'ShaderNodeMixShader');layers.inputs[0].default_value=.57;link(m,mix.outputs[0],layers.inputs[1]);link(m,tr.outputs[0],layers.inputs[2]);link(m,layers.outputs[0],m.node_tree.nodes.get('Material Output').inputs[0])
    return m
def greenhouse(c):
    film=cover_material();g=Geo();ties=Geo();frame=Geo();pad=organic('Footings | cast concrete',(.19,.19,.164),(.38,.37,.31),33,.92,.001)
    mseg=8;spacing=2*L/mseg
    for i in range(mseg+1):
        y=-L+spacing*i
        arch=[(-W,y,.03),(-W,y,EAVE)]+[(x,y,roof(x)) for x in lin(-W+.045,W,79)]+[(W,y,.03)]
        aa=Geo();aa.tube(arch,.034,14);obj(f'Portal {i+1:02d} | rolled steel hoop',aa.mesh('Hoop section',[cu.STEEL]),c)
        for sign in [-1,1]:
            x=sign*W
            box(f'Base shoe {i+1}',(x,y,.058),(.18,.19,.116),pad,c,.012)
            box('Bolted base plate',(x,y,.125),(.146,.148,.012),cu.STEEL,c,.003)
            for xx in [-.05,.05]:
                for yy in [-.05,.05]:ties.tube([(x+xx,y+yy,.13),(x+xx,y+yy,.14)],.008,6)
            # Knee braces and collar at wall plate.
            frame.tube([(x,y,1.76),(sign*(W-.68),y,roof(W-.68)-.025)],.017,10)
            for z in [.69,1.43,EAVE]:frame.tube([(x,y,z-.031),(x,y,z+.031)],.042,12)
        if i%2==0:
            xedge=W*.93;z=roof(xedge)-.035
            frame.tube([(-xedge,y,z),(xedge,y,z)],.023,12)
            for x in [-2.40,-1.1,1.1,2.40]:frame.tube([(x,y,z),(x*.77,y,roof(x*.77)-.032)],.0115,8)
            for sg in [-1,1]:frame.tube([(0,y,z+.015),(sg*2.25,y,roof(2.25)-.034)],.010,8)
    for x in [-W,-W*.74,-W*.38,0,W*.38,W*.74,W]:
        z=roof(x)-.026;frame.tube([(x,-L-.03,z),(x,L+.03,z)],.022 if x else .027,12)
    for x in [-W,W]:
        for z in [.34,1.42,EAVE-.08]:frame.tube([(x,-L,z),(x,L,z)],.019,10)
        for y0 in [-L,L-2*spacing]:
            frame.tube([(x,y0,.38),(x,y0+spacing*2,EAVE-.06)],.008,8)
            frame.tube([(x,y0,EAVE-.06),(x,y0+spacing*2,.38)],.008,8)
    obj('Purlins, cross ties and knee braces',frame.mesh('Framing',[cu.STEEL]),c)
    obj('Anchors | hex nuts',ties.mesh('Fasteners',[cu.RUST]),c)
    filmcol=collection('Cladding | roof sheets and roll-up sides',c)
    for bay in range(mseg):
        gg=Geo();grid=[]
        for j in range(15):
            t=j/14;y=-L+(bay+t)*spacing;row=[]
            for k in range(69):
                x=-W-.038+(2*W+.076)*k/68
                billow=.027*sin(pi*t)**1.6*(.78+.20*cos(x*3.2+bay))+.0028*sin(x*14+6*t)*sin(pi*t)**2
                row.append(gg.pt((x,y,roof(x)+.060+billow)))
            grid.append(row)
        for a,b in zip(grid,grid[1:]):
            for j in range(len(a)-1):gg.face((a[j],a[j+1],b[j+1],b[j]))
        obj(f'Roof membrane | bay {bay+1:02d}',gg.mesh('Tensioned film',[film]),filmcol)
    for sg in [-1,1]:
        gg=Geo();grid=[]
        for j in range(97):
            y=-L+2*L*j/96;col=[]
            for k in range(12):
                t=k/11;z=.08+(EAVE-.04)*t
                x=sg*(W+.046+.013*sin(y*5.4+k*.27)*sin(pi*t)+.015*sin(2.2*pi*t))
                col.append(gg.pt((x,y,z)))
            grid.append(col)
        for a,b in zip(grid,grid[1:]):
            for i in range(11):gg.face((a[i],b[i],b[i+1],a[i+1]))
        obj('Side curtain | '+str(sg),gg.mesh('Sidewall PE',[film]),filmcol)
    for sg in [-1,1]:
        y=sg*L;g=Geo();end=Geo()
        for i in range(56):
            x0=-W+2*W*i/56;x1=-W+2*W*(i+1)/56
            for lo,hi in [(0,2.20),(2.20,None)]:
                if lo==0 and abs((x0+x1)*.5)<.96:continue
                inds=[g.pt(p) for p in [(x0,y,lo),(x1,y,lo),(x1,y,roof(x1)+.025 if hi is None else hi),(x0,y,roof(x0)+.025 if hi is None else hi)]];g.face(inds)
        obj('End-wall film | '+str(sg),g.mesh('Gable skin',[film]),filmcol)
        for x in [-3.18,-1.98,-.954,.954,1.98,3.18]:
            end.tube([(x,y,.04),(x,y,roof(x)-.02)],.026,10)
        end.tube([(-W,y,2.20),(W,y,2.20)],.025,10)
        if sg==1:
            for x in [-.932,0,.932]:box('Sliding door stile',(x,y-.052,1.08),(.038,.051,2.16),cu.ALUM,c,.003)
            for z in [.035,1.04,2.14]:box('Sliding door rail',(0,y-.052,z),(1.88,.051,.036),cu.ALUM,c,.003)
            box('Twinwall door glazing',(0,y-.039,1.08),(1.84,.007,2.13),film,c)
            for x in [-.085,.085]:box('Door handle',(x,y-.11,1.0),(.018,.042,.16),cu.BLACK,c,.006)
        obj('End frame | '+str(sg),end.mesh('End mullions',[cu.STEEL]),c)
    fan(c)
def fan(c):
    # A belt-driven exhaust fan behind a circular safety grille at the rear gable.
    pos=V((0,L-.085,3.02));g=Geo()
    for r in [.27,.31,.35,.395]:
        ps=[pos+V((r*cos(t),-.14,r*sin(t))) for t in lin(0,2*pi,65)];g.tube(ps,.0038 if r<.39 else .012,7)
    for t in lin(0,2*pi,13)[:-1]:
        g.tube([pos+V((0,-.145,0)),pos+V((.396*cos(t),-.145,.396*sin(t)))],.0037,6)
    g.tube([pos+V((0,-.04,0)),pos+V((0,-.13,0))],.073,24)
    obj('Extract fan | hub and guard',g.mesh('Fan guard',[cu.ALUM]),c)
    h=Geo()
    for i in range(6):
        t=i*2*pi/6
        polygon=[(.058,.0),(.23,-.01),(.34,.08),(.327,.188),(.246,.212),(.112,.075)]
        ids=[h.pt(pos+V((x*cos(t)-z*sin(t),-.085-z*.21,x*sin(t)+z*cos(t)))) for x,z in polygon];h.face(ids)
    obj('Extract fan | impeller',h.mesh('Six blades',[cu.BLACK]),c)
    for x in [-.436,.436]:box('Fan shroud upright',pos+V((x,0,0)),(.045,.19,.88),cu.STEEL,c,.005)
    for z in [-.436,.436]:box('Fan shroud rail',pos+V((0,0,z)),(.88,.19,.045),cu.STEEL,c,.005)
def ground(c):
    m,b=material('Floor | compacted earth, photographed PBR',(.19,.14,.095),.93)
    uv=node(m,'ShaderNodeTexCoord').outputs['UV'];tx=tex(m,'earth.jpg');link(m,uv,tx.inputs[0])
    col=node(m,'ShaderNodeHueSaturation');col.inputs['Saturation'].default_value=.75;col.inputs['Value'].default_value=.80;link(m,tx.outputs[0],col.inputs['Color']);link(m,col.outputs[0],b.inputs['Base Color'])
    nm=tex(m,'earth_nor.jpg',True);link(m,uv,nm.inputs[0]);nn=node(m,'ShaderNodeNormalMap');nn.inputs['Strength'].default_value=.72;link(m,nm.outputs[0],nn.inputs['Color']);link(m,nn.outputs[0],b.inputs['Normal'])
    g=Geo();rng=random.Random(45);rows=[]
    for i in range(49):
        row=[];y=-10.4+i*.47
        for j in range(35):
            x=-7.6+j*.45;z=-.012+.007*sin(y*.81+x*.9)+.005*cos(x*6.8)+rng.uniform(-.006,.006)
            row.append(g.pt((x,y,z),(x/2.9,y/2.9)))
        rows.append(row)
    for a,b in zip(rows,rows[1:]):
        for j in range(len(a)-1):g.face((a[j],a[j+1],b[j+1],b[j]))
    obj('Floor | compacted sandy loam',g.mesh('Soil surface',[m],True,True),c)
def textobj(name,label,pos,size,c,mat):
    d=bpy.data.curves.new(name,'FONT');d.body=label;d.size=size;d.align_x='CENTER';d.align_y='CENTER';d.extrude=.00014
    d.materials.append(mat);o=obj(name,d,c,pos=pos);o.rotation_euler.x=pi/2;return o
def beds(row_x,ys,root_z,c):
    pieces=[cu.slab(i+855,1.077,.30) for i in range(4)];drip=cu.dripper(24)
    for ix,x in enumerate(row_x):
        cc=collection(f'Line {ix+1:02d} | gutter and irrigation',c);y0=min(ys)-.30;y1=max(ys)+.30;cy=(y0+y1)/2
        trough=Geo();pr=[(-.199,.007),(-.187,-.003),(-.157,-.126),(-.134,-.148),(.134,-.148),(.157,-.126),(.187,-.003),(.199,.007)]
        rings=[[trough.pt((x+u,y,root_z+z-.015)) for u,z in pr] for y in [y0-.015,y1+.015]]
        a,b=rings
        for j in range(len(a)-1):trough.face((a[j],a[j+1],b[j+1],b[j]))
        obj('Drain trough | rolled lips',trough.mesh('Bent sheet',[cu.ALUM],False),cc)
        for i in range(0,len(ys),2):
            mid=(ys[i]+ys[i+1])/2
            for name,me in zip(['Sleeve','Coir slab','Pith and fibres'],pieces[(ix+i//2)%4]):
                obj(f'{name} | slab {i//2+1:02d}',me,cc,pos=(x,mid,root_z))
        g=Geo()
        for y in lin(y0+.11,y1-.11,8):
            for sg in (-1,1):
                p=(x+sg*.135,y,root_z-.148);q=(x+sg*.159,y,.004);g.tube([p,q],.016,8)
            g.tube([(x-.182,y,root_z-.15),(x+.182,y,root_z-.15)],.013,8)
        obj('Trestles | gutter supports',g.mesh('Stand legs',[cu.STEEL]),cc)
        g=Geo();g.tube([(x+.14,y0-.07,root_z-.031),(x+.14,y1+.07,root_z-.031)],.0095,12)
        g.tube(path((x+.14,y0-.07,root_z-.031),(x+.14,y0-.29,root_z-.031),(x+.14,y0-.29,.085),(x+.14,y0-.29,.032),12),.0095,10)
        g.tube([(x+.14,y1+.065,root_z-.031),(x+.14,y1+.09,root_z-.031)],.0128,10)
        obj('PE supply lateral | flush cap',g.mesh('Irrigation lateral',[cu.PIPE]),cc)
        for j,y in enumerate(ys):obj(f'Stake dripper {j+1:02d}',drip,cc,pos=(x+.010,y,root_z))
        g=Geo();g.tube([(x,-L,2.60),(x,L,2.60)],.0027,9)
        for y in lin(-L,L,5):
            g.tube([(x,y,2.60),(x,y,roof(W*.93)-.032)],.0021,7)
        obj('Crop wire | longitudinal cable and hangers',g.mesh('Tension cable',[cu.STEEL]),cc)
        # A modest real-world row ID on the head of each bench.
        box('Row ID | enamel plate',(x,y0-.02,root_z-.083),(.194,.009,.073),cu.WHITE,cc,.005)
        textobj('Printed row number',f'R {ix+1:02d}',(x,y0-.0255,root_z-.080),.050,cc,cu.BLACK)
    m=Geo();y=min(ys)-.59;m.tube([(min(row_x)-.22,y,.032),(max(row_x)+.36,y,.032)],.020,14)
    obj('Headland | water supply header',m.mesh('Water main',[cu.PIPE]),c)
    for x in row_x:
        g=Geo();g.tube([(x+.07,y,.032),(x+.21,y,.032)],.026,12);g.tube([(x+.14,y,.032),(x+.14,y,.079)],.011,9)
        obj('Row isolation valve',g.mesh('Valve body',[cu.BLACK]),c)
        box('Valve lever',(x+.157,y,.079),(.069,.019,.010),cu.BLUE,c,.003)

