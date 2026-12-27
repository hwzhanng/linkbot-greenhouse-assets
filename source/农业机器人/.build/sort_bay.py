from sort_parts import *
W=4.42;L=7.25;BAY=1.8125
Y_FRONT=-L-2*BAY
FLOOR=.038
def rz(x):return 2.30+1.98*(1-(x/W)**2)
def annex(s):
    c=collection('06 • Packing headhouse | two structural bays',s.collection)
    structure=collection('Packhouse | arches, cladding and purlins',c)
    slab=collection('Packhouse | washable floor and thresholds',c)
    steel=bpy.data.materials['Steel | weathered zinc galvanising']
    gasket=bpy.data.materials['Gaskets | graphite rubber']
    film=next(m for m in bpy.data.materials if m.name.startswith('Cladding |'))
    fast=bpy.data.materials['Fasteners | satin nickel']
    footmat=next(m for m in bpy.data.materials if m.name.startswith('Footings |'))
    floor=organic('Packing floor | sealed warm-grey concrete',(.188,.186,.157),(.288,.285,.254),12.7,.77,.00082)
    def duplicate(name,label,dy):
        src=bpy.data.objects[name];o=src.copy();structure.objects.link(o);o.name=label;o.location.y+=dy;return o
    for name in ['End-wall film | -1','End frame | -1']:bpy.data.objects[name].location.y-=2*BAY
    for j in range(1,3):
        y=-L-j*BAY
        duplicate('Portal 01 | rolled steel hoop',f'Service portal S{j} | steel bow',-j*BAY)
        duplicate('Roof membrane | bay 01',f'Service roof | membrane {j}',-j*BAY)
        for sg in [-1,1]:
            x=sg*W
            box(f'Service S{j} | foundation {sg}',(x,y,.058),(.18,.19,.116),footmat,structure,.010)
            box(f'Service S{j} | shoe plate {sg}',(x,y,.125),(.146,.148,.012),steel,structure,.003)
            for xx in [-.05,.05]:
                for yy in [-.05,.05]:bolt(f'S{j} shoe anchor {sg} {xx} {yy}',(x+xx,y+yy,.131),Z,.010,fast,structure,None)
            rod(f'S{j} knee brace {sg}',[(x,y,1.76),(sg*(W-.68),y,rz(W-.68)-.025)],.017,steel,structure,None,10)
        hems=Geo();r=[hems.pt((x,y-.005,rz(x)+.061)) for x in lin(-W,W,81)];t=[hems.pt((x,y+.005,rz(x)+.061)) for x in lin(-W,W,81)]
        for k in range(80):hems.face((r[k],r[k+1],t[k+1],t[k]))
        obj(f'Service roof | welded overlap {j}',hems.mesh('Welded film hem',[next(m for m in bpy.data.materials if m.name.startswith('Film weld |'))]),structure)
    for i,x in enumerate([-W,-W*.74,-W*.38,0,W*.38,W*.74,W]):
        rod(f'Service roof purlin {i+1}',[(x,Y_FRONT-.01,rz(x)-.026),(x,-L,rz(x)-.026)],.022 if x else .027,steel,structure,None,12)
    for sg in [-1,1]:
        x=sg*W
        for i,z in enumerate([.34,1.42,2.22]):
            rod(f'Service wall rail {sg}/{i+1}',[(x,Y_FRONT,z),(x,-L,z)],.019,steel,structure,None,10)
        g=Geo();grid=[]
        for j in range(31):
            y=Y_FRONT+2*BAY*j/30;row=[]
            for i in range(12):
                t=i/11;row.append(g.pt((sg*(W+.046+.013*sin(y*5.4+i*.27)*sin(pi*t)+.015*sin(2.2*pi*t)),y,.08+2.26*t)))
            grid.append(row)
        for a,b in zip(grid,grid[1:]):
            for i in range(11):g.face((a[i],b[i],b[i+1],a[i+1]))
        obj('Service sidewall | '+str(sg),g.mesh('Roll-up curtain',[film]),structure)
        rod('Service gable diagonal | '+str(sg),[(x,Y_FRONT,.37),(x,-L,2.24)],.008,steel,structure,None,8)
    # Raised, sealed concrete panels stop just short of the irrigation header.
    y0=Y_FRONT-.02;y1=-6.41;ym=(y0+y1)/2
    for j,(a,b) in enumerate([(y0,ym),(ym,y1)]):
        for i,(x0,x1) in enumerate([(-4.395,0),(0,4.395)]):
            box(f'Packing slab {j+1}.{i+1}',((x0+x1)/2,(a+b)/2,FLOOR-.055),(x1-x0-.004,b-a-.004,.110),floor,slab,.002)
    box('Packing slab | longitudinal sealed joint',(0,(y0+y1)/2,FLOOR-.004),(.004,y1-y0,.005),gasket,slab)
    box('Packing slab | transverse sealed joint',(0,ym,FLOOR-.004),(8.785,.004,.005),gasket,slab)
    def ramp_wedge(name,x0,x1,ya,yb,za,zb):
        g=Geo()
        for z1,z2 in [(-.035,-.035),(za,zb)]:
            for pt in [(x0,ya,z1),(x1,ya,z1),(x1,yb,z2),(x0,yb,z2)]:g.pt(pt)
        for face in [(3,2,1,0),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]:g.face(face)
        o=obj(name,g.mesh(name,[floor],False),slab);edges(o,.001)
    ramp_wedge('Packing entrance | concrete apron',-1.14,1.14,y0-.46,y0,-.006,FLOOR)
    # A broad cover carries carts over the low irrigation main at the central aisle.
    ramp_wedge('Crop aisle | hose bridge approach',-.62,.62,y1,-6.23,FLOOR,.071)
    box('Crop aisle | hose bridge cover',(0,-6.19,.062),(1.24,.083,.018),gasket,slab,.004)
    ramp_wedge('Crop aisle | hose bridge exit',-.62,.62,-6.15,-5.88,.071,-.006)
    return c

