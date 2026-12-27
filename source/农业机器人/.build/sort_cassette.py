from sort_parts import *
import numpy as np
def fit_cassette():
    objs=bpy.data.objects
    c=bpy.data.collections['TS-B | Receiving and transfer']
    front=objs['TS-B | Receiving and transfer assembly']
    deck=objs['D01 304 steel deck'];pan=objs['R01 incoming tray | lowered discharge lip']
    steel=bpy.data.materials['TS | 304 | bead-blasted returns'];dark=bpy.data.materials['TS | black EPDM']
    # A removable roller cassette sits in a through-opening in the formed countertop.
    g=shell_geo([(.301,.569,.007,0),(.301,.569,.007,.125)])
    cut=obj('Temporary cassette aperture',g.mesh('Cassette die',[],False),c,front,(-.435,0,.847))
    b=deck.modifiers.new('Drop-in roller opening','BOOLEAN');b.object=cut;b.operation='DIFFERENCE';b.solver='EXACT'
    bpy.context.view_layer.objects.active=deck
    bpy.ops.object.modifier_move_to_index(modifier=b.name,index=0)
    bpy.ops.object.modifier_apply(modifier=b.name);bpy.data.objects.remove(cut,do_unlink=True)
    # The receiving liner meets the first roller tangentially; the final roller feeds the pad.
    pan.location.z+=.015
    for yy in [-.240,.240]:
        flat('R08 tray skid '+str(yy),(-.796,yy,.925),.386,.039,.015,.005,steel,c,front,.0015)
    for i in range(8):
        for ob in c.objects:
            bits=ob.name.split()
            if bits and bits[0] in ('R05','R06','R07') and f"{i+1:02d}" in bits[1:]:ob.location.z-=i*.00117
    low=shell_geo([(.294,.560,.009,.001),(.294,.560,.009,.012),(.287,.553,.007,.012),(.287,.553,.007,.0035)])
    tray=obj('R09 removable cassette drip pan',low.mesh('Folded cassette pan',[steel],False),c,front,(-.435,0,.888));edges(tray,.001)
    for yy in [-.289,.289]:
        part('R10 cassette hanging flange '+str(yy),(-.435,yy,.906),(.311,.009,.037),steel,c,front,.0012)
    f=next(o for o in bpy.data.objects if o.get('station_zone')=='Transfer')
    vertices=np.asarray([v.co[:] for v in f.data.vertices]);A=np.array(f.rotation_euler.to_matrix())@np.diag(f.scale)
    verts=vertices@A.T
    x=verts[:,0]+f.location.x;zz=verts[:,2];seats=[]
    for i in range(8):
        axis_x=-.564+i*.0366;axis_z=.925+.011-i*.00195
        mask=np.abs(x-axis_x)<.016
        seats.append(np.max(axis_z+np.sqrt(.016**2-(x[mask]-axis_x)**2)-zz[mask]) if mask.any() else -.5)
    f.location.z=max(seats);f['support_z_local_m']=f.location.z+zz.min()


