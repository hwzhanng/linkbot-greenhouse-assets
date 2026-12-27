from base import *
def pedicel_hairs(berries):
    mat=bpy.data.materials.get('Trichomes | silver sage')
    if mat is None:mat=material('Trichomes | silver sage',(.40,.46,.28),.79)[0]
    for j,fruit in enumerate(berries):
        ped=next((o for o in fruit.children if 'pedicel' in o.name.lower()),None)
        if not ped:continue
        vs=ped.data.vertices;g=Geo();r=random.Random(14283+j);rad=fruit.scale.x
        # Distal stalk is a ring loft. Root each hair on the surface and bend its glandular tip.
        n=10 if fruit.name.startswith('LA-F') else 8
        k=12 if n==10 else 8;centers=[sum((vs[i*n+a].co.copy() for a in range(n)),V((0,0,0)))/n for i in range(k)]
        for i in range(80):
            t=r.random()*(k-1);ix=min(k-2,int(t));f=t-ix
            a=r.randrange(n);u=vs[ix*n+a].co.lerp(vs[(ix+1)*n+a].co,f);v=(u-centers[ix].lerp(centers[ix+1],f)).normalized()
            reach=r.uniform(.00065,.0018)/rad;pull=(centers[ix+1]-centers[ix]).normalized()*r.uniform(-.00025,.00034)/rad
            tip=u+v*reach+pull;g.tube([u,u+v*reach*.72,tip],[.000065/rad,.000038/rad,.000023/rad],4)
            if i%6==0:g.ball(tip,(.000072/rad,)*3,0,5,3)
        obj('Glandular hairs | '+fruit.name.split(' | ')[0],g.mesh('Pedicel trichomes',[mat]),fruit.users_collection[0],fruit)

