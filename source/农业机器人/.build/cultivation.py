from base import *
import botany as bot
def facility_mats():
    global WHITE,PIPE,EMITTER,ALUM,STEEL,PEARL,FIBRES,RUST,BLUE,BLACK
    WHITE=organic('Film | chalk white grow-slab sleeve',(.39,.385,.324),(.78,.76,.66),25,.64,.0004)
    PIPE=organic('Irrigation | black polyethylene',(.009,.012,.011),(.032,.038,.036),300,.52)
    EMITTER=material('Dripper | terracotta pressure compensator',(.40,.117,.031),.70)[0]
    BLUE=material('Valve | muted blue HDPE',(.027,.131,.193),.56)[0]
    ALUM=material('Drain trough | folded aluminium',(.38,.41,.402),.42,.73)[0]
    STEEL=organic('Steel | weathered zinc galvanising',(.26,.285,.278),(.60,.61,.57),135,.44,.00027)
    STEEL.node_tree.nodes.get('Principled BSDF').inputs['Metallic'].default_value=.76
    PEARL=organic('Coir | perlite and husk',(.21,.155,.090),(.56,.46,.30),500,.88)
    FIBRES=material('Coir | fibre strands',(.125,.055,.018),.90)[0]
    RUST=material('Fasteners | satin nickel',(.205,.215,.198),.33,.83)[0]
    BLACK=material('Gaskets | graphite rubber',(.024,.029,.026),.81)[0]
def slab(seed,length=.56,width=.285):
    r=random.Random(seed);g=Geo();soil=Geo();acc=Geo();half=width/2;L=length/2
    # Crown of the root slab is open along the row; sleeve edges fold over the coir.
    n=23;rings=[];top=[]
    for i in range(n):
        y=-L+(2*L)*i/(n-1);end=abs(2*i/(n-1)-1)**8
        rd=r.uniform(-.003,.003);h=-.005+r.uniform(-.002,.002)-end*.008
        span=half*(1-.055*end);opening=span*(.59+r.uniform(-.08,.08))
        row=[(-opening,h+.002),(-span+.008,h-.003),(-span-.003,-.030),(-span-.008+rd,-.079),(-span+.008,-.130),(span-.008,-.130),(span+.006+rd,-.078),(span+.003,-.028),(span-.009,h-.003),(opening*(1+r.uniform(-.055,.055)),h-.001)]
        rings.append([g.pt((x,y,z)) for x,z in row])
        ss=[]
        for j in range(10):
            u=j/9;x=(-span*.91)*(1-u)+span*.91*u;ss.append(soil.pt((x,y,h-.010+.0025*sin(pi*u)+r.uniform(-.002,.002))))
        top.append(ss)
    for a,b in zip(rings,rings[1:]):
        for j in range(len(a)-1):g.face((a[j],b[j],b[j+1],a[j+1]))
    g.face(reversed(rings[0]));g.face(rings[-1])
    for a,b in zip(top,top[1:]):
        for j in range(len(a)-1):soil.face((a[j],a[j+1],b[j+1],b[j]))
    for _ in range(int(length*600)):
        x=r.uniform(-half*.61,half*.61);y=r.uniform(-L*.99,L*.99);z=-.0135-.008*(abs(y)/L)**8
        p=V((x,y,z));rad=r.uniform(.001,.0038)
        if r.random()<.62:
            d=V((r.uniform(-.009,.009),r.uniform(-.011,.011),.0007));acc.tube([p,p+d*.55+Z*.0015,p+d],[rad*.27,rad*.22,.00020],3,0)
        else:acc.ball(p,(rad,rad*.77,rad*.54),1 if r.random()<.28 else 0,5,3)
    return [g.mesh('Grow sleeve | creases',[WHITE]),soil.mesh('Coir | uneven bed',[bot.COIR]),acc.mesh('Coir | fibres and pith',[FIBRES,PEARL])]
def dripper(seed):
    g=Geo();r=random.Random(seed);x=.13
    ps=path((x,0,-.031),(x+.036,-.055,.067),(.021,-.081,.102),(.055,-.05,.026),19)
    g.tube(ps,.0026,8);p=ps[-1];g.tube([p+Z*.003,p-Z*.010,p-Z*.053],[.004,.0034,.001],8,1)
    g.ball(ps[0],(.008,.006,.007),1,9,6);return g.mesh('Microtube | stake and emitter',[PIPE,EMITTER])

