from base import *
import base
import botany as bot
from botany import sprig,pomology,hairs
LEAF_BANK={};FRUIT_BANK={}
def leaf_form(seed,youth,bank=False):
    age=min(2,int(youth*2.9));key=(age,seed%[21,11,9][age] if bank else seed)
    if key not in LEAF_BANK:LEAF_BANK[key]=sprig(key[1]+1009*age,.42*age)
    return LEAF_BANK[key]
def fruit_form(seed,stage,bank=False):
    key=(stage,seed%6 if bank else seed)
    if key not in FRUIT_BANK:FRUIT_BANK[key]=pomology(key[1]+list(bot.FRUIT).index(stage)*779,stage)
    return FRUIT_BANK[key]
def train(seed,c,root,stem,h):
    g=Geo();r=random.Random(seed);ps=[]
    for i in range(100):
        t=i/99;z=.11+(h-.11)*t;a=2*pi*(t*3.8+seed*.03)
        ps.append(stem(z)+V((.013*cos(a),.013*sin(a),0)))
    end=ps[-1];over=root.get('wire_local_z',h+.33);ps.extend([V((end.x*.57,end.y*.57,h+.12)),V((0,0,over))])
    g.tube(ps,.00095,7,0)
    for zz in [.27,.62,.98,1.34,1.68]:
        if zz>=h-.05:continue
        p=stem(zz);a0=r.uniform(0,pi*2);R=.013
        for dz in [-.005,.005]:
            ring=[p+V((R*cos(a0+.16+5.96*i/23),R*sin(a0+.16+5.96*i/23),dz)) for i in range(24)]
            g.tube(ring,.00135,6,1)
        for i in range(8):
            a=a0+i*2*pi/8;p0=p+V((R*cos(a),R*sin(a),0))
            g.tube([p0-Z*.005,p0+Z*.005],.0011,5,1)
        q=p+V((R*cos(a0),R*sin(a0),0));g.ball(q,(.004,.003,.006),1,7,5)
    return obj('Trellis | winding twine and vented clips',g.mesh('Twine and clip mouldings',[bot.TWINE,bot.CLIP]),c,root)
def flower(g,center,axis,r,openflower=True):
    axis=axis.normalized();f=axis.cross(Z if abs(axis.z)<.92 else V((1,0,0))).normalized();s=axis.cross(f)
    if not openflower:
        g.ball(center,(.0035,.0035,.006),0);return
    for i in range(5):
        a=(i+r.uniform(-.055,.055))*2*pi/5;d=f*cos(a)+s*sin(a);k=axis.cross(d);reach=r.uniform(.010,.015);rows=[]
        for j in range(9):
            t=j/8;w=.0031*(sin(pi*t)**.7+.013)
            ctr=center+d*(reach*t)+axis*(.0019*sin(pi*t)-.004*t*t)
            rows.append([g.pt(ctr+k*w*u+axis*.0007*(1-abs(u))) for u in (-1,0,1)])
        for u,v in zip(rows,rows[1:]):
            for j in [0,1]:g.face((u[j],v[j],v[j+1],u[j+1]),1)
        g.tube([center-axis*.001,center+d*.005-axis*.003,center+d*.009-axis*.005],[.0016,.00085,.00014],5,0)
    g.tube([center,center+axis*.0045,center+axis*.0072],[.0028,.00235,.0009],9,2)
def inflorescence(seed,c,root,stem,z,angle,fac=1):
    r=random.Random(seed);g=Geo();g.tube(path((0,0,0),(.045,0,.041),(.085,.003,.027),(.146,.013,.012),12),lin(.0027,.00105,12),8)
    for i in range(7):
        t=.35+.65*i/6;a=V((.146*t,.013*t,.027*sin(pi*t)+.012*t));d=V((r.uniform(-.004,.027),(-1)**i*r.uniform(.012,.046),r.uniform(-.032,-.012)));p=a+d
        ps=path(a,a+Z*.012,p+Z*.016,p,7);g.tube(ps,lin(.0014,.00065,7),6)
        flower(g,p,V((r.uniform(-.4,.45),r.uniform(-1,.1),r.uniform(-.86,-.33))),r,i<5)
    o=obj('Inflorescence | reflexed flowers and unopened buds',g.mesh('Cyme | '+str(seed),[bot.CALYX,bot.PETAL,bot.POLLEN]),c,root,stem(z));o.rotation_euler.z=angle;o.scale=(fac,)*3
def berry(c,cluster,name,center,R,stage,seed,ang,bank):
    mesh,sep,apex=fruit_form(seed,stage,bank)
    fruit=obj(name+' | '+stage,mesh,c,cluster,center);fruit.rotation_euler.z=ang;fruit.scale=(R,)*3
    fruit['organ']='berry';fruit['maturity']=stage;fruit['nominal_diameter_mm']=round(2000*R,1)
    calyx=obj('Calyx | '+name,sep,c,fruit)
    return fruit,apex
def fruit_truss(seed,c,root,at,angle,level,bank,hero=False):
    r=random.Random(seed);number=r.choice([4,4,5,5,6]) if level<4 else r.choice([3,4,5])
    if hero:number=[5,6,5,4,4][level]
    cl=obj(f'Truss {level+1:02d}',None,c,root,at);cl.rotation_euler.z=angle
    wg=Geo();dg=Geo()
    gap=r.uniform(.037,.051);l0=r.uniform(.07,.105);incl=r.uniform(.024,.038)
    def mid(t):return V((l0+gap*t,.011*sin(.8*t+seed)+.011*t/number,.020-incl*t-.005*sin(.8*t)))
    ped=path(V((0,0,0)),V((l0*.4,0,.035)),mid(0)-V((.012,0,-.004)),mid(0),8)
    pp=ped+[mid(i/3) for i in range(1,3*number)];rs=lin(.0043,.0010,len(pp));wg.tube(pp,rs,9,0,.027);hairs(wg,pp,rs,r,85)
    stages=[['Deep red','Red','Red','Red','Pink','Pink'],['Red','Red','Pink','Turning','Turning','Breaker'],['Turning','Turning','Breaker','Mature green','Mature green','Immature'],['Mature green','Mature green','Immature','Immature','Immature','Immature'],['Immature']*6]
    stageshift=r.choices([-1,0,1],[1,4,1])[0] if not hero else 0
    for i in range(number):
        ix=max(0,min(5,i+stageshift));stage=stages[level][ix]
        if bank and r.random()<.19 and level in (1,2,3):stage=stages[level-1][min(5,ix+1)]
        R=(.0475-level*.0043)*(1-.047*i)*r.uniform(.89,1.12)
        a=mid(i);sgn=(-1)**i;dx=r.uniform(.004,.023);dy=sgn*r.uniform(.035,.052);drop=r.uniform(.047,.070)*(1-level*.055)
        joint=a+V((dx*.6,dy*.76,-drop*.35))
        top=a+V((dx,dy,-drop))
        rr=r.randrange(1000000);mesh,sep,apex=fruit_form(rr,stage,bank)
        center=top-Z*(R*apex)
        fruit,apex=berry(c,cl,f'Fruit T{level+1:02d}.{i+1:02d}',center,R,stage,rr,r.uniform(0,6),bank)
        fruit['pick_joint_truss_m']=list(joint)
        ps=path(a,a+V((.004,dy*.45,.009)),joint+Z*.008,joint,8);wg.tube(ps,lin(.00255,.0019,8),7);wg.ball(joint,(.00335,.0031,.0034),0,9,6)
        # Distal pedicel is expressed in fruit local coordinates, so it travels with a selected berry.
        inv=Matrix.Rotation(-fruit.rotation_euler.z,3,'Z')
        ps=path(joint,joint+V((.001,dy*.18,-.006)),top+Z*.014,top,8)
        dg=Geo();dg.tube([inv@((p-center)/R) for p in ps],[v/R for v in lin(.00185,.0028,8)],8)
        obj('Pedicel | '+fruit.name.split(' | ')[0],dg.mesh('Distal pedicel',[bot.CALYX]),c,fruit)
    obj('Peduncle | truss and knuckles',wg.mesh('Hairy truss stalk',[bot.STEM,bot.HAIR]),c,cl);return cl
def makeplant(seed,c,name,height=1.86,hero=False,bank=False,wire=2.45,origin=(0,0,0)):
    r=random.Random(seed);root=obj(name,None,c,pos=origin);root['unit']='metre';root['wire_local_z']=wire
    root['architecture_seed']=seed;root['training']='Indeterminate / single leader'
    h=height;px,py=r.uniform(0,6),r.uniform(0,6);leanx,leany=r.uniform(-.09,.09),r.uniform(-.075,.075)
    def stem(z):
        t=z/h
        return V((.026*(sin(2.2*pi*t+px)-sin(px))+.009*sin(8*pi*t)+leanx*t,.027*(sin(3.1*pi*t+py)-sin(py))+.008*sin(8.7*pi*t)+leany*t,z))
    g=Geo();ps=[stem(i*h/82) for i in range(83)];rs=[.0030+.0057*(1-i/82)**.70+.00046*sin(i*.87)**3 for i in range(83)];g.tube(ps,rs,14,0,.075);hairs(g,ps,rs,r,1150 if bank else 2500)
    for i,z in enumerate([.06,.15,.235,.32]):
        a=i*2.39+.4;at=stem(z);d=V((cos(a),sin(a),.22));g.tube([at,at+d*.014,at+d*.020],[.0058,.0053,.0046],9);g.ball(at+d*.020,(.0047,.0046,.0043),2,8,6)
    obj('Leader | fluted stem, hairs and pruning scars',g.mesh('Main leader | '+str(seed),[bot.STEM,bot.HAIR,bot.SCAR]),c,root)
    n=r.randint(15,19);n=18 if hero else n
    phase=r.uniform(-.8,.8)
    for i in range(n):
        t=i/(n-1);z=h*(.179+.793*t+r.uniform(-.010,.010));young=max(0,(t-.72)/.28)
        o=obj(f'Compound leaf {i+1:02d}',leaf_form(r.randrange(1000000),young,bank),c,root,stem(z))
        o.rotation_euler=(r.uniform(-.26,.26),r.uniform(-.18,.14)-young*.67,i*2.39996+phase+r.uniform(-.23,.23))
        scale=r.uniform(.80,1.15)*(1-.27*young)*(1-.11*max(0,(.11-t)/.11));o.scale=(scale,)*3
        if i in (6,12):
            # Axillary lateral with two young compound leaves before pinching.
            a=o.rotation_euler.z+.48;p=stem(z);d=V((cos(a),sin(a),0));q=p+d*.052+Z*.105
            gg=Geo();gg.tube(path(p,p+d*.031+Z*.023,q-d*.004-Z*.028,q,9),lin(.0028,.0011,9),8)
            obj('Axillary side shoot',gg.mesh('Lateral shoot',[bot.STEM]),c,root)
            for j,pt in enumerate([p.lerp(q,.62)+d*.004,q]):
                oo=obj('Axillary young leaf',leaf_form(r.randrange(1000000),.96,bank),c,root,pt);oo.scale=(.38+.22*j,)*3;oo.rotation_euler=(.16,-.47,a+(-1)**j*.7)
    truss_levels=[.305,.455,.603,.752,.892] if (not bank or r.random()>.15) else [.33,.515,.705,.87]
    for i,t in enumerate(truss_levels):
        if bank:t+=r.uniform(-.025,.025)
        a=[-.73,-2.37,-.81,-2.57,-.59][i] if hero else i*2.62+r.uniform(-1,1)+phase
        fruit_truss(seed*19+i*301,c,root,stem(h*t),a,i,bank,hero)
    inflorescence(seed+25,c,root,stem,h*.93,-1.15)
    inflorescence(seed+11,c,root,stem,h*.977,1.67,.72)
    train(seed,c,root,stem,h);return root



