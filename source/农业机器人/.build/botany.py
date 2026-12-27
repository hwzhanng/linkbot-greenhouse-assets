from base import *
import base
def plant_materials():
    global STEM,HAIR,LEAVES,CALYX,PETAL,POLLEN,SCAR,TWINE,CLIP,COIR,FRUIT
    STEM=organic('Phloem | ribbed olive stem',(.060,.102,.021),(.235,.322,.061),112,.69)
    HAIR=material('Trichomes | silver sage',(.40,.46,.28),.79)[0]
    CALYX=organic('Calyx | hooked sepals',(.032,.075,.016),(.129,.219,.039),195,.65)
    PETAL=organic('Corolla | cadmium yellow',(.57,.218,.007),(.99,.67,.029),420,.49)
    POLLEN=organic('Anther cone | pollen',(.64,.23,.008),(.99,.54,.022),900,.76)
    SCAR=organic('Cork | abscission and blossom scar',(.078,.037,.012),(.28,.168,.071),650,.8)
    TWINE=organic('Trellis twine | ecru braided PP',(.38,.35,.23),(.74,.71,.55),350,.78)
    CLIP=material('Training clips | frosted polypropylene',(.45,.46,.34),.41)[0]
    COIR=organic('Coir | damp coconut fibre',(.019,.009,.003),(.145,.067,.022),56,.9,.0017)
    LEAVES=[]
    for j in range(4):
        m,b=material(f'Leaflet {j+1} | mesophyll and veins',(.052,.128,.022),.59)
        pigment=tex(m,f'blade_{j}_pigment.png',True); relief=tex(m,f'blade_{j}_relief.png',True)
        k=[.86,1.03,.94,1.11][j]
        shades=[(.14,(.013,.035,.008)),(.43,(.030,.079,.015)),(.62,(.063,.135,.024)),(.86,(.175,.247,.065))]
        color=ramp(m,pigment.outputs[0],[(n,tuple(v*k for v in col)) for n,col in shades]);link(m,color,b.inputs['Base Color'])
        b.inputs['Sheen Weight'].default_value=.095;b.inputs['Specular IOR Level'].default_value=.30
        bump(m,b,relief.outputs[0],.32,.00042)
        trans=node(m,'ShaderNodeBsdfTranslucent');link(m,color,trans.inputs[0])
        mix=node(m,'ShaderNodeMixShader');mix.inputs[0].default_value=.19;link(m,b.outputs[0],mix.inputs[1]);link(m,trans.outputs[0],mix.inputs[2]);link(m,mix.outputs[0],m.node_tree.nodes.get('Material Output').inputs[0])
        LEAVES.append(m)
    FRUIT=fruit_materials()
def hairs(g,ps,rs,rng,count,mat=1,mult=1):
    for _ in range(count):
        t=rng.random()*(len(ps)-1);i=min(len(ps)-2,int(t));f=t-i
        axis=(ps[i+1]-ps[i]).normalized();u=axis.cross(Z if abs(axis.z)<.9 else V((1,0,0))).normalized();v=axis.cross(u)
        ang=rng.random()*2*pi;rad=u*cos(ang)+v*sin(ang);start=ps[i].lerp(ps[i+1],f)+rad*(rs[i]*(1-f)+rs[i+1]*f)
        reach=rng.uniform(.0007,.0024)*mult;end=start+rad*reach+axis*rng.uniform(-.0003,.0010)
        g.tube([start,end],[rng.uniform(.000035,.000075)*mult,.000012],3,mat)
def sprig(seed,youth=0):
    r=random.Random(seed);g=Geo()
    L=r.uniform(.285,.386)*(1-.42*youth);rise=r.uniform(.07,.135)*(1-.35*youth);fall=r.uniform(-.120,.025)+.07*youth;side=r.uniform(-.078,.078)
    def spine(t):return V((L*t,side*t*t+.009*sin(pi*1.75*t),rise*sin(pi*t)+fall*t*t))
    ps=[spine(i/23) for i in range(24)];rs=lin(.0041*(1-.30*youth),.00065,24);g.tube(ps,rs,10,4,.045);hairs(g,ps,rs,r,120,5)
    def blade(p,angle,length,width,droop,roll,mat):
        f=V((cos(angle),sin(angle),0));s=V((-f.y,f.x,0));phase=r.uniform(0,6);sweep=r.uniform(-.15,.15)*length
        bend=r.uniform(.1,.26)*length;freq=r.uniform(6,8.5);flank=r.uniform(0,pi);torsion=r.uniform(-.37,.37)
        def centre(t):return p+f*length*t+s*sweep*t*t+Z*(bend*sin(t*pi)+droop*t**1.7)
        surf=[]
        for sideidx in (0,1):
            rows=[]
            for i in range(44):
                t=i/43;row=[];shape=max(.003,(sin(pi*t)**.76)*(1.20-.50*t))
                for j in range(9):
                    u=(j-4)/4;sgn=1 if u>0 else -1
                    # Broad lateral lobules and smaller pointed, irregular marginal teeth.
                    broad=1+.14*sin(5.7*pi*t+sgn*.51+flank)+.10*sin(9.4*pi*t+sgn*.93+phase)
                    teeth=(.5+.5*sin(2*pi*freq*t+sgn*.72+phase))**2
                    w=width*shape*(broad+(.185*teeth-.06)*abs(u)**2)*(1+.08*sgn*sin(2.2*pi*t+phase))
                    offset=u*w;tilt=roll+torsion*(t-.4)+.09*sin(5*t+phase)
                    ribbing=.048*w*cos(2*pi*(6.5*t-.95*abs(u))+phase)*abs(u)
                    rip=.095*w*sin(16*t+phase+sgn*.8)*abs(u)**2
                    xyz=centre(t)+s*offset+Z*(offset*sin(tilt)-w*.15*abs(u)**.72+ribbing+rip-.00025*sideidx)
                    row.append(g.pt(xyz,((u+1)/2,t)))
                rows.append(row)
            for a,b in zip(rows,rows[1:]):
                for j in range(8):
                    face=(a[j],b[j],b[j+1],a[j+1]);g.face(face if sideidx==0 else reversed(face),mat)
            surf.append(rows)
        top,bot=surf
        rim=lambda rr:rr[0]+[q[-1] for q in rr[1:]]+list(reversed(rr[-1][:-1]))+[q[0] for q in reversed(rr[1:-1])]
        a,b=rim(top),rim(bot)
        for i in range(len(a)):j=(i+1)%len(a);g.face((a[i],a[j],b[j],b[i]),mat)
    pairs=r.choice([3,4,4,5]) if youth<.6 else 3
    base_mat=r.randrange(4)
    for i in range(pairs):
        f=.18+i*(.69/(pairs-1))
        for sign in [-1,1]:
            t=f+r.uniform(-.025,.025)
            a=sign*r.uniform(.78,1.33)+side*.7
            leaf_len=L*(.26+.16*sin(pi*(i+.6)/(pairs+.8)))*r.uniform(.9,1.17)
            w=leaf_len*r.uniform(.21,.30);pet=r.uniform(.012,.027)*(1-.3*youth)
            start=spine(t);foot=start+V((cos(a)*pet,sin(a)*pet,r.uniform(-.002,.01)))
            g.tube([start,foot],[.0015,.00078],6,4)
            blade(foot,a,leaf_len,w,r.uniform(-.078,.012)*(1-.5*youth),r.uniform(-.6,.6),base_mat if r.random()<.8 else r.randrange(4))
        if i<pairs-1:
            for sign in [-1,1]:
                if r.random()<.14:continue
                t=f+.075+r.uniform(-.018,.018);a=sign*r.uniform(1.02,1.65)
                ll=L*r.uniform(.09,.17);blade(spine(t),a,ll,ll*r.uniform(.26,.34),r.uniform(-.019,.015),r.uniform(-.45,.45),base_mat)
    endlen=L*r.uniform(.31,.44)
    blade(spine(.98),r.uniform(-.23,.23),endlen,endlen*.28,r.uniform(-.065,-.014),r.uniform(-.4,.4),base_mat)
    return g.mesh(f'Compound leaf | form {seed}',LEAVES+[STEM,HAIR],True,True)
def fruit_materials():
    # Diffuse measurements in linear space. Shoulder and ground colours vary independently.
    palette={
      'Immature':((.098,.180,.029),(.227,.326,.068),(.029,.094,.017)),
      'Mature green':((.144,.235,.041),(.345,.390,.088),(.055,.145,.023)),
      'Breaker':((.294,.182,.045),(.540,.295,.071),(.116,.202,.032)),
      'Turning':((.357,.046,.013),(.660,.194,.038),(.205,.194,.031)),
      'Pink':((.339,.032,.018),(.569,.091,.035),(.403,.128,.038)),
      'Red':((.200,.010,.004),(.49,.047,.013),(.324,.054,.016)),
      'Deep red':((.154,.006,.003),(.405,.031,.009),(.253,.033,.009))}
    mats={}
    for name,(a,bcol,c) in palette.items():
        m,b=material('Pericarp | '+name,bcol,.37);tc=node(m,'ShaderNodeTexCoord');uv=tc.outputs['Generated']
        sep=node(m,'ShaderNodeSeparateXYZ');link(m,uv,sep.inputs[0])
        n=noise(m,uv,4.8,5);basecol=ramp(m,n,[(.16,a),(.82,bcol)])
        sh=calc(m,'ADD',sep.outputs['Z'],calc(m,'MULTIPLY',noise(m,uv,3.2),.32))
        factor=ramp(m,sh,[(.76,(0,0,0)),(.99,(.86,.86,.86))])
        mx=node(m,'ShaderNodeMixRGB');link(m,factor,mx.inputs[0]);link(m,basecol,mx.inputs[1]);mx.inputs[2].default_value=rgba(c)
        pock=noise(m,uv,155,2);fleck=ramp(m,pock,[(.62,(0,0,0)),(.75,(.58,.58,.58))])
        dust=node(m,'ShaderNodeMixRGB');link(m,fleck,dust.inputs[0]);link(m,mx.outputs[0],dust.inputs[1]);dust.inputs[2].default_value=rgba(tuple(min(1,v*1.22+.052) for v in bcol));link(m,dust.outputs[0],b.inputs['Base Color'])
        rough=ramp(m,noise(m,uv,27,3),[(.18,(.30,.30,.30)),(.82,(.49,.49,.49))]);link(m,rough,b.inputs['Roughness'])
        micro=calc(m,'ADD',pock,calc(m,'MULTIPLY',noise(m,uv,23,4),.75));bump(m,b,micro,.29,.000105)
        b.inputs['Coat Weight'].default_value=.105;b.inputs['Coat Roughness'].default_value=.30;b.inputs['Subsurface Weight'].default_value=.047;b.inputs['Subsurface Scale'].default_value=.0019
        mats[name]=m
    return mats
def pomology(seed,stage):
    r=random.Random(seed);g=Geo();sepals=Geo();R=1.0
    lobes=r.randint(5,9);phase=r.random()*pi;h=r.uniform(.75,1.06);w=r.uniform(.95,1.055);amp=r.uniform(.040,.118);asym=r.uniform(.016,.043)
    def surface(t,a):
        wave=cos(lobes*a+phase+.18*sin(2*t+a))+.22*cos((lobes+1)*a-phase)
        profile=sin(t)*(1+.085*cos(t)+amp*wave*(.24+.76*abs(cos(t))**1.55)+asym*cos(2*a-phase)+.018*sin(3*a+.6*t))
        z=h*(cos(t)-.235*exp(-(t/.255)**2)+.044*exp(-((pi-t)/.19)**2))+.031*wave*exp(-((t-.42)/.41)**2)*sin(t)+.015*sin(a+phase)*sin(t)
        return V((w*profile*cos(a)+.022*sin(t)**2,profile*sin(a),z))
    rings=[];n=80;hrows=44
    for i in range(1,hrows):rings.append([g.pt(surface(pi*i/hrows,2*pi*j/n)) for j in range(n)])
    cap=g.pt(surface(0,0));end=g.pt(surface(pi,0))
    for j in range(n):
        k=(j+1)%n;g.face((cap,rings[0][j],rings[0][k]));g.face((end,rings[-1][k],rings[-1][j]))
        for a,b in zip(rings,rings[1:]):g.face((a[j],b[j],b[k],a[k]))
    # A corked blossom-end scar follows the slightly indented blossom pole.
    p=surface(pi,0);g.ball(p-Z*.002,(.032,.021,.007),1,12,5)
    for i in range(4):
        a=r.uniform(0,2*pi);q=V((cos(a),sin(a),0));g.tube([p,p+q*r.uniform(.038,.064)-Z*.002],[.007,.0014],5,1)
    apex=surface(0,0);lob=r.randint(5,7)
    for i in range(lob):
        a=(i+r.uniform(-.13,.13))*2*pi/lob+phase;F=V((cos(a),sin(a),0));B=V((-F.y,F.x,0))
        length=r.uniform(.54,.90);lift=r.uniform(-.105,.38);curl=r.uniform(-.15,.20);width=r.uniform(.082,.147)
        rows=[]
        for j in range(15):
            t=j/14;rad=length*t;theta=math.asin(min(.92,rad/1.08));sz=surface(theta,a).z
            center=F*rad+B*(curl*t*t)+Z*(sz+.023+.025*sin(pi*t)+lift*t**3)
            ww=width*(1-t)**.89*(.68+.56*sin(pi*t));rows.append([sepals.pt(center+B*(u*ww)+Z*((1-abs(u))*.026*(1-t)-.013*abs(u)*sin(pi*t))) for u in (-1,0,1)])
        for a0,b0 in zip(rows,rows[1:]):
            for j in range(2):sepals.face((a0[j],b0[j],b0[j+1],a0[j+1]))
        rib=[V(sepals.v[q[1]]) for q in rows];sepals.tube(rib,lin(.015,.0018,len(rib)),5)
    sepals.ball(apex+Z*.019,(.125,.129,.050),0,14,7)
    if stage in ('Red','Deep red','Turning','Pink') and seed%3!=1:
        for i in range(r.randint(4,9)):
            ang=r.uniform(0,2*pi);reach=r.uniform(.21,.46);start=r.uniform(.055,.13)
            pts=[]
            for j in range(9):
                t=j/8;u=start+t*reach;da=.035*sin(t*pi*1.8+i)+.021*sin(t*pi*4)
                pts.append(surface(u,ang+da)+Z*.0020)
            g.tube(pts,[.0013+.0019*sin(pi*j/8) for j in range(9)],4,1)
    return g.mesh('Berry | '+str(seed),[FRUIT[stage],SCAR]),sepals.mesh('Stellate calyx | '+str(seed),[CALYX]),apex.z


