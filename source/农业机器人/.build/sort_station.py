from sort_parts import *

DECK=.925
def frame(c,p,m):
    a=part;b=m['frame'];ss=m['ss'];met=m['metal']
    for i,(x,y) in enumerate([(x,y) for x in [-.935,.935] for y in [-.322,.322]],1):
        key=f'F{i:02d}'
        a(key+' post | painted square steel',(x,y,.485),(.047,.047,.747),b,c,p,.004)
        a(key+' telescoping insert',(x,y,.114),(.036,.036,.099),m['ss2'],c,p,.002)
        turned(key+' anti-slip foot',(x,y,0),Z,[(0,.035),(.004,.040),(.012,.040),(.023,.032),(.025,.022)],m['black'],c,p)
        turned(key+' adjustable spindle',(x,y,.024),Z,[(0,.012),(.010,.012),(.012,.008),(.071,.008)],met,c,p,24)
        thread=[(x+.0081*cos(t),y+.0081*sin(t),.034+t/(2*pi)*.0032) for t in lin(0,8*2*pi,89)]
        rod(key+' visible spindle thread',thread,.00063,met,c,p,6)
        turned(key+' locknut',(x,y,.066),Z,[(0,.013),(.002,.015),(.009,.015),(.011,.013)],met,c,p,6)
        a(key+' upper corner plate',(x,y,.844),(.105,.078,.009),m['ss2'],c,p,.002)
        for k in [-1,1]:bolt(key+' flange screw '+str(k),(x+k*.036,y,.8485),Z,.0068,met,c,p)
        sg=1 if x>0 else -1
        bar(key+' knee brace',(x,y,.675),(x-sg*.195,y,.844),.026,.026,b,c,p)
        for xx,zz in [(x,.735),(x-sg*.074,.829)]:
            bolt(key+f' brace bolt {zz:.2f}',(xx,y+(.025 if y>0 else -.025),zz),(0,1 if y>0 else -1,0),.007,met,c,p)
    for y,tag in [(-.332,'front'),(.332,'rear')]:a('F10 '+tag+' longitudinal bearer',(0,y,.859),(1.93,.047,.064),b,c,p,.004)
    for x,tag in [(-.943,'left'),(.943,'right')]:
        a('F11 '+tag+' end bearer',(x,0,.859),(.044,.67,.063),b,c,p,.004)
        a('F12 '+tag+' low end stretcher',(x,0,.251),(.033,.64,.037),b,c,p,.002)
    a('F13 rear low stretcher',(0,.328,.251),(1.89,.036,.038),b,c,p,.003)
    for x in [-.56,.0,.56]:a('F14 deck saddle '+str(x),(x,0,.877),(.036,.66,.024),m['ss2'],c,p,.002)
    # The return-crate rack occupies one bay only, leaving the operator leg space.
    a('F15 rack upright',(-.33,.326,.543),(.032,.03,.551),b,c,p,.003)
    a('F16 rack crossbar',(-.34,0,.254),(.035,.665,.035),b,c,p,.003)
    bar('F17 return rack diagonal',(-.34,-.307,.252),(-.34,.324,.477),.024,.024,b,c,p)
    for j,y in enumerate([-.266,-.088,.088,.266]):
        a(f'F18 return shelf slat {j+1}',(-.637,y,.274),(.64,.039,.017),m['ss2'],c,p,.004)
    a('F19 return shelf stop',(-.938,0,.299),(.012,.54,.044),m['ss2'],c,p,.003)
    flat('D01 304 steel deck',(0,0,DECK-.034),2.12,.87,.034,.029,ss,c,p,.005)
    for y,tag in [(-.425,'front'),(.425,'rear')]:
        a('D02 folded '+tag+' fascia',(0,y,.891),(2.052,.010,.053),m['ss2'],c,p,.0025)
    for x,tag in [(-1.05,'left'),(1.05,'right')]:a('D03 folded '+tag+' end return',(x,0,.892),(.012,.798,.051),m['ss2'],c,p,.002)
    # Metal fascia ID is read from the working side.
    plate=a('D04 model plate',(-.686,-.437,.895),(.378,.0025,.041),m['frame'],c,p,.0011)
    textpart('D05 machine identification','LINKAGENT   /   TS-01',(-.686,-.4386,.895),.026,m['ivory'],c,p)
    for x in [-.86,-.511]:bolt('D06 data plate rivet '+str(x),(x,-.4384,.895),(0,-1,0),.0031,met,c,p)
    # A restrained set of marks cut into the rear edge indicates the dry work zone.
    molded('U01 empty harvest lug',(-.643,-.015,.283),.55,.39,.176,m['lug'],c,p,True)

def receiving(c,p,m):
    w=.455;d=.710
    vals=[(w-.025,d-.030,.037,.001),(w-.018,d-.024,.038,.004),(w-.007,d-.008,.043,.062),(w,d,.045,.065),(w-.005,d-.005,.044,.069),(w-.014,d-.014,.042,.069),(w-.018,d-.018,.041,.064),(w-.027,d-.034,.033,.008),(w-.036,d-.041,.030,.005)]
    g=Geo();rr=[]
    for ww,dd,rad,z in vals:
        row=[]
        outline=rounded_rect(ww,dd,rad,13)
        samples=[]
        for k,first in enumerate(outline):
            last=outline[(k+1)%len(outline)]
            steps=14 if math.dist(first,last)>.09 else 1
            samples.extend([(first[0]+(last[0]-first[0])*t/steps,first[1]+(last[1]-first[1])*t/steps) for t in range(steps)])
        for x,y in samples:
            fa=min(1,max(0,(x-.13)/.070))*min(1,max(0,(.325-abs(y))/.065))
            row.append(g.pt((x,y,z*(1-.86*fa) if z>.018 else z)))
        rr.append(row)
    g.face(reversed(rr[0]))
    for a,b in zip(rr,rr[1:]):
        for j in range(len(a)):k=(j+1)%len(a);g.face((a[j],a[k],b[k],b[j]))
    g.face(rr[-1])
    pan=obj('R01 incoming tray | lowered discharge lip',g.mesh('Deep drawn receiving pan',[m['ss2']],False),c,p,(-.796,0,DECK))
    edges(pan,.0013)
    liner=flat('R02 removable impact liner',(0,0,.0056),.412,.661,.0055,.028,m['line'],c,pan,.0011)
    for yy in [-.295,.295]:
        bar('R03 roller channel '+str(yy),(-.586,yy,DECK+.007),(-.298,yy,DECK+.001),.022,.022,m['ss2'],c,p)
        for xx in [-.553,-.332]:bolt('R04 channel fixing '+str((xx,yy)),(xx,yy,DECK+.0105),Z,.0059,m['metal'],c,p)
    for i in range(8):
        x=-.564+i*.0366;z=DECK+.011-i*.00078
        turned(f'R05 spindle {i+1:02d}',(x,-.308,z),(0,1,0),[(0,.0048),(.616,.0048)],m['metal'],c,p,14)
        turned(f'R06 passive roller {i+1:02d}',(x,-.279,z),(0,1,0),[(0,.011),(.003,.0156),(.006,.016),(.552,.016),(.555,.0156),(.558,.011)],m['roller'],c,p,36)
        for yy in [-.287,.287]:
            turned(f'R07 bearing {i+1:02d} {yy:+.2f}',(x,yy-.004,z),(0,1,0),[(0,.008),(.008,.008)],m['black'],c,p,16)
    return pan,liner

def task_light(c,p,m):
    a=part;x=-.287;y=.344
    flat('L01 mast foot',(x,y,DECK),.112,.102,.008,.013,m['ss2'],c,p)
    for dx in [-.037,.037]:
        for dy in [-.028,.028]:bolt('L02 foot fixing '+str((dx,dy)),(x+dx,y+dy,DECK+.008),Z,.006,m['metal'],c,p)
    a('L03 lamp upright',(x,y,1.191),(.035,.040,.505),m['ss2'],c,p,.003)
    a('L04 adjustable inner column',(x,y,1.457),(.027,.031,.164),m['ss'],c,p,.002)
    a('L05 clamp housing',(x,y,1.421),(.049,.052,.044),m['frame'],c,p,.004)
    turned('L06 clamping knob',(x-.025,y,1.418),(-1,0,0),[(0,.008),(.008,.008),(.011,.016),(.019,.016),(.021,.014)],m['black'],c,p,12)
    bar('L07 forward lamp arm',(x,y,1.527),(x,.144,1.527),.028,.027,m['ss2'],c,p)
    a('L08 sealed luminaire',(.044,.144,1.519),(.711,.081,.042),m['frame'],c,p,.009)
    for j,xx in enumerate([-.311,.399]):
        a('L09 end cap '+str(j),(xx,.144,1.519),(.010,.081,.042),m['black'],c,p,.004)
    flat('L10 opal diffuser',(.044,.144,1.493),.675,.061,.0065,.012,m['lens'],c,p,.001)
    a('L11 sealed rocker surround',(.304,.1023,1.517),(.042,.005,.019),m['black'],c,p,.0022)
    sw=a('L12 lamp rocker',(.304,.0988,1.518),(.033,.005,.013),m['frame'],c,p,.0014);sw.rotation_euler.x=.12
    a('L13 indicator',(.307,.0958,1.52),(.009,.0008,.0025),m['amberlight'],c,p,.00035)
    # Rear-mounted sealed DC pack and routed low-voltage lead.
    a('L14 battery mounting bracket',(-.349,.351,.789),(.223,.035,.122),m['ss2'],c,p,.004)
    a('L15 removable lamp battery',(-.349,.381,.780),(.198,.063,.103),m['frame'],c,p,.008)
    a('L16 battery retaining latch',(-.349,.415,.808),(.044,.007,.025),m['metal'],c,p,.003)
    a('L17 upper cable grommet',(x,.364,1.384),(.012,.009,.014),m['black'],c,p,.003)
    pts=path((-.253,.38,.785),(-.211,.40,.783),(-.226,.387,.843),(x,.376,.863),13)
    pts+=path(pts[-1],(x-.009,.38,1.02),(x-.003,.374,1.30),(x,.367,1.384),21)[1:]
    rod('L18 DC supply cable',pts,.0036,m['black'],c,p,12)
    for zz in [1.003,1.24]:a('L19 lead clip '+str(zz),(x,.366,zz),(.017,.012,.009),m['black'],c,p,.002)
    l=bpy.data.lights.new('L20 inspection task light','AREA');l.energy=5.2;l.color=(.97,1,.965);l.shape='RECTANGLE';l.size=.665;l.size_y=.058
    obj('L20 inspection light source',l,c,p,(.044,.144,1.491))

def inspection(c,p,m):
    pad=flat('I01 removable inspection mat',(.035,-.030,DECK),.650,.592,.009,.043,m['pad'],c,p,.002)
    focus=obj('I02 single-fruit working origin',None,c,p,(.053,-.073,DECK+.009));focus['clear_disc_diameter_m']=.48
    # Encapsulated ripeness reference at the back of the work zone.
    strip=flat('I03 washable maturity reference',(.035,.326,DECK+.0004),.483,.060,.0035,.007,m['ivory'],c,p,.0007)
    textpart('I04 reference legend','RIPENESS',(-.173,.326,DECK+.0041),.0165,m['ink'],c,p,(0,0,0),False)
    sw=[('MG',(.32,.42,.145)),('BR',(.55,.48,.205)),('TR',(.65,.32,.11)),('PK',(.65,.20,.145)),('LR',(.59,.10,.056)),('RD',(.37,.036,.020))]
    for i,(tag,rgb) in enumerate(sw):
        x=-.065+i*.057;ma=material('TS | reference '+tag,rgb,.56)[0]
        flat('I05 colour chip '+tag,(x,.331,DECK+.004),.050,.018,.0006,.002,ma,c,p,.00015)
        textpart('I06 reference code '+tag,tag,(x,.312,DECK+.0043),.009,m['ink'],c,p,(0,0,0))
    return pad

def outlets(c,p,m):
    outs=[]
    for j,(tag,col,y) in enumerate([('RIPE','tomato',-.267),('TURNING','amber',0),('GREEN','leaf',.267)]):
        x=.721;rise=.014*j
        if rise:
            for off in [-.200,.200]:
                flat(f'G{j+1} seat {off:+.2f}',(x+off,y,DECK),.065,.202,rise,.008,m['ss2'],c,p)
        binobj=molded(f'G{j+1} removable grade bin | '+tag,(x,y,DECK+rise),.594,.238,.072,m['bin'],c,p)
        for off in [-.235,.235]:
            a=part(f'G{j+1} retaining stop {off:+.2f}',(x+off,y-.118,DECK+.007),(.068,.008,.014),m['ss2'],c,p,.002)
        # The left corner of the front lip carries a moulded, washable grade clip.
        name=f'G{j+1} ';br=part(name+'label clip',(-.168,-.120,.057),(.176,.008,.039),m['frame'],c,binobj,.003)
        part(name+'colour band',(-.243,-.1245,.057),(.016,.001,.027),m[col],c,binobj,.00045)
        textpart(name+'grade ID',tag,(-.154,-.1248,.058),.022,m['ivory'],c,binobj)
        outs.append(binobj)
    return outs


