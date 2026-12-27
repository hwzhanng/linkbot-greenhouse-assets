from pathlib import Path
d=Path(__file__).resolve().parent
def change(name,pairs):
    p=d/name;s=p.read_text(encoding='utf-8-sig')
    for a,b in pairs:
        assert a in s,a
        s=s.replace(a,b)
    p.write_text(s,encoding='utf-8')
change('specimen.py',[
("(.041,.054,.040),(.099,.116,.091),1.7", "(.016,.027,.020),(.032,.045,.034),.68"),
("world(.19)","world(.12)"),
("330,2.1,(1,.90,.76),studio,'RECTANGLE',2.9","285,1.25,(1,.92,.81),studio,'RECTANGLE',2.7"),
("130,1.65,(.83,.91,1)","65,2.35,(.83,.91,1)"),
("365,1.4,(1,.94,.75)","235,1.5,(1,.94,.80)"),
("(.67,-4.0,1.25),(0,0,1.07),66","(.67,-4.0,1.27),(0,0,1.068),60.0"),
("render(cam,(710,960)","render(cam,(770,1040)"),
])
change('botany.py',[
("(.251,.014,.007),(.475,.038,.013),(.323,.044,.013)","(.200,.010,.004),(.49,.047,.013),(.324,.054,.016)"),
("(.188,.009,.004),(.38,.022,.008),(.253,.030,.012)","(.154,.006,.003),(.405,.031,.009),(.253,.033,.009)"),
("(.384,.069,.019),(.614,.180,.042),(.252,.176,.043)","(.357,.046,.013),(.660,.194,.038),(.205,.194,.031)"),
("[(.60,(0,0,0)),(.78,(.24,.24,.24))]","[(.62,(0,0,0)),(.75,(.58,.58,.58))]"),
("min(1,v*1.32+.018)","min(1,v*1.22+.052)"),
("(.18,(.28,.28,.28)),(.82,(.46,.46,.46))","(.18,(.30,.30,.30)),(.82,(.49,.49,.49))"),
("micro,.17,.000060","micro,.29,.000105"),
("default_value=.16;b.inputs['Coat Roughness'].default_value=.26","default_value=.105;b.inputs['Coat Roughness'].default_value=.30"),
("h=r.uniform(.82,.99)","h=r.uniform(.75,1.06)"),
("amp=r.uniform(.040,.098)","amp=r.uniform(.040,.118)"),
("z=h*(cos(t)-.198","z=h*(cos(t)-.235"),
("length=r.uniform(.49,.87);lift=r.uniform(-.10,.28);curl=r.uniform(-.24,.30);width=r.uniform(.072,.135)","length=r.uniform(.54,.90);lift=r.uniform(-.105,.38);curl=r.uniform(-.15,.20);width=r.uniform(.082,.147)"),
("    return g.mesh('Berry | '","""    if stage in ('Red','Deep red','Turning','Pink') and seed%3!=1:
        for i in range(r.randint(4,9)):
            ang=r.uniform(0,2*pi);reach=r.uniform(.21,.46);start=r.uniform(.055,.13)
            pts=[]
            for j in range(9):
                t=j/8;u=start+t*reach;da=.035*sin(t*pi*1.8+i)+.021*sin(t*pi*4)
                pts.append(surface(u,ang+da)+Z*.0020)
            g.tube(pts,[.0013+.0019*sin(pi*j/8) for j in range(9)],4,1)
    return g.mesh('Berry | '"""),
])
change('cultivation.py',[("h-.005+.002*sin(pi*u)+r.uniform(-.002,.002)","h-.010+.0025*sin(pi*u)+r.uniform(-.002,.002)"),("z=-.009-.008","z=-.0135-.008"),("(-opening,h),(-span+.008,h-.008)","(-opening,h+.002),(-span+.008,h-.003)"),("(span-.009,h-.008)","(span-.009,h-.003)")])

