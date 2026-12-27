"""Paint a leaf-space reticulate vascular map. +Y is the blade tip."""
import numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter, zoom
from pathlib import Path
import random,math
dest=Path(__file__).resolve().parent/'inputs'
for variant in range(4):
    gen=np.random.default_rng(133+variant); rng=random.Random(773+variant)
    W,H=512,1024
    rib=Image.new('L',(W,H)); draw=ImageDraw.Draw(rib)
    def line(pts,v,width):
        draw.line([(int(x*(W-1)),int((1-y)*(H-1))) for x,y in pts],fill=v,width=width)
    def main(t): return .5+.012*math.sin(5*t+variant)*math.sin(math.pi*t)
    for sign in [-1,1]:
        levels=np.linspace(-.12,.98,12)+gen.uniform(-.018,.018,12)
        for n,base in enumerate(levels):
            rise=rng.uniform(.12,.22)
            def coord(f): return (main(max(0,min(1,base)))+sign*.53*f, base+rise*(f*.72+f*f*.28)+.008*math.sin(f*7+n)*f)
            pts=[coord(f) for f in np.linspace(0,1,41)]
            for j in range(40):
                line(pts[j:j+2],int(177-80*j/40),max(1,round(4.5*(1-j/40))))
            for j in range(2,12):
                f=j/13+rng.uniform(-.015,.015)
                x,y=coord(f)
                for side in (-1,1):
                    dx=sign*rng.uniform(.064,.13)*(1-.5*f)
                    dy=(.043 if side==1 else -.017)*rng.uniform(.7,1.5)
                    line([(x,y),(x+dx*.4,y+dy*.26),(x+dx*.75,y+dy*.7),(x+dx,y+dy)],rng.randint(44,83),rng.choice([1,1,2]))
                    for h in (.4,.7):
                        line([(x+dx*h,y+dy*h),(x+dx*(h+.3),y+dy*h+.018*side)],rng.randint(25,53),1)
    for i in range(120):
        t=i/120;line([(main(t),t),(main((i+1)/120),(i+1)/120)],int(232-63*t),max(1,int(9*(1-t)**.65)))
    def noise(n):
        h=n*2; return zoom(gen.normal(0,1,(h,n)),(H/h,W/n),order=1)
    veins=np.asarray(rib,dtype=float)/255
    veins=gaussian_filter(veins,.55)
    tissue=noise(4)*.42+noise(12)*.29+noise(32)*.19+noise(85)*.11+noise(150)*.055
    # Areoles form a fine network inside each panel between secondary veins.
    from scipy.spatial import cKDTree
    pts=gen.random((2000,2))*[W,H]
    gy,gx=np.mgrid[0:H,0:W]; dd=cKDTree(pts).query(np.stack((gx,gy),axis=-1),k=2)[0]
    lace=np.exp(-((dd[:,:,1]-dd[:,:,0])/1.25)**2)*(.24+.20*(1+tissue))
    vascular=np.clip(veins+lace*.24,0,1)
    m=np.clip(.48+tissue*.21+vascular*.62,0,1)
    relief=np.clip(.40+tissue*.095+vascular*.42+gen.normal(0,.014,(H,W)),0,1)
    for k,a in [('pigment',m),('relief',relief)]:
        Image.fromarray((a*255).astype('uint8')).save(dest/f'blade_{variant}_{k}.png')
