from pathlib import Path
import requests,concurrent.futures,hashlib
dest=Path('.build/inputs')
def fetch(arg):
    a,k,res,argfmt,name=arg
    d=requests.get('https://api.polyhaven.com/files/'+a,timeout=25).json()[k][res][argfmt]
    urls=[d['url'],d['url'].replace('dl.polyhaven.org/file/ph-assets/','dl.polyhaven.org/file/ph-assets/')]
    for u in urls:
        try:
            r=requests.get(u,timeout=50);r.raise_for_status()
            assert hashlib.md5(r.content).hexdigest()==d['md5']
            (dest/name).write_bytes(r.content)
            print(name,len(r.content),flush=True);return
        except Exception as e: print(e,flush=True)
with concurrent.futures.ThreadPoolExecutor() as pool:
    list(pool.map(fetch,[('kloofendal_48d_partly_cloudy','hdri','2k','hdr','daylight.hdr'),('dirt_floor','Diffuse','2k','jpg','earth.jpg'),('dirt_floor','nor_gl','2k','jpg','earth_nor.jpg')]))
