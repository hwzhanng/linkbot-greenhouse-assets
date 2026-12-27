import tempfile,zipfile,subprocess
from pathlib import Path
root=Path.cwd().resolve()
zpath=root/"LinkAgent_番茄温室资产与预览.zip"
with tempfile.TemporaryDirectory(prefix="physics-audit-",dir=root/".build") as d:
    work=Path(d).resolve()
    assert work.parent==(root/".build").resolve()
    with zipfile.ZipFile(zpath) as z:
        for n in z.namelist():
            if n.endswith(".blend"):
                assert (work/n).resolve().is_relative_to(work)
                z.extract(n,work)
    log=root/".build"/"physics_object_audit.log"
    with open(log,"wb") as out:
        result=subprocess.run(["D:/Blander/blender.exe","-b","--factory-startup","--python-exit-code","1","-P",str(root/".build"/"physics_object_audit.py"),"--",str(work)],stdout=out,stderr=subprocess.STDOUT)
    print(log.read_text(encoding='utf-8',errors='replace'))
    result.check_returncode()
