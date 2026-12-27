from pathlib import Path
import hashlib, os, subprocess, tempfile, zipfile
from PIL import Image
root=Path.cwd().resolve()
build=root/".build"
title="LinkAgent_番茄温室资产与预览"
zip_path=root/(title+".zip")
solo="01_独立资产"
whole="02_整合场景"
files={
    f"{solo}/01_番茄植株/LA-017_Tomato_Plant.blend":"assets/LA-017_Tomato_Plant.blend",
    f"{solo}/01_番茄植株/02_Specimen.png":"renders/02_Specimen.png",
    f"{solo}/02_番茄果实库/Tomato_Fruit_Library.blend":"assets/Tomato_Fruit_Library.blend",
    f"{solo}/02_番茄果实库/Fruit_Maturity_Catalogue.png":".build/proofs/Fruit_Maturity_Catalogue.png",
    f"{solo}/03_番茄分拣工作台/Tomato_Sorting_Workstation.blend":"assets/Tomato_Sorting_Workstation.blend",
    f"{solo}/03_番茄分拣工作台/04_Sorting_Workstation.png":"renders/04_Sorting_Workstation.png",
    f"{whole}/LinkAgent_Tomato_Greenhouse.blend":"LinkAgent_Tomato_Greenhouse.blend",
    f"{whole}/renders/01_Greenhouse.png":"renders/01_Greenhouse.png",
    f"{whole}/renders/03_Picking_Workspace.png":"renders/03_Picking_Workspace.png",
    f"{whole}/renders/05_Greenhouse_Sorting.png":"renders/05_Greenhouse_Sorting.png",
}
guide="""LinkAgent 番茄温室 · 交付索引

浏览完整场景
打开「02_整合场景/LinkAgent_Tomato_Greenhouse.blend」。该工程用 Blender 5.2.1 LTS 制作，包含五个可切换的场景。
温室全景、采摘工作区和温室分拣工作台的高清 PNG 位于同目录下的 renders 文件夹。

单独使用模型
「01_独立资产」下的三个子目录分别存放番茄植株、七种成熟度的果实库和番茄分拣工作台。每个子目录均包含一个 .blend 原始工程和一张对应的 PNG 预览。
果实库中的七个资产集合可以分别追加使用。分拣台中央的独立检查果编号为 TS-F021。

预览索引
01_Greenhouse.png              温室全景
02_Specimen.png                LA-017 单株全貌
Fruit_Maturity_Catalogue.png   七种成熟度果实总览
03_Picking_Workspace.png       植株采摘工作区
04_Sorting_Workstation.png     独立分拣工作台
05_Greenhouse_Sorting.png      温室采摘行与分拣工作台
"""
def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').digest()
with tempfile.TemporaryDirectory(prefix="pack-tomato-",dir=build) as tmp:
    stage=Path(tmp).resolve()
    assert stage.parent==build.resolve()
    pending=stage/zip_path.name
    with zipfile.ZipFile(pending,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        z.writestr(title+"/文件索引.txt",guide.replace("\n","\r\n").encode("utf-8-sig"))
        for rel,src in files.items():
            z.write(root/src,title+"/"+rel)
    with zipfile.ZipFile(pending) as z:
        assert z.testzip() is None
        assert len(z.namelist())==len(files)+1
        z.extractall(stage)
    for dst,src in files.items():
        copy=stage/title/dst
        assert sha(copy)==sha(root/src),dst
        if copy.suffix==".png":
            with Image.open(copy) as img:img.verify()
    subprocess.run(["D:/Blander/blender.exe","-b","--factory-startup","--python-exit-code","1","-P",str(build/"pack_check_blender.py"),"--",str(stage/title)],check=True)
    os.replace(pending,zip_path)
print("DELIVERED",zip_path,zip_path.stat().st_size,"bytes")
