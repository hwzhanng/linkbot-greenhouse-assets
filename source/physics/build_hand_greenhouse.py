"""Bake nonlinear native contact shells per plant. Compose them over the lightweight greenhouse."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import multiprocessing
from pathlib import Path
from tempfile import TemporaryDirectory
from pxr import Sdf, Usd, UsdPhysics
from soft_fruit import activate_fruits, initial_exclusions

HERE=Path(__file__).resolve().parent
SCENES=HERE/"scenes"
BASE=SCENES/"greenhouse.usda"
STAGE=None
PAIRS=None

def setup():
    global STAGE,PAIRS
    STAGE=Usd.Stage.Open(str(BASE))
    PAIRS=initial_exclusions(STAGE)

def bake(job):
    site,ids,output=job
    layer=STAGE.GetSessionLayer()
    STAGE.SetEditTarget(layer)
    active=activate_fruits(STAGE,"/Greenhouse",ids,source_pairs=PAIRS,render_data=False)
    assert len(active)==len(ids) and all(len(a["paths"])==26 for a in active.values())
    assert layer.Export(str(Path(output)/(site+".usdc")))
    layer.Clear()
    return len(active)

def run(workers):
    records=json.loads((HERE/"build/canopy_organs.json").read_text())
    groups=defaultdict(list)
    for value in records.values():
        if value["kind"]=="Fruit":
            groups[value["plant"]].append(value["id"])
    groups["Station"]=list(json.loads((HERE/"build/sorting.json").read_text())["bodies"])
    # Versioned layers keep the published entry usable during an interrupted rebuild.
    version=sha256()
    for path in [BASE,HERE/"soft_fruit.py",HERE/"fruit_contact.py",HERE/"fruit_elasticity.json",
                 HERE/"build/canopy_templates.npz",HERE/"build/sorting.npz",HERE/"build/canopy_organs.json",
                 HERE/"build/sorting.json",HERE/"build/canopy_contact_bounds.npz",SCENES/"canopy_physics.usdc",
                 SCENES/"sorting.usdc",Path(__file__)]:
        version.update(path.read_bytes())
    folder=SCENES/("hand_contact_"+version.hexdigest()[:12]);folder.mkdir(exist_ok=True)
    entry=SCENES/"greenhouse_hand.usda"
    with TemporaryDirectory(dir=SCENES,prefix=".hand_build_") as tmp:
        jobs=[(name,ids,tmp) for name,ids in sorted(groups.items()) if not (folder/(name+".usdc")).exists()]
        with ProcessPoolExecutor(workers,mp_context=multiprocessing.get_context("spawn"),initializer=setup) as pool:
            for (site,_,_),count in zip(jobs,pool.map(bake,jobs)):
                (Path(tmp)/(site+".usdc")).replace(folder/(site+".usdc"))
                print(site,count,flush=True)
        # Initially intersecting fruits across two plants also need shell-to-shell filtering.
        import numpy as np
        stage=Usd.Stage.CreateNew(str(Path(tmp)/"cross.usdc"))
        with np.load(HERE/"build/canopy_contact_bounds.npz") as src:
            cross=[(str(a),str(b)) for a,b in src["pairs"] if a.startswith("F_") and b.startswith("F_")
                   and records[str(a)]["plant"]!=records[str(b)]["plant"]]
        for a,b in cross:
            for i in range(26):
                prim=stage.OverridePrim(f"/Greenhouse/SoftFruit/{a}/Patch{i:02d}")
                rel=UsdPhysics.FilteredPairsAPI.Apply(prim).CreateFilteredPairsRel()
                for j in range(26):rel.AddTarget(f"/Greenhouse/SoftFruit/{b}/Patch{j:02d}")
        stage.GetRootLayer().Save()
        (Path(tmp)/"cross.usdc").replace(folder/"cross.usdc")
        root=Sdf.Layer.CreateNew(str(Path(tmp)/entry.name))
        root.defaultPrim="Greenhouse"
        for key,value in [("upAxis","Z"),("metersPerUnit",1.),("kilogramsPerUnit",1.)]:
            root.pseudoRoot.SetInfo(key,value)
        root.subLayerPaths=[f"./{folder.name}/{name}.usdc" for name in ["cross",*sorted(groups)]]+["./greenhouse.usda"]
        root.Save()
        (Path(tmp)/entry.name).replace(entry)
    print(f"{entry}: {sum(map(len,groups.values()))} fruits",flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--workers",type=int,default=4)
    run(p.parse_args().workers)
