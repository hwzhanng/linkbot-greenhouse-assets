"""Generate a fixed-base mass hypothesis from the frozen robot and its pedestal CAD."""

from pathlib import Path
import hashlib
import json
import shutil

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation
from pxr import Gf, Usd, UsdPhysics

HERE = Path(__file__).resolve().parent
BASELINE = HERE.parent / "dynamic"
TOTAL = 70.0
DECK_SHARE = 0.75


def read(path):
    return json.loads(path.read_text())


def write(name, data):
    (HERE / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prism(mass, bounds):
    span = bounds[1] - bounds[0]
    diag = mass * (sum(span**2) - span**2) / 12
    return mass, bounds.mean(axis=0), np.diag(diag)


def combine(parts):
    mass = sum(m for m, _, _ in parts)
    center = sum(m * c for m, c, _ in parts) / mass
    tensor = np.zeros((3, 3))
    for m, c, local in parts:
        r = c - center
        tensor += local + m * (r @ r * np.eye(3) - np.outer(r, r))
    return mass, center, tensor


def properties(parts):
    mass, com, tensor = combine(parts)
    return {"mass": mass, "com": com.tolist(), "inertia": tensor.tolist()}


def run():
    inventory = read(HERE.parent / "rebuilt/inventory.json")["links"]
    row = next(r for r in inventory if r["name"] == "base_link")
    meshfile = HERE.parent / "upstream" / row["file"]
    assert digest(meshfile) == row["sha256"]
    pieces = trimesh.load_mesh(meshfile).split(only_watertight=False)
    # Distinguish the broad deck, the long upright and the frame beneath the deck.
    (plate,) = [
        c for c in pieces if np.allclose(c.extents, (0.55, 0.55, 0.004), atol=0.0002)
    ]
    (post,) = [
        c for c in pieces if np.allclose(c.extents, (0.09, 0.06, 1.1), atol=0.0002)
    ]
    rails = [
        c for c in pieces if np.allclose(c.extents, (0.06, 0.55, 0.03), atol=0.0002)
    ]
    assert len(rails) == 2
    deck = np.array(
        [
            np.vstack([c.bounds[0] for c in (plate, *rails)]).min(0),
            np.vstack([c.bounds[1] for c in (plate, *rails)]).max(0),
        ]
    )
    params = read(BASELINE / "parameters.json")
    bodies = params["rigid_bodies"]
    previous = sum(r["mass"] for r in bodies.values())
    original = bodies["base_link"]
    at_root = (
        original["mass"],
        np.asarray(original["com"]),
        np.asarray(original["inertia"]),
    )
    extra = TOTAL - previous
    assert extra > 0

    def scenario(share):
        return properties(
            [
                at_root,
                prism(extra * share, deck),
                prism(extra * (1.0 - share), post.bounds),
            ]
        )

    revised = scenario(DECK_SHARE)
    bodies["base_link"] = revised
    params["physical_parts"]["base_link"].update(
        mass_kg=revised["mass"],
        com_m=revised["com"],
        tensor=revised["inertia"],
        evidence="Unweighed 70 kg system estimate; see mass_model.json",
    )
    write("parameters.json", params)
    source = BASELINE / "LinkBot_Tomato.usdc"
    target = HERE / source.name
    tmp = HERE / "update.tmp.usdc"
    shutil.copyfile(source, tmp)
    stage = Usd.Stage.Open(str(tmp))
    p = UsdPhysics.MassAPI(stage.GetPrimAtPath("/Robot/base_link"))
    eigen, axes = np.linalg.eigh(revised["inertia"])
    axes[:, 2] = np.cross(axes[:, 0], axes[:, 1])
    assert eigen[0] > 0 and eigen[2] <= eigen[:2].sum()
    x, y, z, w = Rotation.from_matrix(axes).as_quat()
    p.GetMassAttr().Set(float(revised["mass"]))
    p.GetCenterOfMassAttr().Set(Gf.Vec3f(*revised["com"]))
    p.GetDiagonalInertiaAttr().Set(Gf.Vec3f(*map(float, eigen)))
    p.GetPrincipalAxesAttr().Set(
        Gf.Quatf(float(w), Gf.Vec3f(float(x), float(y), float(z)))
    )
    stage.GetRootLayer().Save()
    del stage
    tmp.replace(target)
    for name in ("standalone.usda", "robot.py", "greenhouse_robot.py"):
        shutil.copyfile(BASELINE / name, HERE / name)
    write(
        "mass_model.json",
        dict(
            source_commit=params["source"],
            original_asset_sha256=digest(source),
            revised_asset_sha256=digest(target),
            inspected_mesh_sha256=row["sha256"],
            source_mesh=row["file"],
            total_target_kg=TOTAL,
            total_basis="User estimate for this physical assembly, unweighed",
            prior_total_kg=previous,
            other_links_kg=previous - original["mass"],
            original_base=original,
            revised_base=revised,
            extra_kg=extra,
            extra_deck_share=DECK_SHARE,
            extra_deck_kg=extra * DECK_SHARE,
            extra_column_kg=extra * (1.0 - DECK_SHARE),
            deck_bounds_m=deck.tolist(),
            column_bounds_m=post.bounds.tolist(),
            model="Prior base mass properties plus two effective uniform prisms distributed over the deck and upright envelopes. Added-mass split and internal distribution are engineering assumptions, not material-density estimates.",
            sensitivity_same_total={str(f): scenario(f) for f in (0.60, 0.75, 0.90)},
            gravity_m_s2=9.81,
            support="World-fixed mount and static pedestal collision",
        ),
    )


if __name__ == "__main__":
    run()
