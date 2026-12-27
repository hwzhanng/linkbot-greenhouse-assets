"""Detect triangle intersections in the reference assembly pose with Blender's BVH."""

from pathlib import Path
from itertools import combinations
import json
import bpy
from mathutils.bvhtree import BVHTree

out = Path(__file__).resolve().parent / "rebuilt"
data = json.loads((out / "inventory.json").read_text())
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.wm.usd_import(filepath=str(out / "shells.usdc"), merge_parent_xform=False)
real = {r["name"] for r in data["links"] if not r["marker"]}
direct = {
    frozenset([j["parent"], j["child"]]): j for j in data["source_joint_map"].values()
}
weld = {name: name for name in real}


def root(name):
    while weld[name] != name:
        name = weld[name]
    return name


for j in direct.values():
    a, b = j["parent"], j["child"]
    if j["type"] == "fixed" and a in weld and b in weld:
        weld[root(a)] = root(b)
objects = {}
for obj in bpy.context.scene.objects:
    if obj.type != "MESH" or obj.parent.name not in real:
        continue
    points = [obj.matrix_world @ v.co for v in obj.data.vertices]
    faces = [p.vertices[:] for p in obj.data.polygons]
    bounds = [(min(v[i] for v in points), max(v[i] for v in points)) for i in range(3)]
    objects[obj.parent.name] = (
        bounds,
        BVHTree.FromPolygons(points, faces, all_triangles=True, epsilon=0.0),
    )
assert len(objects) == 61
pairs = []
broad = 0
for a, b in combinations(sorted(objects), 2):
    box, tree = objects[a]
    other, tree_b = objects[b]
    if any(hi < o_lo or o_hi < lo for (lo, hi), (o_lo, o_hi) in zip(box, other)):
        continue
    broad += 1
    count = len(tree.overlap(tree_b))
    if count:
        joint = direct.get(frozenset([a, b]))
        pairs.append(
            dict(
                a=a,
                b=b,
                overlapping_triangle_pairs=count,
                direct_joint=joint["type"] if joint else None,
                same_fixed_assembly=root(a) == root(b),
            )
        )
(out / "reference_pose_intersections.json").write_text(
    json.dumps(
        dict(
            definition="Blender triangle BVH, zero explicit tolerance, source CAD at all nominal URDF coordinate values zero; includes possible touching and internal shells. No collision suppression applied.",
            links=len(objects),
            possible_pairs=len(objects) * (len(objects) - 1) // 2,
            broad_phase_pairs=broad,
            intersecting_pairs=len(pairs),
            non_direct_pairs=sum(p["direct_joint"] is None for p in pairs),
            pairs=pairs,
        ),
        indent=2,
    )
    + "\n"
)
print(
    "Reference pose", broad, len(pairs), sum(p["direct_joint"] is None for p in pairs)
)
