"""Re-enable initially intersecting organ pairs once every proxy has cleared."""

from pathlib import Path
import numpy as np
from pxr import Sdf, UsdPhysics as P
from scipy.spatial.transform import Rotation


class Recontact:
    def __init__(self, stage, views, records, soft=None):
        self.stage = stage
        self.removed = []
        self.restored = 0
        self.banks = []
        paths = []
        keys = []
        for kind in ("Branch", "Fruit", "Leaf", "Pedicel", "Truss"):
            if kind not in views:
                continue
            view = views[kind]
            self.banks.append(view)
            paths.extend(view.prim_paths)
            keys.extend(p.rsplit("/", 1)[-1] for p in view.prim_paths)
        ids = {k: i for i, k in enumerate(keys)}
        self.names = keys
        self.paths = [
            [p, *((soft or {}).get(k, {}).get("paths", []))]
            for p, k in zip(paths, keys)
        ]
        self.initial = np.array([records[k]["center"] for k in keys])
        with np.load(Path(__file__).parent / "build/canopy_contact_bounds.npz") as src:
            box_names = src["keys"]
            keep = np.array([k in ids for k in box_names])
            self.owner = np.array([ids[k] for k in box_names[keep]])
            ranges = src["ranges"][keep]
            self.half = (ranges[:, 1] - ranges[:, 0]) / 2
            self.offset = ranges.mean(axis=1) - self.initial[self.owner]
            pairs = [(ids[a], ids[b]) for a, b in src["pairs"] if a in ids and b in ids]
        self.pairs = np.array(pairs, dtype=int).reshape(-1, 2)
        self.armed = np.zeros(len(pairs), bool)
        by = {i: np.flatnonzero(self.owner == i) for i in np.unique(self.owner)}
        self.boxes = by
        # Expand the box indices once for a local workcell instead of rebuilding
        # the Cartesian product for every organ pair at each physics step.
        sizes = [len(by[a]) * len(by[b]) for a, b in self.pairs]
        self.box_pairs = None
        if sizes and all(sizes) and sum(sizes) <= 65536:
            self.box_pairs = (
                np.concatenate([np.repeat(by[a], len(by[b])) for a, b in self.pairs]),
                np.concatenate([np.tile(by[b], len(by[a])) for a, b in self.pairs]),
                np.cumsum([0, *sizes[:-1]]),
            )
        self.cursor = 0
        self.verified = []

    def update(self):
        if not len(self.pairs) or self.armed.all():
            return
        pose = np.vstack([v.get_transforms().cpu().numpy() for v in self.banks])
        rot = Rotation.from_quat(pose[:, 3:]).as_matrix()
        xyz = (
            np.einsum("bij,bj->bi", rot[self.owner], self.offset) + pose[self.owner, :3]
        )
        extent = np.einsum("bij,bj->bi", abs(rot[self.owner]), self.half)
        low = xyz - extent
        high = xyz + extent
        change = (np.linalg.norm(self.initial - pose[:, :3], axis=1) > 0.0004) | (
            np.linalg.norm(pose[:, 3:6], axis=1) > 0.003
        )
        eligible = np.flatnonzero(~self.armed & change[self.pairs].any(axis=1))
        if not len(eligible):
            return
        if self.box_pairs is not None:
            left, right, start = self.box_pairs
            overlap = ((high[left] + 0.0012 >= low[right]) &
                       (high[right] + 0.0012 >= low[left])).all(axis=1)
            eligible = eligible[~np.logical_or.reduceat(overlap, start)[eligible]]
        for ind in eligible:
            a, b = self.pairs[ind]
            if self.box_pairs is None:
                ia, ib = self.boxes[a], self.boxes[b]
                overlap = ((high[ia, None, :] + 0.0012 >= low[ib]) &
                           (high[ib] + 0.0012 >= low[ia, None, :])).all(2)
                if overlap.any():
                    continue
            self.armed[ind] = True
            for sources, targets in [
                (self.paths[a], self.paths[b]),
                (self.paths[b], self.paths[a]),
            ]:
                dest = set(map(Sdf.Path, targets))
                for path in sources:
                    api = P.FilteredPairsAPI(self.stage.GetPrimAtPath(path))
                    if not api:
                        continue
                    rel = api.GetFilteredPairsRel()
                    for target in dest.intersection(rel.GetTargets()):
                        rel.RemoveTarget(target)
                        self.removed.append((rel, target))
            self.restored += 1
            self.verified.append((self.names[a], self.names[b]))

    def reset(self):
        for rel, dst in self.removed:
            rel.AddTarget(dst)
        self.removed.clear()
        self.armed.fill(False)
        self.restored = 0
        self.cursor = 0
        self.verified.clear()
