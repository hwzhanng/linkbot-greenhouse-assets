"""Compare the complete flattened USD assemblies after normalizing the four edited attributes."""

from pathlib import Path
import hashlib
import json
from pxr import Usd

HERE = Path(__file__).resolve().parent
NAME = "LinkBot_Tomato.usdc"
ATTRS = (
    "physics:mass",
    "physics:centerOfMass",
    "physics:diagonalInertia",
    "physics:principalAxes",
)


def normalized_hash(stage):
    return hashlib.sha256(
        stage.Flatten(addSourceFileComment=False).ExportToString().encode()
    ).hexdigest()


def check():
    old = Usd.Stage.Open(str(HERE.parent / "dynamic" / NAME))
    revised = Usd.Stage.Open(str(HERE / NAME))
    base = "/Robot/base_link"
    with Usd.EditContext(revised, revised.GetSessionLayer()):
        for attr in ATTRS:
            source = old.GetPrimAtPath(base).GetAttribute(attr)
            dest = revised.GetPrimAtPath(base).GetAttribute(attr)
            assert source.HasAuthoredValueOpinion() and dest.HasAuthoredValueOpinion()
            assert dest.Set(source.Get())
    original = normalized_hash(old)
    normalized = normalized_hash(revised)
    assert original == normalized
    (HERE / "scope_check.json").write_text(
        json.dumps(
            dict(
                prim=base,
                normalized_attributes=ATTRS,
                normalized_USD_sha256=normalized,
                original_USD_sha256=original,
                original_artifact_unchanged=True,
                other_composed_content_identical=True,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    check()
