"""Bake the complete articulated release to one portable USD without source-layer dependencies."""

from pathlib import Path
from pxr import Usd

D = Path(__file__).resolve().parent


def build():
    staged = Usd.Stage.Open(str(D / "digit_skin.usdc"))
    if not staged.GetDefaultPrim():
        raise RuntimeError("Incomplete skin stage")
    output = D / "LinkBot.usdc"
    flat = staged.Flatten(addSourceFileComment=False)
    if not flat.Export(str(output)):
        raise RuntimeError("USD export failed")
    check = Usd.Stage.Open(str(output))
    layers = [l for l in check.GetUsedLayers() if l.realPath]
    assert len(layers) == 1 and check.GetDefaultPrim().GetPath().pathString == "/Robot"

    import si_export

    si_export.build()


if __name__ == "__main__":
    build()
