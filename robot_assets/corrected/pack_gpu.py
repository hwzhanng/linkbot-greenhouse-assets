"""Build the GPU variant from the byte-verified CPU release and the named GPU changes."""
import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parent
PARENT = "f130df79a3ff8e46a7b8ad94d83f4de0431a505c946b2f0e18fd48fc0a8ebb5d"
CHANGES = {"robot/robot.py", "robot/gpu_housings.py", "robot/LinkBot_GPU.usdc",
           "physics/canopy_fracture.py", "physics/hand_greenhouse.py", "physics/harvest_context.py", "physics/fruit_history.py",
           "physics/crop_vision.py"}

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def main():
    source = ROOT.parent / "LinkBot_Greenhouse_Physics_Validated.zip"
    if digest(source) != PARENT:
        raise ValueError("Unexpected parent archive")
    out = ROOT.parent / "LinkBot_Greenhouse_GPU_20261203b.zip"
    tmp = out.with_suffix(".zip.tmp")
    prefix = "LinkBot_Greenhouse/"
    hashes = {}
    with ZipFile(source) as src, ZipFile(tmp, "w") as dest:
        names = {n.removeprefix(prefix) for n in src.namelist()} | CHANGES
        for name in sorted(names - {"SHA256SUMS"}):
            data = (ROOT / name).read_bytes() if name in CHANGES else src.read(prefix + name)
            hashes[name] = hashlib.sha256(data).hexdigest()
            entry = src.getinfo(prefix + name) if prefix + name in src.NameToInfo else ZipInfo(prefix + name)
            dest.writestr(entry, data, compress_type=ZIP_DEFLATED, compresslevel=2)
        listing = "".join(f"{v}  {k}\n" for k, v in hashes.items())
        dest.writestr(ZipInfo(prefix + "SHA256SUMS"), listing)
    with ZipFile(tmp) as z:
        if z.testzip() is not None:
            raise ValueError("Corrupt GPU archive")
    tmp.replace(out)
    sha = digest(out)
    out.with_suffix(".sha256").write_text(f"{sha}  {out.name}\n")
    print(sha, flush=True)

if __name__ == "__main__":
    main()
