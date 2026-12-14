"""Install immutable reproduction assets from the separately distributed ZIP."""
from pathlib import Path
import argparse, hashlib, json, zipfile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "assets_manifest.json"

def digest(b): return hashlib.sha256(b).hexdigest()

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive",type=Path)
    ap.add_argument("--scope",choices=["nasa","all"],default="nasa")
    args=ap.parse_args()
    manifest=json.loads(MANIFEST.read_text(encoding="utf-8"))
    with zipfile.ZipFile(args.archive) as archive:
        if json.loads(archive.read("manifest.json"))!=manifest:
            raise ValueError("Asset archive manifest differs from the repository manifest")
        count=0
        for row in manifest["files"]:
            name=row["path"]
            if args.scope=="nasa" and not name.startswith(("data/processed/","results/ckpts/task1_baseline/","results/example_checkpoints/")):
                continue
            dest=(ROOT/name).resolve()
            if not dest.is_relative_to(ROOT) or not name.startswith(("data/processed/","results/ckpts/","results/example_checkpoints/")):
                raise ValueError(f"Unsafe asset destination: {name}")
            if dest.exists():
                if digest(dest.read_bytes())!=row["sha256"]:
                    raise FileExistsError(f"Refusing to overwrite different asset: {dest}")
            else:
                content=archive.read(row["member"])
                if len(content)!=row["bytes"] or digest(content)!=row["sha256"]:
                    raise ValueError(f"Invalid asset: {name}")
                dest.parent.mkdir(parents=True,exist_ok=True)
                dest.write_bytes(content)
            count+=1
    print(f"Verified {count} {args.scope} assets")
if __name__=="__main__":main()
