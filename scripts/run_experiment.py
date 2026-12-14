"""Select an exact formal configuration and optionally run its training entrypoint."""
from pathlib import Path
import argparse, json, subprocess, sys
import yaml

ROOT=Path(__file__).resolve().parents[1]
MANIFEST=ROOT/"configs/run_manifest.json"

def manifest(): return json.loads(MANIFEST.read_text(encoding="utf-8"))

def get_run(run_id):
    m=manifest()
    r=next((x for x in m["runs"] if x["run_id"]==run_id),None)
    if r is None:raise ValueError(f"Unknown run: {run_id}")
    return r,m["configurations"][r["config_id"]]

def checkpoint_path(cfg):
    return ROOT/(cfg["checkpoint"].get("save_path") or str(Path(cfg["checkpoint"]["save_dir"])/"best_model.pth"))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--list",action="store_true")
    ap.add_argument("--scope")
    ap.add_argument("--run-id")
    ap.add_argument("--execute",action="store_true",help="Train the selected model; default only writes config and prints the command")
    ap.add_argument("--profile",action="store_true",help="Use the formal synchronized trainer timing wrapper")
    args=ap.parse_args()
    if args.list:
        for r in manifest()["runs"]:
            if not args.scope or args.scope==r["scope"]:print(r["run_id"],r["entrypoint"])
        return
    if not args.run_id:ap.error("--run-id or --list is required")
    r,c=get_run(args.run_id)
    config=ROOT/"results/reproduced/configurations"/(r["run_id"]+".yaml")
    config.parent.mkdir(parents=True,exist_ok=True)
    config.write_text(yaml.safe_dump(c,allow_unicode=True,sort_keys=False),encoding="utf-8")
    entry=ROOT/"scripts"/r["entrypoint"]
    if args.profile:
        if not r["scope"]=="nasa_ii" or r["method"]=="Small-loss OL-FT":ap.error("Profile only the 11-method formal NASA timing subset")
        command=[sys.executable,str(ROOT/"scripts/_profile_training_entrypoint.py"),"--entrypoint",str(entry),"--config",str(config),"--output-json",str(config.with_suffix(".profile.json"))]
    else:command=[sys.executable,str(entry),"--config",str(config)]
    print(" ".join(command))
    if args.execute:
        if checkpoint_path(c).exists():raise FileExistsError("Refusing to overwrite an existing reproduced checkpoint")
        for key in ("load_task1_ckpt","config_path"):
            if not (ROOT/c["model"][key]).is_file():raise FileNotFoundError(c["model"][key])
        subprocess.run(command,cwd=ROOT,check=True)

if __name__=="__main__":main()
