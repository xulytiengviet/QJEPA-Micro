"""Fetch exact upstream Git commits; no mutable branch dependency."""
import json, pathlib, subprocess
ROOT=pathlib.Path(__file__).resolve().parents[1]
lock=json.loads((ROOT/"upstreams.lock.json").read_text())
for name in ("TinyKk","ViNano","ViPath"):
    spec=lock[name]; path=ROOT/"upstream"/name
    if not path.exists():
        path.mkdir(parents=True)
        subprocess.run(["git","init",str(path)],check=True)
        subprocess.run(["git","-C",str(path),"remote","add","origin","https://github.com/"+spec["repo"]+".git"],check=True)
    subprocess.run(["git","-C",str(path),"fetch","--depth=1","origin",spec["commit"]],check=True)
    subprocess.run(["git","-C",str(path),"checkout","--detach",spec["commit"]],check=True)
    got=subprocess.check_output(["git","-C",str(path),"rev-parse","HEAD"],text=True).strip()
    if got!=spec["commit"]: raise RuntimeError("upstream drift")
