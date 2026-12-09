"""Reuse ViNano's verified Vcorplus reader. Export text records, no split mixing."""
import argparse,json
from vinano.vcorpus import rows, COMMIT, MANIFEST_SHA
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument("root");p.add_argument("output");p.add_argument("--split",choices=["train","validation","test"],required=True)
p.add_argument("--fetch",action="store_true");p.add_argument("--limit",type=int,default=1000)
a=p.parse_args()
lock=json.loads((Path(__file__).resolve().parents[1]/"upstreams.lock.json").read_text())["Vcorplus"]
assert (COMMIT,MANIFEST_SHA)==(lock["commit"],lock["manifest_sha256"])
if a.limit<1: raise ValueError("positive limit required")
from itertools import islice
with open(a.output,"x",encoding="utf8") as f:
    for r in islice(rows(a.root,a.split,a.fetch),a.limit):
        f.write(json.dumps(r,ensure_ascii=False)+"\n")
