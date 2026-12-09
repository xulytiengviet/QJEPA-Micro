import argparse,json,torch
from qjepa.model import Micro
p=argparse.ArgumentParser();p.add_argument("data");p.add_argument("checkpoint");a=p.parse_args()
rows=[json.loads(l) for l in open(a.data,encoding="utf8") if l.strip()]
if not rows or len({r["split"] for r in rows})!=1 or rows[0]["split"] not in ("validation","test"):raise ValueError("held-out split required")
m=Micro();m.load_state_dict(torch.load(a.checkpoint,map_location="cpu",weights_only=True)["weights"]);m.eval()
n=len(rows);hit=base=neural=0
with torch.no_grad():
    for r in rows:
        g=r["gold_index"]
        if g<0:continue
        hit+=1;base+=int(min(range(len(r["costs"])),key=r["costs"].__getitem__)==g)
        scores,_,_=m.scores(r["observation"],r["paths"],r["costs"])
        neural+=int(int(scores.argmax())==g)
print(json.dumps({"records":n,"candidate_recall":hit/n,"vipath_top1":base/n,"qjepa_top1":neural/n,"parameters":m.parameter_count(),"quality_certified":False}))
