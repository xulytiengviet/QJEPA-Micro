"""Train on ViPath candidate records; report misses instead of injecting gold."""
import argparse,json,torch
from qjepa.model import Micro
p=argparse.ArgumentParser();p.add_argument("data");p.add_argument("out")
p.add_argument("--seed",type=int,default=42);p.add_argument("--epochs",type=int,default=1)
a=p.parse_args()
if a.epochs<1:raise ValueError("epochs")
torch.manual_seed(a.seed);torch.set_num_threads(2)
rows=[json.loads(l) for l in open(a.data,encoding="utf8") if l.strip()]
if not rows or any(r["split"]!="train" for r in rows):raise ValueError("train split required")
m=Micro();opt=torch.optim.AdamW(m.parameters(),lr=3e-4)
usable=[r for r in rows if r["gold_index"]>=0]
if not usable:raise ValueError("no reachable gold")
for _ in range(a.epochs):
    for i in torch.randperm(len(usable)).tolist():
        r=usable[i];opt.zero_grad(set_to_none=True)
        loss=m.objective(r["observation"],r["paths"],r["costs"],r["gold_index"])
        if not torch.isfinite(loss):raise ValueError("nonfinite loss")
        loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
with open(a.out,"xb") as f:torch.save({"weights":m.state_dict(),"seed":a.seed,"parameters":m.parameter_count(),"quality_certified":False},f)
print(json.dumps({"parameters":m.parameter_count(),"train_records":len(rows),"gold_recall":len(usable)/len(rows),"epochs":a.epochs,"quality_certified":False}))
