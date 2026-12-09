"""Small shared structured encoder + latent prediction, no unverified auto-apply."""
import torch
from torch import nn
from torch.nn import functional as F
from tinykk.structured import StructuredEmbedding
from tinykk.core_contract import verify_core

MAPPING = "db5f17e4733d1bdd7ad8fe1adb061c6fb31090cd3a101487a392e5f6fde53503"
MAX_CONTEXT = 128

class Micro(nn.Module):
    def __init__(self):
        super().__init__()
        contract = verify_core()
        if contract["mapping_sha256"] != MAPPING:
            raise RuntimeError("incompatible linguistic ABI")
        d = 32
        self.emb = StructuredEmbedding(d)
        self.pos = nn.Embedding(MAX_CONTEXT, d)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d, 4, 64, dropout=0.0, batch_first=True), 2)
        self.predictor = nn.Sequential(nn.Linear(d,d), nn.GELU(), nn.Linear(d,d))
        if self.parameter_count() >= 500000:
            raise ValueError("parameter budget exceeded")
    def parameter_count(self):
        return sum(p.numel() for p in self.parameters())
    def encode(self, words):
        if not 1 <= len(words) <= MAX_CONTEXT:
            raise ValueError("context budget")
        z = self.emb(words)
        z = z + self.pos(torch.arange(len(words), device=z.device))
        return self.encoder(z.unsqueeze(0)).mean(dim=1).squeeze(0)
    def scores(self, observation, paths, costs):
        if not 1 <= len(paths) <= 64 or len(paths) != len(costs):
            raise ValueError("candidate budget")
        pred = self.predictor(self.encode(observation))
        targets = torch.stack([self.encode(p) for p in paths])
        base = pred.new_tensor(costs)
        if not torch.isfinite(base).all():
            raise ValueError("invalid costs")
        scores = -((pred - targets)**2).mean(-1) - 0.1*(base-base.min())
        return scores, pred, targets
    def objective(self, observation, paths, costs, gold_index):
        if not 0 <= gold_index < len(paths):
            raise ValueError("missing gold candidate")
        scores, pred, targets = self.scores(observation, paths, costs)
        # Listwise supervision keeps candidate gradients; predictive target detached.
        prediction = F.mse_loss(pred, targets[gold_index].detach())
        # Simple variance floor across candidate states, NOT SIGReg.
        variance = (1.0-(targets.std(dim=0, unbiased=False)+1e-4)).relu().mean() if len(paths)>1 else pred.new_zeros(())
        ranking = F.cross_entropy(scores.unsqueeze(0), scores.new_tensor([gold_index],dtype=torch.long))
        return ranking + 0.1*prediction + 0.01*variance
    @torch.no_grad()
    def suggest(self, observation, paths, costs):
        scores, _, _ = self.scores(observation, paths, costs)
        p = scores.softmax(0)
        indices = torch.argsort(p, descending=True).tolist()
        return {"status":"uncalibrated_suggestions","autoApply":False,
                "alternatives":[{"path":paths[i],"conditional_topk_probability":float(p[i])} for i in indices]}
