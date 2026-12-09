# Reproduction (Python >=3.10, Node >=22, Git)
From repository root on PowerShell:
```powershell
python -m pip install -r requirements.txt
python scripts/bootstrap.py
$env:PYTHONPATH=".;upstream/TinyKk;upstream/ViNano"
python -m unittest discover -s tests
New-Item -ItemType Directory -Force work
python scripts/corpus.py work/vcor work/train.jsonl --split train --fetch --limit 1000
python scripts/corpus.py work/vcor work/validation.jsonl --split validation --fetch --limit 200
node scripts/lattice.mjs work/train.jsonl work/train.jsonl work/train-candidates.jsonl
node scripts/lattice.mjs work/train.jsonl work/validation.jsonl work/val-candidates.jsonl
python -m scripts.train work/train-candidates.jsonl work/micro.pt
python -m scripts.evaluate work/val-candidates.jsonl work/micro.pt
```
On POSIX use export PYTHONPATH=.:upstream/TinyKk:upstream/ViNano. This is a bounded smoke run; selection of letter-only lines limits coverage. No full-corpus or external quality claim. Train and evaluation candidate generation must use only train corpus. The corpus adapter retains upstream source metadata. Audit license eligibility before redistribution. Calibration, true multi-view pretraining, OPD, MTP, Trit and browser runtime are future gates, not implemented here.
