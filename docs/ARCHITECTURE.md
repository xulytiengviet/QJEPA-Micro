# VN-QJEPA-Micro v0.1 — Architecture decision
Status: executable research scaffold, not a trained model or release.
## Immutable contract
Reuse TinyKk's four-component ABI (onset, untoned rime, tone, surface). 23,361 formal CQN forms are not attested vocabulary. CVNCor audit: 1,912 fallback syllables and 21,255 lexical entries; do not equate these with an exhaustive 2,000-syllable inventory. Verify upstream mapping digest before model use. No remapping or shared token-ID assumption with ViNano. Preserve unknown literal text.
## Inverse intent
Observation x = D(y) for clean sentence y; posterior P(y|x,c) proportional to P(x|y,c) P(y|c). ViPath produces finite top-K paths. Neural score is negative squared latent distance; combine with ViPath base cost. Target is clean latent under stop-gradient, with a variance floor and supervised listwise CE. This is a JEPA-inspired baseline, not LeJEPA SIGReg. No physical quantum or complex phase claim. Phase and trit are separate ablations. Never infer true human intent from ambiguity alone.
## Stages
0 verify pinned upstreams; 1 pretrain on paired clean/noisy observations; 2 listwise Reverse SFT; 3 verify exact candidate recovery and observation; 4 teacher ranking on student-generated alternatives (cross-tokenizer sequence-level distillation); 5 optional RLVR/GRPO only after ranking baseline; 6 optional MTP for continuation, not needed for parallel restoration; 7 INT8 then ternary quantization with accuracy/latency gate. Only first prototype training objective is supplied here.
## Boundaries
TinyKk supplies neural embedding and linguistic ABI. ViNano supplies verified Vcorplus reader and eventual export bridge (no checkpoint compatibility claim). ViPath supplies candidate paths. CVNCor and Com can enrich train-only lexicon in later adapter versions. ViCore MCP is optional research orchestration; this runtime must be offline-capable and not depend on MCP.
## Gate
Total parameters strictly <500000 including any training heads. Report model parameters, candidate recall@K, top1 accuracy including candidate misses, CER, sentence exact match, calibration (ECE/Brier), abstention risk/coverage, CPU latency P50/P95 and peak RAM. Separate train/validation/test by upstream split; never train lexicon on validation/test. Use >=3 seeds and compare ViPath-only, matched real-valued model, JEPA-free, phase and trit variants. Do not infer superiority from smoke tests. Calibrate collapse gate on validation before enabling automatic changes. Top-K posterior is conditional on retained set, not global intent confidence.
## References
Viettel AI & NVIDIA (2026), VAI-1.3, https://arxiv.org/abs/2612.05507 (CPT, SFT, RLVR, OPD, MTP).
LeCun (2022), A Path Towards Autonomous Machine Intelligence, https://openreview.net/forum?id=BZ5a1r-kVsf.
Huang, LeCun & Balestriero (2025), LLM-JEPA, https://arxiv.org/abs/2509.14252.
Balestriero & LeCun (2025), LeJEPA, https://arxiv.org/abs/2511.08544.
