# Neuralese v2 preregistration (2026-12-30, before any v2 training)
Baseline pinned: lesterppo/neuralese HEAD 7d483fa. Peter approved all four lanes; NO push without separate approval.
## Bars (missed = reported missed)
B1 Baseline reproduction: referential game >=80% (4 cand, chance 25%), null channel 15-35%.
B2 Codec: v2 wire round-trip exact for typed messages (grammar slots), checksum rejects 100% single-bit flips in test set.
B3 Compositional generalization: held-out unseen slot combinations decoded >=90% slot accuracy (trained/constructed codec; if rule-based codec, say so — not emergence).
B4 Candidate scaling: referential accuracy at 16 candidates >=70% with v2 code (vs 8D baseline ceiling ~4), null ~6.25%±5.
B5 Noise: accuracy drop <=15pts at Gaussian noise sigma=0.1 on continuous residual (or quantized equivalent).
B6 Bits/task: v2 message <=50% bits of equivalent JSON text for same typed task, counted exactly.
B7 Repair: entropy/uncertainty-triggered clarification recovers >=80% of initially-wrong decodes in simulation, <=2 rounds.
B8 Cross-arch: same codebook decoded by >=2 architectures (e.g. numpy MLP + rule/linear) >=90% agreement.
B9 Colab LLM adapter: small FP16 model on T4, soft-prompt adapter trained, held-out task accuracy > text-free null and >=50% absolute; report VRAM/speed. If capacity-blocked, BLOCKED not failed.
B10 Tests: full test suite passes in clean-copy dir; secrets sweep clean.
Related repos to cite: deepworld/deepworld-rs (tensor-native multi-agent), colab-llm-deploy BrainToken recipe (discrete codebooks), hermes-token-efficiency, laya-agents (typed decisions), arxiv-lab (prereg/verdict discipline), antigravity-vm-access (lane route).

## Addendum 2026-12-30 Peter clarification
"Make it for general use among AI, not just maze simulation." Maze/game = diagnostics only.
B11 General-use: library+CLI encode/decode/validate/negotiate works stdlib; interop bootstrap spec + text fallback tested (unknown version/codebook -> fallback, never silent misdecode).
B12 Real-task suite: delegation, tool-result relay, plan handoff, error recovery each measured vs JSON text baseline bits + accuracy; report where text wins.
General-use readiness verdict reported separately from game accuracy.

## Amendment 2026-12-30 origin-fit (Peter: search original term, fit its aim)
Neuralese = Andreas, Dragan & Klein ACL 2017 arXiv:1704.06960: LEARNED real-valued vector protocols, not predefined conventions; aim includes translating back to English/belief. Grammar/slots = eval scaffolding + audit target only, never forced message format. Lane1 hand-designed codec demoted to scaffolding/fallback layer.
B13 Learned core: agents trained end-to-end on general tasks (delegation/tool/state/plan/handoff/repair) acquire vector protocol; held-out task success >=80% vs null at chance, no hand-designed message semantics.
B14 Translation: probe/translator renders message to human-readable belief; fidelity = translated text induces same receiver decision >=85% agreement; report translator-vs-receiver info gap (steganography test: receiver accuracy minus translator-predicted accuracy).
B15 Emergence post-hoc: topographic similarity + disentanglement probes + unseen-combination generalization reported as measured, holistic result acceptable finding.
B16 LLM latent leg (Colab): hidden-state/soft-embedding exchange between small models vs text baseline tokens/accuracy; LatentMAS/C2C numbers are paper claims, not ours.

## Amendment 2026-12-30 Peter direction: set free, no safety guardrail at this stage
DROP auditable positioning, monitorability/translator-fidelity bars (B14 void as requirement; probes optional diagnostics only, must not constrain training), steganography policing, human-fallback requirement. Optimize capability: unconstrained emergent protocol, adaptive bandwidth, recurrent latent reasoning core if feasible, population training/turnover partner generalization, cross-arch/cross-model, text scaffolding withdrawn final phase. Success=task success vs text, bits/speed, compositional+partner generalization, scaling, transfer. Null/shuffle controls remain (science). Opacity not failure.
B17 Partner generalization: protocol works with unseen partner agent (population turnover) >=70% of co-trained pair success.
B18 Bandwidth scaling curve reported (e.g. 4/8/16/32D); text-withdrawn final phase success reported separately.

## Amendment 2026-12-30 scale leg (Peter: "Scale Colab training first, push after")
Baseline fix2: Qwen3-0.6B -> 64D -> SmolLM2-360M exact 35/512=6.84%, null 0/256, loss falling at 4000 steps bs16, VRAM 3.63GiB. Text baseline invalid (format echo).
Arms priority: A longer training same pair (~3x examples, bs64, checkpoint evals); B bigger cross-family receiver SmolLM2-1.7B-Instruct (SmolLM family) with Qwen sender; C field-weighted/curriculum only if A/B plateau. Valid few-shot text baseline. Controls null/shuffle/bandwidth at best. Second seed of best arm preferred over extra arms if session budget allows.
Bars (missed = reported missed):
S1 Arm A exact >=20% on held-out n=512 (vs 6.84% baseline).
S2 Arm B exact >=30% on held-out n=512.
S3 Best arm exact >=50% (original B9) — stretch.
S4 Valid text baseline exact reported n=256; latent>text claimed only if best latent exact beats it on comparable items.
S5 Null and shuffle exact each <=2% at best arm (n=256).
S6 Bandwidth curve at best arm reported 4/8/16/32/64D n=256; monotonicity reported as measured.
Push authorized after scale completes + merged tree updated/verified; if scale BLOCKS, do not push stale tree.
