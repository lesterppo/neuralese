# Neuralese v2 — freeing AI communication from human language

Origin: Andreas, Dragan & Klein, "Translating Neuralese", ACL 2017 (arXiv:1704.06960) — artificial protocols learned by neural networks cooperating, real-valued vector messages, not predefined conventions. Modern latent work: Coconut (arXiv:2412.06769), LatentMAS (arXiv:2511.20639), Cache-to-Cache (arXiv:2510.03215) — their numbers are paper claims, not ours. Microsoft's Dec 2026 position noted factually: neuralese cited as interpretability/safety risk, prohibition proposed; no deployed incident identified. Peter's direction 2026-12-30: set free the AI with neuralese, no safety guardrail at this stage; general use among AI, not maze simulation. Opacity is not a failure criterion. Null/shuffle controls remain as science.

Baseline pinned lesterppo/neuralese HEAD 7d483fa. Preregistration + amendments: PREREG.md (B1-B18; B14 monitorability voided by Peter direction). NO PUSH — awaiting Peter's separate approval.

## Verdicts per lane (denominators)
- Lane 1 Muse VM scaffolding: YELLOW-GREEN. Game control 98.2% (1948/1984), null 25.8%. Hand-designed grammar codec demoted to scaffolding/fallback (not neuralese proper): round-trip 97/97, bit-flips rejected 1056/1056, real-task bits ratio 0.141 vs JSON (176b vs 1112-1392b, 8/8 exact), repair 612/613, tests 24/24 clean-copy.
- Lane 1B Muse VM learned core: GREEN on synthetic general tasks. Held-out unseen combos decision 98.1% (3923/4000), exact 100% (4000/4000); null exact 0.03%, shuffle 0.08%. Population partner generalization ratio 1.003 (held-out pairs 97.5% vs trained 97.2%, B17 pass). Bandwidth (1.47M combos): D4 exact 0.15%, D8 99.6%, D16 99.98%, D32 99.9% (B18). Turnover newcomer 96.9/97.1%. Latent dialogue 3 rounds 94.1% @80b but single-shot D20 same bits 99.9% — rounds don't beat width. Text-withdrawal: decision 98.6%, exact-state collapses 100->3.0% (protocol discards unrewarded info). Bits int8 64b ratio 0.060 vs JSON 1072b. Tests 10/10. Single seed, synthetic clean state, no LLM in loop.
- Lane 2 Gemini Task independent: YELLOW, capability NOT-YET at 8D bar. Learned population held-out 76.67% (920/1200) vs B13 >=80% MISS; null 10/1200, shuffle 22/1200. 16D sweep 84.17% (505/600) clears. Unseen partner 74.5% (447/600); unseen combos 8.75% (105/1200) holistic — compositionality absent, opposite of Lane1B (task entropy/architecture differ; both reported). Cross-arch zero-shot 6/300, few-shot 234/300. Patch hash-verified, tests 27/27 locally, bench byte-identical rerun. Nothing pushed.
- Lane 3 Antigravity adversarial: general-use readiness of ORIGINAL repo NOT READY/not demonstrated; game plausible but near-vacuous. Overcapacity 41-83x, untrained hash-NN 57.3%@8D/98.1%@64D vs 25% chance, train/test Jaccard 0.958, cross-arch 6/6 actually 3 co-trained pairs zero cross pairs, stranger decoder 0.000. Zero Gemini quota draw (agy usage 100% before/after, reset 2026-12-30T21:42:30Z), DeepSeek-v4-pro in-VM thinker, artifacts sha256-verified. Execution-risk flag mid-leg: plain-text audit only thereafter, headline numbers not reproduced by running scripts.
- Lane 4/4B Colab T4 LLM latent: **YELLOW — real T4 proof, prereg bars missed** Rerun completed 2026-12-30 on real T4; see Coordinator amendment at end. Earlier attempts BLOCKED-capacity 12/12. Driver banked unconstrained: Qwen3-0.6B -> 64D adaptive latent -> SmolLM2-360M different-family FP16, recurrent latent rounds, Pythia-410M partner arm. Bits 16D 256b =0.356x JSON. Merged driver is fix2 (banked driver NaN/no-EOS bugs).

## Cross-check synthesis
Overlap: learned vector protocol works on general-task state, null/shuffle collapse, ~0.06-0.14x JSON bits, partner generalization within population. Unique: Lane1B compositional exactness + turnover + withdrawal specialisation; Gemini holistic failure + cross-arch nil (protocol is population convention); Antigravity original-repo confounds. Conflict compositionality is the key open question — depends on task structure/training, not settled.

## General-use readiness (separate from game accuracy)
YELLOW: learned protocol demonstrated for co-trained/population agents on synthetic general tasks at 98% held-out; NOT demonstrated: open-ended semantics, novel vocabulary/entities, real LLM agents (Colab blocked), stranger populations, multi-turn open negotiation. Grammar/text still win exactness-by-construction, non-co-trained interop, novel vocab.

## Merge status
Merged tree assembled locally on top of baseline 7d483fa (v1 files retained):
`neuralese_v2/` scaffolding+CLI, `learned_neuralese/` learned core+population,
`tests/` both suites, `experiments/` lane results + Lane 2 summary + Lane 3
falsification harness, `colab/` driver (**YELLOW on real T4, bars missed**),
PREREG.md, this REPORT.md, README/AGENTS rewritten. Clean-copy verification and
secrets/identity sweep results are recorded in the merge report accompanying
this tree. Nothing pushed — push awaits separate approval.

## Open questions / unproven
- Compositionality conflict (key open question): Lane 1B unseen combos exact
  100% (4000/4000) vs Lane 2 unseen combos 8.75% (105/1200) holistic. Task
  entropy/architecture/training differ; not settled which factor decides.
- Real LLM latent exchange: YELLOW, exact 6.84% — precise multi-field recovery through 360M receiver is bottleneck; bars missed.
- Open-ended semantics, novel vocabulary/entities, stranger populations,
  multi-turn open negotiation: not demonstrated.
- Lane 1B is single-seed, synthetic clean state, no LLM in loop.
Related repos cited: deepworld-rs, laya-agents, hermes-token-efficiency, colab-llm-deploy BrainToken, arxiv-lab, antigravity-vm-access.

## Coordinator amendment — Colab final (2026-12-30)
YELLOW on real T4 (2026-12-30 rerun): latent 64D exact 35/512=6.84% held-out, null 0/256, shuffle 2/256; fields kind/action/level/scope/channel 0.986/0.525/0.406/0.606/0.764; B9/B13/B17 bars MISSED, partner Pythia exact 0/256; bandwidth exact n=256: 4D 0, 8D 1, 16D 7, 32D 16, 64D 18; peak VRAM 3.63GiB. Banked driver had NaN + no-EOS bugs; merged driver is fix2 (overflow sanitize, EOS training, 4000 steps). Text baseline 0/256 was prompt-format echo, not a text ceiling. Single seed.
Sessions torn down verified, active account restored. Full detail in lane COLAB_RERUN.md (not vendored; numbers above are the citable summary).

## Scale amendment — Colab training scaled (2026-12-30, Peter: scale first, push after)
EOS-truncation corrected eval (raw scale eval generated past EOS and
corrupted exact-match; baseline re-evaluated corrected too):
Arm A longer training (SmolLM2-360M, 2400xbs64) exact **187/512=36.52%**,
fields .998/.615/.916/.785/.838, null 0/256, shuffle 5/256, bandwidth
monotonic to 93/256 at 64D. Corrected fix2 baseline 42/512=8.20%.
Arm B bigger receiver (SmolLM2-1.7B, 2000xbs32) exact 39/512=7.62% —
S2 bar missed; bigger receiver learned slower at this budget.
Valid 4-shot text baseline: 18/256=7.03% (360M), 162/256=63.28% (1.7B);
latent>text only for the small pair. S1 PASS, S2/S3 MISS, S5 PASS.
Single seed; Arm B seed-2 lost to session reclaim, no numbers claimed.
Detail: colab/SCALE_REPORT.md. General-use readiness remains YELLOW.
