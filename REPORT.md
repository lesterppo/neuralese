# Neuralese v2 — freeing AI communication from human language

Origin: Andreas, Dragan & Klein, "Translating Neuralese", ACL 2017 (arXiv:1704.06960) — artificial protocols learned by neural networks cooperating, real-valued vector messages, not predefined conventions. Modern latent work: Coconut (arXiv:2412.06769), LatentMAS (arXiv:2511.20639), Cache-to-Cache (arXiv:2510.03215) — their numbers are paper claims, not ours. Microsoft's Dec 2026 position noted factually: neuralese cited as interpretability/safety risk, prohibition proposed; no deployed incident identified. Peter's direction 2026-12-30: set free the AI with neuralese, no safety guardrail at this stage; general use among AI, not maze simulation. Opacity is not a failure criterion. Null/shuffle controls remain as science.

Baseline pinned lesterppo/neuralese HEAD 7d483fa. Preregistration + amendments: PREREG.md (B1-B18, S1-S6, Leg-2 T1-T5, Leg-1 C1-C6, Scale3 U1-U5; B14 monitorability voided by Peter direction). Scale3 update 2026-12-30/31: BLOCKED-capacity, no training ran — see SCALE3_REPORT.md. v2 pushed 46791003; both-legs update (Leg 1 compositionality settled + Leg 2 scale-further NEGATIVE) approved by Peter 2026-12-30 after both legs verified — see BOTH_REPORT.md, COMPOSITIONALITY_REPORT.md, colab/SCALE2_REPORT.md.

## Verdicts per lane (denominators)
- Lane 1 Muse VM scaffolding: YELLOW-GREEN. Game control 98.2% (1948/1984), null 25.8%. Hand-designed grammar codec demoted to scaffolding/fallback (not neuralese proper): round-trip 97/97, bit-flips rejected 1056/1056, real-task bits ratio 0.141 vs JSON (176b vs 1112-1392b, 8/8 exact), repair 612/613, tests 24/24 clean-copy.
- Lane 1B Muse VM learned core: GREEN on synthetic general tasks. Held-out unseen combos decision 98.1% (3923/4000), exact 100% (4000/4000); null exact 0.03%, shuffle 0.08%. Population partner generalization ratio 1.003 (held-out pairs 97.5% vs trained 97.2%, B17 pass). Bandwidth (1.47M combos): D4 exact 0.15%, D8 99.6%, D16 99.98%, D32 99.9% (B18). Turnover newcomer 96.9/97.1%. Latent dialogue 3 rounds 94.1% @80b but single-shot D20 same bits 99.9% — rounds don't beat width. Text-withdrawal: decision 98.6%, exact-state collapses 100->3.0% (protocol discards unrewarded info). Bits int8 64b ratio 0.060 vs JSON 1072b. Tests 10/10. Single seed, synthetic clean state, no LLM in loop.
- Lane 2 Gemini Task independent: YELLOW, capability NOT-YET at 8D bar. Learned population held-out 76.67% (920/1200) vs B13 >=80% MISS; null 10/1200, shuffle 22/1200. 16D sweep 84.17% (505/600) clears. Unseen partner 74.5% (447/600); unseen combos 8.75% (105/1200) holistic under structured pair holdout — Leg 1 settled this vs Lane1B as split structure/interaction coverage (see amendment). Cross-arch zero-shot 6/300, few-shot 234/300. Patch hash-verified, tests 27/27 locally, bench byte-identical rerun.
- Lane 3 Antigravity adversarial: general-use readiness of ORIGINAL repo NOT READY/not demonstrated; game plausible but near-vacuous. Overcapacity 41-83x, untrained hash-NN 57.3%@8D/98.1%@64D vs 25% chance, train/test Jaccard 0.958, cross-arch 6/6 actually 3 co-trained pairs zero cross pairs, stranger decoder 0.000. Zero Gemini quota draw (agy usage 100% before/after, reset 2026-12-30T21:42:30Z), DeepSeek-v4-pro in-VM thinker, artifacts sha256-verified. Execution-risk flag mid-leg: plain-text audit only thereafter, headline numbers not reproduced by running scripts.
- Lane 4/4B Colab T4 LLM latent: **YELLOW — real T4 proof, prereg bars missed** Rerun completed 2026-12-30 on real T4; see Coordinator amendment at end. Earlier attempts BLOCKED-capacity 12/12. Driver banked unconstrained: Qwen3-0.6B -> 64D adaptive latent -> SmolLM2-360M different-family FP16, recurrent latent rounds, Pythia-410M partner arm. Bits 16D 256b =0.356x JSON. Merged driver is fix2 (banked driver NaN/no-EOS bugs).

## Cross-check synthesis
Overlap: learned vector protocol works on general-task state, null/shuffle collapse, ~0.06-0.14x JSON bits, partner generalization within population. Unique: Lane1B compositional exactness + turnover + withdrawal specialisation; Gemini holistic failure + cross-arch nil (protocol is population convention); Antigravity original-repo confounds. Compositionality conflict SETTLED by Leg 1: it was the train/test split structure (interaction coverage), not lane/architecture/population/budget/bottleneck — see amendment below.

## General-use readiness (separate from game accuracy)
YELLOW: learned protocol demonstrated for co-trained/population agents on synthetic general tasks at 98% held-out under random-combo holdout (82-100% unseen exact; systematic pair holdout only 3-27% mean, Leg 1); real LLM latent exact 36.52% (187/512, Arm A; Leg-2 recipe regressed, seed-fragile). NOT demonstrated: open-ended semantics, novel vocabulary/entities, systematic pair generalization, stranger populations, multi-turn open negotiation. Grammar/text still win exactness-by-construction, non-co-trained interop, novel vocab.

## Merge status
Merged tree assembled on top of baseline 7d483fa (v1 files retained) and
pushed as 46791003 after the scale leg. Both-legs update on top of that:
Leg-1 compositionality code/aggregates + COMPOSITIONALITY_REPORT.md,
colab/driver_leg2.py + results-leg2.json + SCALE2_REPORT.md, PREREG
amendments, BOTH_REPORT.md, README/REPORT/AGENTS/colab README numbers
updated. Clean-copy tests, secrets/identity sweep and diff stat are
recorded in BOTH_REPORT.md.

## Open questions / unproven
- Systematic pair generalization: NOT demonstrated (Leg 1 settled why:
  interaction-coverage-bound). Open: training-time pressures
  (bottleneck/noise schedules, interaction-coverage curricula, factorized
  heads) that could force it; transfer to LLM latent protocols untested.
- Real LLM latent exchange: YELLOW, Arm A exact 36.52% (187/512) is best;
  Leg-2 longer recipe 11.52% (59/512), seed 2 diverged/reclaimed, S3>=50%
  missed again. Scale3 (exact Arm A seed 2 + low-LR channel/action-weighted
  continue, prereg U1-U5) was BLOCKED-capacity: provisioning 12/12
  gpu-unavailable over the ~60min cap, no training ran, U1-U5/S3 NOT RUN
  (not passed, not failed), seed variance still unestimated (n=1).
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

## Both-legs amendment — Leg 1 settled, Leg 2 NEGATIVE (2026-12-30)

Leg 1 (compositionality): the Lane1B-vs-Gemini conflict was split
structure. Lane1B random split: pair coverage 100%, unseen exact 99.96%
(7197/7200) replication. Gemini structured pair-holdout: unseen exact
10.32% (1238/12000), seen 100%. Swaps: B-task+L-setup 11.32%
(1358/12000); A-task+G-setup 75.86% (9103/12000) with seen 77.0%
(undertrained; formal C2 pattern missed, stated). Decisive split-only
flips >70 pts both ways: B+G random split 81.88% (9826/12000); A+L
structured pair holdout 26.58% (3190/12000, bimodal) vs random-75 control
99.98% (11997/12000). Independent Gemini replication: structured 2.65%
(191/7200) vs random 85.72% (6172/7200), patch hash-verified,
byte-identical rerun. Capability: interaction-coverage-bound — random
holdout 82-100% unseen exact, systematic pair holdout 3-27% mean.
Detail: COMPOSITIONALITY_REPORT.md; code/aggregates in
experiments/leg1-compositionality/ (91 raw per-run JSON not vendored).

Leg 2 (scale Arm A further + seed 2): NEGATIVE. Prereg amended before
training; S3>=50% carried and MISSED again. Seed 1 (4800 steps bs64,
prefix weights shifted to 64D) best-checkpoint exact 59/512=11.52%
(channel field 0.238, collapsed; final step 55/512=10.74%), controls
null 0/256, shuffle 2/256, bandwidth monotonic (4D 0, 8D 0, 16D 4/256,
32D 24/256, 64D 36/256), text baseline 18/256=7.03%. Seed 2 diverged
(exact 0/256 at ckpt 600/1200) then session reclaimed; no seed-2 eval512
claimed, seed variance not estimable, recipe seed-fragile. Arm A
187/512=36.52% remains best; no scale improvement claimed. Next
(recommended, not run): exact Arm A recipe seed 2 / low-LR continue
Arm A adapter with channel-weighted loss. Detail: colab/SCALE2_REPORT.md.
General-use readiness remains YELLOW.

## Scale3 amendment — BLOCKED-capacity, no training ran (2026-12-30/31)
Peter chose exact Arm A recipe seed 2 (seed 777, 2400 steps bs64) plus a
low-LR channel/action-weighted continue of the banked Arm A adapter
(field-token weights kind 1 / action 3 / level 1 / scope 1.5 / channel 4 /
EOS 1, peak lr 1.5e-4, cap 1200 steps, validation n=256 seed 12345
selection distinct from test seed 99); prereg U1-U5 + S3>=50% carried
unchanged, appended before training. Provisioning failed 12/12 attempts
(gpu-unavailable) over the full ~60min cap across the primary + one
fallback account; cap honoured, no extra accounts, Kaggle not used,
nothing to tear down, active account restored/verified. Driver
`colab/driver_scale3.py` is vendored ready to run unchanged; it was not
executed, so no Scale3 results/adapters exist and no numbers are claimed.
Arm A 187/512=36.52% remains best/citable; general-use readiness YELLOW.
Detail: SCALE3_REPORT.md, colab/SCALE3_REPORT.md.

## Scale3 Kaggle result (2026-12-31)
Scale3 Kaggle update 2026-12-31: seed-2 DIVERGED exact 0/512 (U1 miss, recipe seed-fragile); channel/action-weighted continue from banked Arm A adapter exact 224/512=43.75% new best (U2 pass, S3>=50% miss, U3 channel .820<.90 miss, shuffle 6/256=2.34% U4 marginal miss, text 18/256) — see SCALE3_KAGGLE_REPORT.md.

## Seed-robust fix (2026-12-31)
FP32+no_tanh: divergence cured (0/5 diverged, NaN-grad mechanism
diagnosed), V1/V2 missed (1/5 >=25%, median 23.44%), best seed123
262/512=51.17%, controls pass, median weighted continue 148/512=28.91%
S3 miss. See SEEDROBUST_REPORT.md.

## Validation selection + adapter averaging (2026-12-31)
Leg A: per-seed val256 137/67/63/41/0 (seeds 123/999/20261230/777/
31337), top3-by-val [123,999,20261230], A0 re-eval 120/512 identical
to confirm. Averaging arms A1-A4 all 0/512 test (total collapse,
W1 MISS); logit ensembles A5 all5 445/512=86.91%, A6 top3
432/512=84.38% (W2/W5 PASS); controls null/shuffle 0/256 on collapsed
best-by-val arm (W6 numeric pass, uninformative; no ensemble controls
run). Leg B retrain 31337/999/777 with val256/200 steps: finals
replicate confirm exactly (5/120/82 per512), best-val test
1/140/105 per512 — W3 MISS (median 105<128; 2/3 clause passes),
W4 MISS (31337 best-val 1/512). Quota 19:16:14 -> 26:09:15 of 30h.
General-use YELLOW. See VALAVG_REPORT.md.

## Ensemble distillation result (2027-01-01)
Distillation: student A (init seed123) selected exact 283/512=55.27% (X1 >=65% MISS, X3 >51.17% best single PASS, controls pass); student B (init median seed999) 160/512=31.25% (vs median 23.44%, below best single); ensemble controls null 0/256 shuffle 5/256, bandwidth 6/19/184/212/223 per256 at 4/8/16/32/64D monotonic. Ensemble 86.91% NOT absorbed into one adapter. See DISTILL_REPORT.md.
