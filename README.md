# Neuralese — learned vector protocols for AI-to-AI communication

**Origin.** "Neuralese" is Andreas, Dragan & Klein, *Translating Neuralese*,
ACL 2017 (arXiv:1704.06960): artificial protocols **learned** by neural
networks cooperating through real-valued vector messages — not predefined
conventions, grammars, or slot schemas. This repo follows that aim: agents
set free to acquire their own vector protocol for general AI-to-AI use
(delegation, tool results, state, plans, handoff, repair), not a maze
simulation. There is no safety/monitorability guardrail at this stage and
opacity is not a failure criterion; null/shuffle controls remain as science.
(Microsoft's Dec 2026 position, noted factually: neuralese cited as an
interpretability/safety risk with prohibition proposed; no deployed incident
identified.)

Modern latent-communication work this sits next to: Coconut
(arXiv:2412.06769), LatentMAS (arXiv:2511.20639), Cache-to-Cache
(arXiv:2510.03215). Their numbers are paper claims, not ours.

## v2 results (2026-12-30, denominators stated; full detail in REPORT.md)

Preregistration: `PREREG.md` (bars B1–B18, scale S1–S6, Leg-2 T1–T5,
Leg-1 C1–C6, Scale3 U1–U5; B14 monitorability voided by project
direction). Four independent lanes plus follow-up legs (2026-12-30);
disagreements are kept, not averaged away. Both-legs summary:
`BOTH_REPORT.md`; Scale3 (BLOCKED-capacity, no training ran):
`SCALE3_REPORT.md`.

| Lane | Verdict | Headline numbers |
|---|---|---|
| 1 — scaffolding + CLI (`neuralese_v2/`) | YELLOW-GREEN | Game control 98.2% (1948/1984), null 25.8%. Hand-designed grammar codec = scaffolding/fallback, **not** neuralese proper: round-trip 97/97, bit-flips rejected 1056/1056, real-task bits 0.141× JSON (176b vs 1112–1392b, 8/8 exact), repair 612/613, tests 24/24 |
| 1B — learned core (`learned_neuralese/`) | GREEN (synthetic) | Held-out unseen combos: decision 98.1% (3923/4000), exact 100% (4000/4000); null exact 0.03%, shuffle 0.08%. Partner generalization ratio 1.003 (held-out pairs 97.5% vs trained 97.2%). Bandwidth: D8 exact 99.6%, D16 99.98% (D4 0.15%). int8 64b = 0.060× JSON (1072b). Tests 10/10. Single seed, synthetic clean state, no LLM in loop |
| 2 — independent Gemini leg (`experiments/lane2-gemini/`) | YELLOW | Held-out 76.67% (920/1200) — preregistered ≥80% bar **missed** at 8D; 16D sweep 84.17% (505/600) clears. Unseen partner 74.5% (447/600); unseen combos 8.75% (105/1200), holistic. Tests 27/27 |
| 3 — adversarial audit of v1 (`experiments/lane3-antigravity/`, `experiments/falsification_harness.py`) | Original NOT READY | v1 game plausible but near-vacuous: channel overcapacity 41–83×, untrained hash-NN 57.3%@8D / 98.1%@64D vs 25% chance, train/test Jaccard 0.958, "cross-arch 6/6" = 3 co-trained pairs, zero cross pairs, stranger decoder 0.000 |
| 4 — Colab T4 LLM latent (`colab/`) | **YELLOW — Arm A 36.52% exact remains best; Leg-2 scale-further NEGATIVE** | Scale leg (EOS-corrected): Arm A exact 187/512=36.52% vs corrected baseline 42/512=8.20%, null 0/256, shuffle 5/256; 1.7B receiver 39/512=7.62% (bar missed); text 7.03% (360M) / 63.28% (1.7B). Leg 2 (2× steps + prefix-weight shift): seed 1 exact 59/512=11.52% (channel field collapsed to 0.238), seed 2 diverged (0/256) then reclaimed, S3 ≥50% missed again — no scale improvement claimed. Scale3 (exact Arm A seed-2 + channel/action-weighted continue, prereg U1–U5): **BLOCKED-capacity, provisioning 12/12 gpu-unavailable over ~60min, no training ran, no numbers claimed**. See `colab/SCALE_REPORT.md`, `colab/SCALE2_REPORT.md`, `colab/SCALE3_REPORT.md` |
| Leg 1 — compositionality conflict (`experiments/leg1-compositionality/`) | **SETTLED: split structure** | Random combo holdout (all factor pairs seen in training): unseen exact 82–100%. Systematic pair holdout (a factor pair never co-occurred): 3–27% mean, failure localized to the held-out pair. Split-only flips >70 pts both ways (81.88% 9826/12000; 26.58% 3190/12000); independent Gemini replication 2.65% (191/7200) structured vs 85.72% (6172/7200) random. See `COMPOSITIONALITY_REPORT.md` |

### Compositionality: settled — interaction-coverage-bound (Leg 1)

Lane 1B (unseen combos exact 100%, 4000/4000) held out *random*
combinations: every factor pair/triple in an unseen combo had co-occurred
in training (pair coverage 100%; replication unseen exact 99.96%,
7197/7200). Lane 2 (unseen combos 8.75%, 105/1200) held out a
*structured diagonal*: unseen combos contain a factor pair that never
co-occurred in training (replication 10.32%, 1238/12000). Flipping only
the split flips the result >70 points in both directions (Gemini setup +
random split 81.88%, 9826/12000; Lane1B setup + structured pair holdout
26.58%, 3190/12000, bimodal across seeds); setup swaps do not rescue or
break either task (11.32%, 1358/12000; 75.86%, 9103/12000 undertrained —
formal C2 pattern missed, stated in the report). Independent Gemini
replication: structured 2.65% (191/7200) vs random 85.72% (6172/7200),
patch hash-verified, byte-identical rerun. Capability statement:
compositional generalization here is **interaction-coverage-bound** —
random holdout 82–100% unseen exact, systematic pair holdout 3–27% mean.
Neither lane's headline alone shows systematic compositional
generalization, nor general holism. Full detail:
`COMPOSITIONALITY_REPORT.md`.

### General-use readiness: YELLOW

Demonstrated: a learned vector protocol for co-trained/population agents on
synthetic general tasks at ~98% held-out, ~0.06–0.14× JSON bits, partner
generalization within a population, null/shuffle collapse.
Not demonstrated: open-ended semantics, novel vocabulary/entities,
systematic pair generalization (Leg 1), stranger populations, multi-turn
open negotiation. Real LLM latent exchange is proven only at Arm A
36.52% exact (187/512); the Leg-2 longer-training recipe regressed to
11.52% (59/512) and is seed-fragile; Scale3 seed-2/continue was
BLOCKED-capacity (12/12 provisioning failures, nothing ran) — Arm A
remains the citable number, seed variance still unestimated (n=1). Grammar/text still win exactness-by-construction,
non-co-trained interop, and novel vocabulary.

## Layout

- `learned_neuralese/` — the learned core: `protocol.py` (sender/receiver
  MLPs trained end-to-end, no hand-designed message semantics),
  `population.py` (population training, turnover/onboarding, latent dialogue)
- `neuralese_v2/` — scaffolding layer: typed grammar codec, interop
  negotiation, repair dialogue, CLI (`python3 -m neuralese_v2 demo|encode|decode|validate|negotiate|bench`)
- `tests/` — both suites: `python3 -m unittest discover -s tests`
  (numpy required; protocol scaffolding itself is stdlib-only)
- `experiments/` — per-lane results JSON + write-ups, Lane 2 summary,
  Lane 3 falsification harness, learned-core experiment runner
  (`learned_run_experiment.py`), Leg-1 compositionality code + aggregated
  results (`leg1-compositionality/`; 91 raw per-run JSON not vendored)
  incl. independent Gemini replication (`gemini-replication/`)
- `colab/` — LLM latent drivers (Qwen3-0.6B → 64D adaptive latent →
  SmolLM2-360M, different family, FP16): `driver_4b.py` (fix2),
  `driver_scale.py` (Arm A, best), `driver_leg2.py` (Leg 2, NEGATIVE),
  `driver_scale3.py` (Scale3, BLOCKED-capacity, not executed),
  `eval_eosfix.py`, results JSON, `SCALE_REPORT.md`, `SCALE2_REPORT.md`,
  `SCALE3_REPORT.md`
- `PREREG.md`, `REPORT.md`, `COMPOSITIONALITY_REPORT.md`, `BOTH_REPORT.md`,
  `SCALE3_REPORT.md` — preregistration (incl. Leg-1/Leg-2/Scale3
  amendments), full lane report, compositionality settlement, both-legs
  merge summary, Scale3 blocked-capacity report
- v1 files (`referential_game.py`, `maze_*.py`, `hermes_plugin.py`, …) are
  retained as historical diagnostics; Lane 3's audit of their claims is in
  `experiments/lane3-antigravity/SUMMARY.md`. Communication must be the only
  path to reward — the maze failed exactly because it wasn't.

## Quick start

```bash
pip install numpy
python3 -m unittest discover -s tests
python3 -m neuralese_v2 demo
echo '{"act":"delegate","tool":"search","object":"task","deadline_min":30}' \
  | python3 -m neuralese_v2 encode
python3 experiments/learned_run_experiment.py   # full Lane 1B rerun
```

## License

MIT

## Scale3 Kaggle result (2026-12-31)
Scale3 Kaggle update 2026-12-31: seed-2 DIVERGED exact 0/512 (U1 miss, recipe seed-fragile); channel/action-weighted continue from banked Arm A adapter exact 224/512=43.75% new best (U2 pass, S3>=50% miss, U3 channel .820<.90 miss, shuffle 6/256=2.34% U4 marginal miss, text 18/256) — see SCALE3_KAGGLE_REPORT.md.

## Seed-robust fix result (2026-12-31)
FP32+no_tanh cures NaN divergence (mechanism: FP16 overflow -> NaN grads ->
optimizer steps skipped; loss-scale/grad-zeroing do not cure). Confirm
5 seeds exact/512: 126/82/262/120/5, median 23.44%, best seed123
51.17% (first S3>=50% crossing, single-seed), V1/V2 robustness bars
MISSED, zero diverged, controls pass, median continue 28.91% (S3 miss).
Exact variance remains binding. See SEEDROBUST_REPORT.md.

## Validation selection + adapter averaging result (2026-12-31)
Weight averaging the 5 confirm adapters collapses to 0/512 under
uniform/trimmed/sign-aware rules (W1 MISS); logit ensemble of the same
adapters reaches 445/512=86.91% all5, 432/512=84.38% top3-by-val
(W2/W5 PASS, ensembles labelled, 5x/3x inference forwards).
Validation checkpoint selection on retrained seeds 31337/999/777:
best-val test 1/140/105 per512 vs final 5/120/82 (finals replicate
confirm exactly); W3 median>=128 MISS (105), W4 rescue MISS, W6
controls 0/256 on collapsed arm (caveat in report). Best single
adapter remains seed123 262/512=51.17%. See VALAVG_REPORT.md.

## Ensemble distillation result (2027-01-01)
Distillation: student A (init seed123) selected exact 283/512=55.27% (X1 >=65% MISS, X3 >51.17% best single PASS, controls pass); student B (init median seed999) 160/512=31.25% (vs median 23.44%, below best single); ensemble controls null 0/256 shuffle 5/256, bandwidth 6/19/184/212/223 per256 at 4/8/16/32/64D monotonic. Ensemble 86.91% NOT absorbed into one adapter. See DISTILL_REPORT.md.
