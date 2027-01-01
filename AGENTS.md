# AGENTS.md — Neuralese project guide for AI agents

## What this project is
Neuralese in the original sense (Andreas, Dragan & Klein, ACL 2017,
arXiv:1704.06960): **learned** real-valued vector protocols between AI
agents, for general use (delegation, tool results, state, plans, handoff,
repair) — not predefined grammars and not a maze simulation. Agents are set
free to acquire their own protocol; there is no safety/monitorability
guardrail at this stage and opacity is not a failure criterion.
Null/shuffle controls are science and stay.

## State as of v2 (2026-12-30) — read REPORT.md + PREREG.md first
- `learned_neuralese/` learned core: GREEN on synthetic general tasks.
  Held-out unseen combos decision 98.1% (3923/4000), exact 100% (4000/4000),
  null exact 0.03%; partner ratio 1.003; D8 exact 99.6%, D16 99.98%;
  int8 64b = 0.060× JSON. Single seed, synthetic clean state, no LLM.
- `neuralese_v2/` grammar codec + CLI: scaffolding/fallback only, explicitly
  not neuralese proper. Game control 98.2% (1948/1984), null 25.8%;
  bits 0.141× JSON; tests 24/24 (learned suite 10/10).
- Compositionality conflict **SETTLED (Leg 1, 2026-12-30)**: it was split
  structure / interaction coverage. Lane 2 held-out 76.67% (920/1200),
  ≥80% bar missed at 8D, unseen combos 8.75% (105/1200) under structured
  pair holdout (replication 10.32%, 1238/12000); Lane 1B random holdout
  replication 99.96% (7197/7200), pair coverage 100%. Split-only flips
  >70 pts both ways (81.88% 9826/12000; 26.58% 3190/12000 bimodal);
  swaps 11.32% (1358/12000) / 75.86% (9103/12000, undertrained, C2 formal
  pattern missed); Gemini replication structured 2.65% (191/7200) vs
  random 85.72% (6172/7200). Claim only: interaction-coverage-bound
  (random 82–100%, systematic pair 3–27% mean). See
  `COMPOSITIONALITY_REPORT.md`, `experiments/leg1-compositionality/`.
- Lane 3 adversarial audit: v1 general-use readiness NOT READY; game
  near-vacuous (overcapacity 41–83×, hash-NN 57.3%@8D/98.1%@64D vs 25%
  chance, train/test Jaccard 0.958, stranger decoder 0.000). See
  `experiments/lane3-antigravity/SUMMARY.md` and
  `experiments/falsification_harness.py` before citing any v1 number.
- `colab/` LLM latent: **YELLOW — Arm A remains best, Leg 2 NEGATIVE,
  Scale3 BLOCKED-capacity (nothing ran)**.
  Arm A exact 187/512=36.52% (EOS-corrected; baseline corrected
  42/512=8.20%), null 0/256, shuffle 5/256; Arm B 1.7B 39/512=7.62%;
  text 18/256=7.03% (360M) vs 162/256=63.28% (1.7B). Leg 2 (2× steps +
  prefix shift, S3≥50% carried, missed again): seed 1 59/512=11.52%
  (channel 0.238 collapsed), null 0/256, shuffle 2/256, bandwidth
  monotonic, text 18/256; seed 2 diverged 0/256 then reclaimed, no
  eval512, variance not estimable, recipe seed-fragile. Scale3 (exact
  Arm A seed 2 seed777 + low-LR continue, field weights kind1/action3/
  level1/scope1.5/channel4/EOS1, val seed12345 selection, prereg U1-U5 +
  S3 carried): provisioning 12/12 gpu-unavailable over ~60min cap
  2026-12-30/31, **no training ran, no Scale3 numbers**; driver
  `colab/driver_scale3.py` vendored ready to run unchanged on a fresh
  order. Do not claim scale improvement or seed variance (still n=1).
  See `colab/SCALE_REPORT.md`, `colab/SCALE2_REPORT.md`,
  `colab/SCALE3_REPORT.md`, `BOTH_REPORT.md`. Eval must truncate
  generation at first EOS or exact-match is corrupted.
- General-use readiness overall: YELLOW. Not demonstrated: open-ended
  semantics, novel vocabulary, stranger populations,
  multi-turn open negotiation.

## Rules for working here
- Denominators always: every accuracy claim carries n/N and its control
  (null/shuffle/chance). A missed preregistered bar is reported missed.
- Grammar/slots are eval scaffolding and fallback, never the forced message
  format for the learned core; no hand-designed message semantics in
  `learned_neuralese/`.
- Communication must be the only path to reward in any game/diagnostic
  (the v1 maze failed because the receiver had radar).
- Watch channel overcapacity: state distinct messages vs channel bits
  before calling anything emergence (Lane 3's main confound).
- No credentials in the tree, ever. No local paths, account names, or
  session IDs in committed files. Commit identity: noreply only.
- Push only on the owner's explicit approval for this repo.

## Run
```bash
pip install numpy
python3 -m unittest discover -s tests        # both suites
python3 -m neuralese_v2 demo                 # scaffolding CLI
python3 experiments/learned_run_experiment.py  # Lane 1B full rerun
python3 experiments/falsification_harness.py   # Lane 3 confound harness
python3 experiments/leg1-compositionality/audit.py  # Leg-1 split audit
```
v1 entry points (`referential_game.py`, `hermes_plugin.py`, `xarch.py`,
`maze_*.py`) are historical diagnostics needing torch; audit caveats above
apply to their numbers.

## Scale3 Kaggle result (2026-12-31)
Scale3 Kaggle update 2026-12-31: seed-2 DIVERGED exact 0/512 (U1 miss, recipe seed-fragile); channel/action-weighted continue from banked Arm A adapter exact 224/512=43.75% new best (U2 pass, S3>=50% miss, U3 channel .820<.90 miss, shuffle 6/256=2.34% U4 marginal miss, text 18/256) — see SCALE3_KAGGLE_REPORT.md.

## Seed-robust result (2026-12-31)
FP16 training NaN-grad divergence diagnosed (overflow through frozen
models, steps skipped); FP32+no_tanh cures divergence (0/5), best exact
262/512=51.17% seed123, median 23.44%, V1/V2 missed — exact variance
binding, FP32 ~3.4x slower. See SEEDROBUST_REPORT.md. Do not train this
adapter FP16 and expect seed robustness.

## Valavg result (2026-12-31)
Do NOT weight-average independently-initialised adapters: uniform/
trimmed/sign-aware all collapse to 0/512. Logit ensemble of 5 confirm
adapters = 445/512=86.91% (top3 432/512) — complementary seed errors,
but 5x inference, ensemble controls not yet run. Val checkpoint
selection gains +20/+23 items on viable seeds, does not rescue bad
seed (W3/W4 missed); retrained finals replicate confirm exactly.
See VALAVG_REPORT.md.

## Ensemble distillation result (2027-01-01)
Distillation: student A (init seed123) selected exact 283/512=55.27% (X1 >=65% MISS, X3 >51.17% best single PASS, controls pass); student B (init median seed999) 160/512=31.25% (vs median 23.44%, below best single); ensemble controls null 0/256 shuffle 5/256, bandwidth 6/19/184/212/223 per256 at 4/8/16/32/64D monotonic. Ensemble 86.91% NOT absorbed into one adapter. See DISTILL_REPORT.md.
