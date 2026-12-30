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

Preregistration: `PREREG.md` (bars B1–B18; B14 monitorability voided by
project direction). Four independent lanes; disagreements are kept, not
averaged away.

| Lane | Verdict | Headline numbers |
|---|---|---|
| 1 — scaffolding + CLI (`neuralese_v2/`) | YELLOW-GREEN | Game control 98.2% (1948/1984), null 25.8%. Hand-designed grammar codec = scaffolding/fallback, **not** neuralese proper: round-trip 97/97, bit-flips rejected 1056/1056, real-task bits 0.141× JSON (176b vs 1112–1392b, 8/8 exact), repair 612/613, tests 24/24 |
| 1B — learned core (`learned_neuralese/`) | GREEN (synthetic) | Held-out unseen combos: decision 98.1% (3923/4000), exact 100% (4000/4000); null exact 0.03%, shuffle 0.08%. Partner generalization ratio 1.003 (held-out pairs 97.5% vs trained 97.2%). Bandwidth: D8 exact 99.6%, D16 99.98% (D4 0.15%). int8 64b = 0.060× JSON (1072b). Tests 10/10. Single seed, synthetic clean state, no LLM in loop |
| 2 — independent Gemini leg (`experiments/lane2-gemini/`) | YELLOW | Held-out 76.67% (920/1200) — preregistered ≥80% bar **missed** at 8D; 16D sweep 84.17% (505/600) clears. Unseen partner 74.5% (447/600); unseen combos 8.75% (105/1200), holistic. Tests 27/27 |
| 3 — adversarial audit of v1 (`experiments/lane3-antigravity/`, `experiments/falsification_harness.py`) | Original NOT READY | v1 game plausible but near-vacuous: channel overcapacity 41–83×, untrained hash-NN 57.3%@8D / 98.1%@64D vs 25% chance, train/test Jaccard 0.958, "cross-arch 6/6" = 3 co-trained pairs, zero cross pairs, stranger decoder 0.000 |
| 4 — Colab T4 LLM latent (`colab/`) | **YELLOW — scaled: Arm A 36.5% exact** | Scale leg 2026-12-30 (EOS-corrected eval): longer training SmolLM2-360M exact 187/512=36.52% vs corrected baseline 42/512=8.20%, null 0/256, shuffle 5/256; bigger 1.7B receiver 39/512=7.62% (bar missed); text baseline 7.03% (360M) / 63.28% (1.7B). See `colab/SCALE_REPORT.md` |

### The key open question: compositionality conflict

Lane 1B generalizes compositionally (unseen combos exact 100%, 4000/4000);
Lane 2's protocol is holistic (unseen combos 8.75%, 105/1200). Task
entropy, architecture, and training differ between the lanes, so which
factor decides compositionality is **not settled**. Both results stand.

### General-use readiness: YELLOW

Demonstrated: a learned vector protocol for co-trained/population agents on
synthetic general tasks at ~98% held-out, ~0.06–0.14× JSON bits, partner
generalization within a population, null/shuffle collapse.
Not demonstrated: open-ended semantics, novel vocabulary/entities, real LLM
agents (Colab leg unproven), stranger populations, multi-turn open
negotiation. Grammar/text still win exactness-by-construction,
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
  (`learned_run_experiment.py`)
- `colab/` — LLM latent driver (Qwen3-0.6B → 64D adaptive latent →
  SmolLM2-360M, different family, FP16; recurrent latent rounds; Pythia-410M
  partner arm). **YELLOW on real T4, bars missed** — see `colab/README.md`
- `PREREG.md`, `REPORT.md` — preregistration and full lane report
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
