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
- Independent Lane 2 (Gemini) disagrees on compositionality: held-out
  76.67% (920/1200), ≥80% bar missed at 8D, 16D 84.17% (505/600), unseen
  combos 8.75% (105/1200) holistic vs Lane 1B exact 100%. **This conflict
  is the key open question** — do not paper over it; see
  `experiments/lane2-gemini/SUMMARY.md`.
- Lane 3 adversarial audit: v1 general-use readiness NOT READY; game
  near-vacuous (overcapacity 41–83×, hash-NN 57.3%@8D/98.1%@64D vs 25%
  chance, train/test Jaccard 0.958, stranger decoder 0.000). See
  `experiments/lane3-antigravity/SUMMARY.md` and
  `experiments/falsification_harness.py` before citing any v1 number.
- `colab/` LLM latent: **YELLOW, scaled** — Arm A longer training exact
  187/512=36.52% (EOS-corrected; baseline corrected 42/512=8.20%), null
  0/256, shuffle 5/256; Arm B 1.7B receiver 39/512=7.62% missed its bar;
  text 18/256=7.03% (360M) vs 162/256=63.28% (1.7B) — latent>text only
  for the small pair. See `colab/SCALE_REPORT.md`. Eval must truncate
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
```
v1 entry points (`referential_game.py`, `hermes_plugin.py`, `xarch.py`,
`maze_*.py`) are historical diagnostics needing torch; audit caveats above
apply to their numbers.
