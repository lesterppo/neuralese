# Neuralese v2 scale leg — Colab T4 (2026-12-30)

Peter: "Scale Colab training first, push after." Prereg scale bars S1–S6 in
PREREG.md (amended before training). Sender Qwen3-0.6B frozen → 64D tanh z →
translator → 16 soft embeddings → frozen receiver. FP16 only, Tesla T4
15,360 MiB cc7.5 verified. Held-out unseen combos + unseen phrasing.

## Headline (EOS-truncation corrected eval)
The scale driver originally generated 12 tokens without stopping at EOS;
junk appended after EOS corrupted the channel field and exact-match
(Arm A raw exact 2/512). Corrected eval (`eval_eosfix.py`, truncate at
first EOS) re-ran on the saved adapters; the fix2 baseline adapter was
also re-evaluated corrected for a like-for-like comparison.

| Arm | Config | Exact (corrected) | Fields kind/action/level/scope/channel |
|---|---|---:|---|
| fix2 baseline | SmolLM2-360M, 4000×bs16 | **42/512 = 8.20%** (raw 35/512=6.84%) | .986/.525/.406/.606/.828 |
| A longer | SmolLM2-360M, 2400×bs64 (153,600 ex, lr 8e-4) | **187/512 = 36.52%** | .998/.615/.916/.785/.838 |
| B bigger receiver | SmolLM2-1.7B, 2000×bs32 (64,000 ex, lr 6e-4) | **39/512 = 7.62%** | .967/.430/.441/.475/.781 |

Arm A is 4.5× the corrected baseline. Bigger receiver did **not** help at
this budget — it learned slower per example (level/scope fields weak).

## Controls / baselines (corrected)
- Arm A null 0/256, shuffle 5/256=1.95%. Arm B null 0/256, shuffle 1/256.
- Valid 4-shot text-extraction baseline: 360M receiver 18/256=7.03%;
  1.7B receiver 162/256=63.28%. Latent beats text only for the 360M pair
  (36.5% vs 7.0%); with a capable receiver text wins by a wide margin
  (63.3% vs 7.6%). No general latent>text claim.
- Bandwidth exact (n=256): Arm A 4D 0, 8D 0, 16D 28/256=10.94%,
  32D 78/256=30.47%, 64D 93/256=36.33% (monotonic).
  Arm B 4D 0, 8D 2, 16D 1, 32D 4, 64D 20/256=7.81% (near-monotonic).
- Checkpoint curve Arm A (raw eval, EOS bug): exact 0/256 @750,
  6/256 @1500, 1/256 @2250 — raw curve is eval-corrupted; loss
  10.85 → 0.0044 by step 2399. Arm B loss → 0.087.
- Peak VRAM: Arm A 8.53 GiB, Arm B 9.11 GiB.

## Prereg grading
- S1 Arm A ≥20%: **PASS** (36.52%).
- S2 Arm B ≥30%: **MISS** (7.62%).
- S3 best ≥50% (B9): **MISS** (36.52%).
- S4 valid text baseline: done (above); latent>text only 360M pair.
- S5 null/shuffle ≤2%: **PASS** (A 0/1.95%, B 0/0.39%).
- S6 bandwidth curve: done, monotonic for Arm A.

## Honest boundaries
- Single seed per arm. Second seed of Arm B started but the session was
  reclaimed mid-training (client disconnect after a runtime restart);
  no seed-2 numbers claimed. First scale session likewise reclaimed at
  Arm A checkpoint 750; the completed run is the second session.
- Disclosed changes vs fix2: batch/LR, prefix weights shifted to 64D,
  token caching + vectorized loss. Attribution to "longer training" is
  therefore approximate, not isolated.
- Task is synthetic 5-field state (14 bits); open-ended semantics,
  novel vocabulary, stranger agents remain unproven. General-use
  readiness stays YELLOW.
- Adapters saved locally by the run (not committed, ~35–71 MB each);
  drivers + result JSONs in this directory reproduce the leg.

Files: `driver_scale.py` (EOS fix applied), `eval_eosfix.py`,
`results-scale.json` (raw), `results-evalfix.json` (corrected A/B),
`results-fix2-evalfix.json` (corrected baseline).
