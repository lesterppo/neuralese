# Neuralese Scale3 — Arm A seed-2 + channel/action-weighted continue: BLOCKED-capacity (2026-12-30/31 HKT)

Peter chose this leg; flag override carried. Prereg amendment Scale3 appended
BEFORE training (`PREREG.md`, 2026-12-30 23:17 HKT): bars U1–U5 + S3 ≥50%
carried unchanged, not re-barred. **No training ran: Colab T4 provisioning
failed 12/12 attempts over the full ~60min cap. No Scale3 numbers exist and
none are claimed. Arm A 187/512 = 36.52% remains the citable Colab number;
general-use readiness stays YELLOW.**

## What was prepared (ready to run unchanged on a fresh order)
- Leg A seed-2: EXACT Arm A recipe, only training seed 20261230 -> 777.
  Qwen3-0.6B frozen -> 64D tanh z -> 16 soft embeddings ->
  SmolLM2-360M-Instruct FP16 T4, 2400 steps bs64 lr 8e-4 cosine
  (100 warmup, floor 10%), prefix weights [1,1,2,3,9] over 4/8/16/32/64D,
  corrected-EOS eval only (truncate at first EOS, stop generation early),
  test n=512 seed 99, null/shuffle n=256, bandwidth 4/8/16/32/64D n=256.
  (Note: vendored `driver_scale.py` says steps=3000 in code; the actual
  Arm A run was 2400 steps — Scale3 uses 2400.)
- Leg B continue: low-LR continue from the banked Arm A adapter
  (sha256 e78b6a60f1c0ac3a624277f2fa07c38e43db545ec25dd9d2f0d025e4354eb7cd,
  verified locally before provisioning; upload route confirmed available,
  driver re-verifies hash on-VM and regenerates Arm A seed-1 in-session,
  stating it, only if missing/mismatched). Fixed before training:
  peak lr 1.5e-4 cosine (50 warmup, floor 10%), bs64, cap 1200 steps,
  prefix weights original [1,1,2,3,9], data seed 20261231, field-token
  loss weights kind=1.0 action=3.0 level=1.0 scope=1.5 channel=4.0 EOS=1.0
  (channel highest — it collapsed to 0.238 in Scale2; action second — Arm A
  bottleneck 0.615). Token->field mapping via prefix-tokenization spans,
  with span verification on samples banked in results before weighted
  training. Checkpoint every 200 steps; selection on validation n=256
  seed 12345 (distinct from test seed 99; step-0 init is a candidate);
  stop after 3 checkpoints with no validation exact improvement or cap;
  final test n=512 seed 99 for selected AND final checkpoint;
  controls/bandwidth at selected; paired field movement vs Arm A.
- Driver `colab/driver_scale3.py` (py_compile clean; sha256 in Files below)
  banks `results_scale3.json` after every phase/checkpoint and saves
  seed2 / continue-best / continue-last adapters. It was NOT executed:
  no GPU was ever provisioned, so span-check, training and evals did not run.

## Provisioning (honest infra record)
- Isolated registry, one fallback account, spaced ~5min retries, ~60min cap:
  attempts 1–12 (2026-12-30 23:19 to 2026-12-31 00:17 HKT) all returned
  gpu-unavailable / capacity, alternating the primary and the one fallback
  account (account/session identifiers scrubbed from this vendored copy).
  Cap reached at 3600s; provisioning stopped per prereg, no extra accounts
  tried, Kaggle not used (not authorized).
- Nothing to tear down (no session created). Active account restored and
  verified after the cap.

## Prereg grading (U1–U5, S3): all NOT RUN — BLOCKED, not failed, not passed
- U1 seed-2 exact >=25% n=512 + variance n=2: NOT RUN (no seed-2 training).
- U2 continue selected exact >36.52% n=512: NOT RUN.
- S3 best exact >=50% n=512 (carried): NOT RUN; still missed by every
  completed leg (best remains Arm A 187/512 = 36.52%).
- U3 continue channel >=.90 and action >.615: NOT RUN.
- U4 controls/bandwidth at seed-2 and continue-selected: NOT RUN.
- U5 text baseline: carried 18/256 = 7.03% (scale leg); rerun NOT RUN.
Seed variance at the Arm A point remains unestimated (n=1 completed seed);
whether channel/action-weighted continue helps remains unknown.

## Files
Vendored: this report (repo root + `colab/SCALE3_REPORT.md`),
`colab/driver_scale3.py` (sha256 5b9ea33be99af7b4aecca76ee6d09e0bc2ea033f78c830e76b16cdb68452a2ec),
prereg Scale3 amendment in `PREREG.md`. No results JSON and no adapters
exist for Scale3 (nothing ran); host provision logs are not vendored.
Baseline for any rerun: Arm A exact 187/512 = 36.52%, fields
kind/action/level/scope/channel .998/.615/.916/.785/.838, null 0/256,
shuffle 5/256, text 18/256 = 7.03%.

## Scale3 Kaggle result (2026-12-31)
Scale3 Kaggle update 2026-12-31: seed-2 DIVERGED exact 0/512 (U1 miss, recipe seed-fragile); channel/action-weighted continue from banked Arm A adapter exact 224/512=43.75% new best (U2 pass, S3>=50% miss, U3 channel .820<.90 miss, shuffle 6/256=2.34% U4 marginal miss, text 18/256) — see SCALE3_KAGGLE_REPORT.md.
