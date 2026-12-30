# Neuralese Scale3 on Kaggle — seed-2 diverged, weighted continue 43.75% new best (2026-12-31 HKT)

Peter chose Kaggle lesteryannes after Colab Scale3 BLOCKED-capacity (12/12
gpu-unavailable). Recipe/prereg UNCHANGED (U1–U5 + S3, driver_scale3.py);
only paths adapted. Private kernel
`lesteryannes/neuralese-scale3-seed2-weighted-continue`, private dataset
`lesteryannes/neuralese-arma-adapter` (banked Arm A adapter, sha256
e78b6a60…eb7cd verified in-kernel in v2). Quota before: GPU 1:16:09 used /
30h; after both kernels 3:05:34 used (~26.9h left). Tesla T4 cc7.5 FP16,
peak VRAM 8.54 GiB (v1) / 8.52 GiB (v2), torch 2.11.0+cu130.
v1 queue ~37min, run 5299s; v2 run 1198s.

## Leg A seed-2 (v1): DIVERGED — U1 MISS
Exact Arm A recipe, seed 777, 2400 steps bs64: loss flat ~10.5–10.9 from
step 0, exact **0/512**, all fields 0.000, null 0/256, shuffle 0/256,
bandwidth all 0. U1 (seed-2 ≥25%) **MISSED**. Seed variance at the Arm A
point is now measured and extreme: seed 20261230 exact 187/512=36.52%,
seed 777 exact 0/512. The recipe is seed-fragile — roughly a coin flip
between learning and never leaving the loss plateau (consistent with
Scale2 seed-2 divergence). Arm A 36.52% must be read as a best-seed
number, not a recipe expectation.

## Leg B weighted continue
v1 infra fault (disclosed, superseded): dataset pushed seconds before the
kernel did not mount in v1, so Leg B ran from an in-session regenerated
Arm A seed-1 adapter (exact 78/512=15.23%, channel 0.350 — itself far
below banked Arm A, further seed/environment sensitivity) and reached
102/512=19.92%. v1 Leg B numbers are NOT the preregistered continue.
v2 (dataset READY, adapter sha256 match verified in-kernel, abort-if-missing):
low-LR 1.5e-4, bs64, 1200 steps, field weights kind1/action3/level1/
scope1.5/channel4, validation n=256 seed12345 selection, best ckpt step 1000
(val 110/256; step-0 init val 100/256).
- Selected exact **224/512 = 43.75%** — **U2 PASS** (>36.52%, +7.23pts,
  new best). Final ckpt 209/512=40.82%.
- Fields kind/action/level/scope/channel **1.000/.670/.930/.813/.820**
  vs Arm A .998/.615/.916/.785/.838: action +.055, scope +.028, level
  +.014, kind +.002, channel −.018. **U3 MISS** (channel .820 < .90;
  action .670 > .615 half met). Channel weighting did not raise channel.
- **S3 ≥50% MISS** (43.75%), carried bar still unmet by every leg.
- U4: null 0/256 PASS; shuffle 6/256=2.34% **MISS** (>2% bar, marginal);
  seed-2 controls 0/256 (vacuous, diverged). Bandwidth selected:
  4D 0, 8D 5, 16D 42, 32D 94, 64D 116 /256 monotonic.
- U5 text baseline rerun 18/256=7.03%, identical to carried. Latent
  43.75% > text 7.03% for this 360M pair only; 1.7B text 63.28% still
  wins wide — no general latent>text claim.

## Verdict
Scale3 YELLOW-GREEN on continue, NEGATIVE on seed replication. Best exact
now **224/512=43.75%** (weighted continue). General-use readiness remains
YELLOW: synthetic 5-field task, seed-fragile training, stranger/open-ended
unproven, S3 unmet.

## Files
Vendored: this report (repo root + colab/), colab/kernel_scale3.py
(sha256 871fa4d2…), colab/kernel_scale3_legb.py (0ed52091…),
colab/results-scale3-kaggle-v1.json (a744f0d8…),
colab/results-scale3-kaggle-legb-v2.json (8026c078…).
Adapters NOT vendored (~34MB each): seed2 0677a0c9…, cont_best
2a44de62…, cont_last e79af690… (local lane4-kaggle/output*/).
