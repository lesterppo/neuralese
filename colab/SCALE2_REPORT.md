# Neuralese Leg 2 — scale Arm A further + seed 2 (2026-12-30 HKT)

Peter direction carried: set free, general AI use, no safety/monitorability
guardrail, honest denominators. Prereg amendment dated 2026-12-30 20:34 HKT in
`../PREREG.md`, written BEFORE any Leg-2 training. S3 >=50% carried
unchanged (not re-barred down after the scale-leg miss).

## Verdict: NEGATIVE for the Leg-2 recipe; Arm A remains best
Longer training (4800 steps bs64, 2x Arm A examples) with prefix weights
shifted to 64D did **much worse** than Arm A, and seed 2 diverged then the
session was reclaimed. No S3 hit, no improvement, no seed-2 headline.

| Run | Config | Exact (corrected EOS) | Fields kind/action/level/scope/channel |
|---|---|---:|---|
| Arm A baseline (scale leg) | 2400xbs64, seed 20261230 | **187/512 = 36.52%** | .998/.615/.916/.785/.838 |
| Leg2 seed 1 best ckpt 3600 | 4800xbs64 cap, seed 20261230 | **59/512 = 11.52%** | .951/.690/.682/.850/.238 |
| Leg2 seed 1 final step 4800 | same | 55/512 = 10.74% | .945/.734/.674/.856/.227 |
| Leg2 seed 2 (seed 777) | same recipe | **no eval512 — diverged + reclaimed** | ckpt600/1200 fields all 0.000, exact 0/256 both |
| Text baseline re-run (360M, 4-shot) | same format | 18/256 = 7.03% | .348/.594/.234/.332/.340 |

## What happened
- Seed 1 is the same seed/init/data stream as Arm A (step-0 loss identical:
  10.8498), so the regression is caused by the disclosed recipe changes
  interacting with training dynamics, not a different draw: steps 2400->4800
  with cosine stretched to the cap, prefix weights [1,1,2,3,9]->[1,1,1,2,11]
  (64D share 56%->69%). Which change hurt is not isolated.
- Slow start (loss 9.78 at step 500 vs Arm A 1.03), then train loss ->0.0018
  (memorized) while held-out **channel field collapsed to ~0.23** (near the
  4-way chance 0.25, mostly predicting "alpha") from ckpt 1800 onward and
  never recovered. Other fields beat Arm A (action .690 vs .615, scope .850
  vs .785 at best ckpt) but channel caps exact-match. Level also fell
  (.682 vs .916).
- Checkpoint exact n=256 (corrected EOS): 0, 0, 11, 21, 32, **36 @3600**,
  35 @4200, 32 @4800. Plateau rule never triggered (gains, then cap);
  stop_reason=cap, 4800 steps, 307,200 examples, 4096.7s train, peak VRAM
  8.53 GiB. Best-checkpoint selection was on the n=256 subset of the n=512
  eval items (disclosed mild selection bias; final-step 55/512 also reported).
- Seed 2 (777): loss stuck ~10.8-11.1 through step 1200, fields all zero,
  exact 0/256 at ckpt 600 and 1200 — a diverged/dead adapter, far worse than
  seed 1's slow start. Session was then reclaimed (download not-found at
  23:13 HKT, after ckpt1200 banked); no seed-2 eval512/controls claimed.
  Seed variance therefore cannot be estimated as preregistered; the two
  seeds' checkpoint curves (36/256 best vs 0/256) show this recipe is
  seed-fragile.

## Controls / bandwidth (seed-1 best checkpoint, corrected EOS)
- Null 0/256, shuffle 2/256 = 0.78% — channel carries the signal.
- Bandwidth exact n=256: 4D 0, 8D 0, 16D 4/256=1.56%, 32D 24/256=9.38%,
  64D 36/256=14.06% (monotonic).
- Latent 11.52% still beats the same-format text baseline 7.03% for this
  360M pair, but is far below Arm A's 36.52%; no general latent>text claim
  (1.7B text was 63.28% in the scale leg).

## Prereg grading (T1-T5, missed = reported missed)
- T1/S3 seed-1 exact >=50% n=512: **MISS** (59/512 = 11.52%).
- T2 improvement over Arm A 36.52%: **MISS** (11.52%, -25.0 pts).
- T3 seed-2 replication >=25% + variance: **MISS / not completed**
  (diverged, reclaimed after ckpt1200; no eval512).
- T4 null/shuffle each <=2% n=256 + bandwidth reported: **PASS**
  (0/256, 2/256; curve above).
- T5 text baseline re-run same format: **done** (18/256 = 7.03%, identical
  to scale leg, deterministic); latent>text only for this pair/recipe.

## Infra (honest)
- Provisioning: isolated registry, ONE fallback account, spaced ~5min
  retries within the ~60min cap: attempts 1-7 capacity/gpu-unavailable,
  attempt 8 provisioned on the fallback account at 21:29 HKT
  (account/session identifiers scrubbed from this vendored copy). GPU verified before training: Tesla T4,
  15,360 MiB, cc 7.5, torch 2.14.1+cu130. FP16 only, never BF16.
- Two VM runtime restarts killed the host scripts (during provisioning
  sleep; during seed 2). Provisioning resumed with the original cap;
  monitoring resumed and the VM driver kept running through seed 1 and
  seed-2 ckpt1200. Results/adapters were pulled incrementally every ~3min,
  so seed-1 numbers and seed-2 checkpoints are banked locally.
- Teardown verified: session not-found (reclaimed), stop call returned
  stopped, sessions list clean, active account restored (verified).
  Kaggle not used. Coordinator merge: see ../BOTH_REPORT.md.

## Files
Vendored here: `driver_leg2.py` (sha256 b3d0d3d95436592f079e9dfd3ed0f8f4c3ce682d571f88ff342a87b5404061d3),
`results-leg2.json` (sha256 534471e3ce5b7a0f88a02a910d2af40b3e76b3190d5624929e59ecf21c0cae07), this report.
Adapter checkpoints (~34MB each) and host logs are NOT vendored; adapter sha256:
seed1_best (ckpt3600) 7ee25752a9791b2ddd6fffe08ce3ff91c5bbdbc071cff20559f2dfcc95a1fa05,
seed1_last (4800) aaa70f6c17acecfb9fe2d1132591fd0c5e706761ee5d0c805ac15a42917afe65,
seed2_best (ckpt600) df3b01bd841e7883f2399863d89267939eeb6ac8a3f0daa687814cf84dce2f68,
seed2_last (ckpt1200) 6d9c6604cccc6ddb2450671052cbdbd26419684dfdc76fc0aaca71a2258509cf.

## Recommendation (coordinator/Peter call, not run)
Do not scale this recipe further. Next informative leg is seed-2 replication
of the **exact Arm A recipe** (2400 steps, original prefix weights) to get
seed variance at the known-good point, and/or continue the banked Arm A
adapter at low LR with channel-field-weighted loss. General-use readiness
stays YELLOW; Arm A 187/512=36.52% remains the citable Colab number.
