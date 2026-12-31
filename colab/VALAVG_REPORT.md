# Neuralese validation selection + adapter averaging — weight averaging collapses to 0, logit ensemble 86.91%, val selection helps 2/3 seeds but bars W1/W3/W4 missed (2026-12-31 HKT)

Peter chose validation selection + adapter averaging after seed-robust
confirm (5 seeds exact/512 seed99: 126/82/262/120/5, median 23.44%,
best seed123 51.17%, V1/V2 missed). Prereg amendment 2026-12-31
(bars W1-W6) written before any valavg run; all selection on validation
held() messages seed12345 n=256, test seed99 n=512 once per arm, no
test-based selection anywhere. FP32 sender (Qwen3-0.6B) + receiver
(SmolLM2-360M-Instruct), no_tanh, corrected-EOS eval, as confirm.
Kaggle T4 private kernels/dataset. Quota: 19:16:14 used/30h before ->
26:09:15 after (consumed 6:53:01, est <=7.3h; 3:50:45 left, >=3h
reserve kept; no seed dropped, no account switch). Leg A +0:26:38,
Leg B1 (31337+999) +4:14:24, Leg B2 (777) +2:11:59; sequential kernels,
quota is sum of runtime.

## Leg A — averaging / ensembles of the 5 confirm adapters (eval only)
Adapter sha256 verified in-kernel before eval: seed123 8f158c89...,
20261230 476993a0..., 777 fb20ff9f..., 999 f1a25194..., 31337
f691a56e... (full hashes in results-valavg-a.json). State dict (all
FP32): queries [8,1024], log_scale [], proj.0 [512,1024]/[512],
proj.2 [8,512]/[8], trans.0 [512,64]/[512], trans.2 [512,512]/[512],
trans.4 [15360,512]/[15360]. Averaging in FP32.
Per-seed val256 exact: 123 137/256=53.52%, 999 67 (26.17%),
20261230 63 (24.61%), 777 41 (16.02%), 31337 0 (0.00%).
Top3-by-val = [123, 999, 20261230]. A0 median999 re-eval test
120/512=23.44%, identical to confirm (eval sanity).

| arm | val/256 | test/512 | test fields kind/action/level/scope/channel |
|---|---|---|---|
| A0 median seed999 control | 67 | 120 (23.44%) | .881/.582/.732/.680/.504 |
| A1 uniform avg all5 | 0 | 0 (0.00%) | 0/0/0/0/0 |
| A2 uniform avg top3-by-val | 0 | 0 (0.00%) | 0/0/0/0/0 |
| A3 trimmed avg all5 (per-coordinate drop min/max) | 0 | 0 (0.00%) | 0/0/0/0/0 |
| A4 sign-aware/TIES-style all5 (>=3/5 sign-agree with mean: average agreeing only, else mean) | 0 | 0 (0.00%) | 0/0/0/0/0 |
| A5 logit ensemble all5 (mean next-token log-prob, 5 adapters, NOT a single adapter) | 220 (85.94%) | 445 (86.91%) | .998/.926/.979/.979/.982 |
| A6 logit ensemble top3-by-val (3 adapters) | 212 (82.81%) | 432 (84.38%) | 1.000/.922/.980/.982/.943 |

Weight averaging across independently-initialised seeds collapses
completely (generic non-answer text, every field 0) under uniform,
trimmed and sign-aware variants alike — adapters sit in different
basins/permutations, so coordinate-wise averaging destroys the
protocol. Logit ensembling the same adapters is the opposite:
445/512=86.91% (all5), far above best single seed 262/512=51.17% —
seed errors are largely complementary. Per-kind exact A5:
delegation .923, toolresult .768, planhandoff .925, errorrepair .875.
Cost: A5/A6 need 5x/3x adapter forwards per generated token (bs16);
they are ensembles, not a single deployable adapter. Controls on best
A1-A4 arm by val (all tied val 0; A1 taken): null 0/256, shuffle
0/256 — passes W6 numerically but is uninformative because the arm
itself is collapsed; no ensemble null/shuffle was preregistered/run.
Averaged adapters saved (not vendored): A1 bed58e8a..., A2 fe1a1db0...,
A3 2b9efa24..., A4 5af76c2b... (full sha256 in results JSON).

## Leg B — retrain with validation checkpoint selection
Seeds 31337, 999, 777; exact fp32_no_tanh confirm recipe (2400 steps
bs64, lr 8e-4 cosine, prefix weights [1,1,2,3,9]), val256 every 200
steps (ckpts 200..2400, no plateau stop), best-val + final adapter
saved per seed, test512 once each.
Replication: retrained final test exact matches original confirm
exactly on all 3 seeds (31337 5/512, 999 120/512, 777 82/512; field
accuracies identical) — trajectory replication is effectively
deterministic here, so within-run best-val vs final is a clean
selection comparison.

| seed | best-val step (val/256) | best-val test/512 | final test/512 | orig confirm/512 |
|---|---|---|---|---|
| 31337 | 1400 (5/256) | 1 (0.20%) | 5 (0.98%) | 5 |
| 999 | 2000 (73/256) | 140 (27.34%) | 120 (23.44%) | 120 |
| 777 | 1600 (59/256) | 105 (20.51%) | 82 (16.02%) | 82 |

Val curves (exact/256 at steps 200..2400): 31337
0/0/0/0/1/1/5/1/2/3/3/0; 999 0/0/3/19/31/53/56/50/71/73/69/67;
777 0/1/0/17/27/28/33/59/38/44/41/41. Selection gains +20 (999) and
+23 (777) test items, -4 on 31337 (its val signal is near-zero
throughout; best-val 5/256 does not rescue it). Mean loss last50:
31337 0.198, 999 0.104, 777 0.142; nonfinite 0 all seeds.
Best-val/final adapters saved (not vendored), sha256 in results JSON:
31337 best cbcff126.../final 881d5a8c..., 999 best 8d46af1b.../final
5f83a65e..., 777 best 7d2d02f2.../final c5042bf9....

## Bars W1-W6 (missed = missed)
- W1 best single-adapter averaging arm (A1-A4 by val) test >=154/512:
  **MISS** — all four arms 0/512.
- W2 ensemble A5/A6 test >=154/512 and > median control 120/512:
  **PASS** — A5 445/512, A6 432/512.
- W3 median best-val test >=128/512 AND >=2/3 seeds best-val >= final:
  **MISS** — median 105/512 (values 1/140/105); second clause passes
  (2/3: 999, 777).
- W4 rescue seed31337 best-val test >=52/512: **MISS** — 1/512.
- W5 best overall test vs 262/512 maintained if >=262: **PASS** —
  445/512 (A5 ensemble, labelled; best single adapter remains seed123
  262/512, best val-selected single in Leg B 140/512).
- W6 controls null/shuffle <=2% n=256 best arm: **PASS** numerically
  (0/256, 0/256) with the collapsed-arm caveat above.

## Verdict
Adapter weight averaging across seeds: NEGATIVE, total collapse under
all three averaging rules. Logit ensembling: strongly POSITIVE
(86.91% all5 / 84.38% top3 vs 51.17% best single, 23.44% median) —
the seed-variance problem is largely complementary-error variance,
but the ensemble is 5 adapters at inference, not one protocol.
Validation checkpoint selection: modest real gains on viable seeds
(+20/+23 items) but preregistered W3/W4 MISSED — it does not rescue a
bad seed and median best-val (105/512) stays below 25%. General-use
readiness remains YELLOW: synthetic 5-field task, stranger/open-ended
unproven, ensemble null/shuffle controls not yet run. Next candidates
(not run): ensemble controls + distillation of ensemble into one
adapter, same-init fine-tune averaging (shared basin), longer FP32.

## Files
Vendored colab/: kernel_valavg_a.py, kernel_valavg_b1.py,
kernel_valavg_b2.py, results-valavg-a.json, results-valavg-b1.json,
results-valavg-b2.json. Adapters NOT vendored (~34MB each, sha256 in
results JSON / above).
