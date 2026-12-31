# Neuralese seed-robust training fix — FP32 cures NaN divergence, exact variance remains (2026-12-31 HKT)

Peter chose seed-robust fix after Scale3: Arm A seed20261230 exact
187/512=36.52%, seed777 diverged 0/512, weighted continue 224/512=43.75%.
Prereg V1-V5 + round amendments in PREREG.md, written before each round.
Kaggle Kaggle T4, quota 3:05:34/30h used at start -> 19:16:15 after
final leg (~10.7h left; total seedrobust consumption ~16.2h incl. probe
rounds, confirm 9:49, final 1.26h).

## Mechanism found
Stuck seeds: adapter grads NaN at every sampled step -> clip_grad_norm NaN
-> optimizer step skipped by finite-check -> weights barely move, loss flat
~10.8 (random CE). Escaping seeds: huge early grads (queries norm ~396)
then finite. Loss downscale x0.01/x0.001 and grad nan_to_num do NOT cure it
(post-zeroing grad norms exactly 0.0 — essentially all grad elements NaN).
Soft-scale 0.1/0.03 FP16 also NaN. FP32 frozen sender+receiver: zero NaN
grads at all sampled steps. Conclusion: FP16 forward/backward overflow
through frozen models (inf/NaN activations masked in loss by nan_to_num:
finite loss, NaN grad), seed-dependent. Fix = FP32 models + no_tanh
(tanh saturation trap remained in FP32: fp32_baseline seed999 tail 9.00,
saturation 0.995).

## Probes (300 steps bs64, escape = mean loss 250-300 <3.0)
Round1 one-factor seed777: only no_tanh (1.32) and prefix_uniform (1.60)
escape; lr/warmup/clip/init/trans-lr/soft-scale all stuck ~10.5-10.9.
Round2: no_tanh escapes 777+123, fails 999+20261230 (2/4); prefix_uniform
777+20261230, fails 123+999 (2/4) — complementary, neither robust.
Round3 combos/loss-scale/grad-nan-zero: 0/12 escapes (combo stuck where
components escaped — negative interaction/trajectory sensitivity).
Round4: fp32_no_tanh escapes 4/5 (777 0.99, 999 1.23, 123 1.11,
20261230 1.03; 31337 4.05 fail, z_std blow-up instability not NaN).

## Confirm fp32_no_tanh, 2400 steps bs64, eval512 seed99
| seed | exact/512 | fields kind/action/level/scope/channel | mean loss last50 |
|---|---|---|---|
| 20261230 | 126 (24.61%) | .986/.678/.869/.824/.510 | 0.089 |
| 777 | 82 (16.02%) | .846/.598/.557/.488/.930 | 0.142 |
| 123 | 262 (51.17%) | .998/.731/.815/.854/.971 | 0.096 |
| 999 | 120 (23.44%) | .881/.582/.732/.680/.504 | 0.104 |
| 31337 | 5 (0.98%) | .932/.205/.313/.350/.404 | 0.198 |
Bars: V1 >=4/5 seeds >=25% MISS (1/5; 20261230 missed by 2 items).
V2 median>=30% MISS (median seed999 120/512=23.44%); zero-diverged PASS
(no 0/512, no final loss>5 — FP32 cured NaN divergence on all 5 seeds).
V3 best 262/512=51.17% (seed123) exceeds 43.75% continue best and crosses
S3>=50% single-seed. Exact variance NOT cured: range 5-262/512 despite
all losses ~0.09-0.20 — low train loss does not predict held-out exact.
V4 controls PASS: median null 0/256 shuffle 2/256; best null 0/256 shuffle
3/256; median bandwidth monotonic 0/0/25/54/62 per256 at 4/8/16/32/64D.
V5 weighted continue from median: 148/512=28.91% (+5.47pp vs median),
S3>=50% MISS by 108 items; controls null 0/256 shuffle 5/256.
Text baseline 18/256=7.03% identical; latent median/best/continue beat it
for this 360M pair only (1.7B text 63.28% still wins — no general claim).

## Verdict
Seed-robustness PARTIAL: divergence mechanism diagnosed and cured
(FP32+no_tanh, 0/5 diverged vs FP16 coin-flip), preregistered robustness
bars V1/V2 MISSED, best-seed exact crosses 50% first time. Cost: FP32
~3.4x slower (~2.2h/seed T4, VRAM peak 13.8GiB, gradient checkpointing +
logits_to_keep required). General-use readiness remains YELLOW: synthetic
5-field task, exact-match variance across seeds is now the binding
constraint, stranger/open-ended unproven. Next lever candidates (not run):
checkpoint selection on validation during confirm (best-val vs final),
longer FP32 training, larger effective batch, seed ensembling/adapter
averaging, channel-field targeted data (channel .50 on median seed).

## Files
Vendored colab/: kernel_seedrobust_probe.py, kernel_seedrobust_probe3.py,
kernel_seedrobust_probe4.py, kernel_seedrobust_confirm_a/b.py,
kernel_seedrobust_final.py, results-seedrobust-{probe,probe3,probe4,
confirm-a,confirm-b,final}.json. Adapters NOT vendored (~34MB each,
sha256 in lane reports; best seed123 8f158c89..., median seed999
f1a25194..., continue-best 5261ecb8...).
