# Colab LLM latent leg — YELLOW — Arm A 36.52% best, Leg 2 NEGATIVE, Scale3 BLOCKED-capacity

**Status: YELLOW on real T4. Best citable number: Arm A exact
187/512=36.52% (scale leg, EOS-corrected). Leg-2 scale-further recipe
regressed (59/512=11.52%, seed-fragile); S3 ≥50% missed again; no scale
improvement claimed. Scale3 (Arm A seed-2 + weighted continue) was
BLOCKED-capacity — 12/12 provisioning failures, no training ran, no
Scale3 numbers.** History below: first rerun exact 35/512=6.84%
(null 0/256, shuffle 2/256, partner 0/256); driver_4b.py is fix2.

History: the first two attempts were BLOCKED-capacity — 12/12 provision
attempts returned gpu-unavailable across two windows; nothing ran on a T4,
nothing to tear down. That is a capacity block, not a capability failure.

## Driver (`driver_4b.py`, unconstrained design)
- Sender `Qwen/Qwen3-0.6B` → 64D adaptive latent (8 latent query tokens,
  nested-prefix training over {4,8,16,32,64}D) → translator MLP → 16 soft
  embeddings → receiver `HuggingFaceTB/SmolLM2-360M-Instruct`
  (different family), both frozen FP16.
- Recurrent latent rounds (receiver hidden states → feedback latent →
  refined z), eval rounds 1/2/3.
- Partner generalization: frozen protocol, unseen third-family receiver
  `EleutherAI/pythia-410m` with a fresh translator only; ratio vs
  co-trained pair, bar ≥0.70.
- Text-withdrawn: receiver channel is latent-only in every latent arm.
- No translator-fidelity/monitorability bar (void by project direction);
  opacity is not failure. Null/shuffle controls remain. Optional post-hoc
  probe behind `NEU_PROBE=1`, never constrains training.
- Bits (exact, held-out): JSON mean 717.2b; latent FP16 16D=256b
  (0.357×JSON), 64D=1024b (1.428×JSON) — full bandwidth exceeds JSON by
  design; the adaptive curve prices bits against accuracy.

## Rerun
`run_4b.sh` is a generic wrapper: set `COLAB_CLI` to a Colab CLI that
supports `new/exec/download/stop/sessions` with `--registry-file`, and
pass an account name if your setup uses an account switcher
(`COLAB_ACCOUNT_SWITCH`). Estimated runtime once provisioned: ~30–50 min.

## Coordinator amendment — Colab final (2026-12-30)
YELLOW on real T4 (2026-12-30 rerun): latent 64D exact 35/512=6.84% held-out, null 0/256, shuffle 2/256; fields kind/action/level/scope/channel 0.986/0.525/0.406/0.606/0.764; B9/B13/B17 bars MISSED, partner Pythia exact 0/256; bandwidth exact n=256: 4D 0, 8D 1, 16D 7, 32D 16, 64D 18; peak VRAM 3.63GiB. Banked driver had NaN + no-EOS bugs; merged driver is fix2 (overflow sanitize, EOS training, 4000 steps). Text baseline 0/256 was prompt-format echo, not a text ceiling. Single seed.
Sessions torn down verified, active account restored. Full detail in lane COLAB_RERUN.md (not vendored; numbers above are the citable summary).

## Scale leg (2026-12-30)
See SCALE_REPORT.md. Arm A exact 187/512=36.52% EOS-corrected
(baseline corrected 42/512=8.20%); Arm B 1.7B receiver 39/512=7.62%.
Drivers: driver_scale.py (EOS fix applied), eval_eosfix.py.

## Leg 2 — scale Arm A further + seed 2: NEGATIVE (2026-12-30)
See SCALE2_REPORT.md; driver `driver_leg2.py`, results `results-leg2.json`.
Prereg amended before training, S3>=50% carried unchanged and MISSED
again. Seed 1 (4800 steps bs64, prefix weights [1,1,1,2,11]): best
checkpoint exact 59/512=11.52% (fields .951/.690/.682/.850/.238 — channel
collapsed), final 55/512=10.74%; null 0/256, shuffle 2/256; bandwidth
monotonic 4D 0, 8D 0, 16D 4/256, 32D 24/256, 64D 36/256; text baseline
18/256=7.03%. Seed 2 diverged (0/256 at ckpt 600/1200) then session
reclaimed — no seed-2 eval512 claimed, variance not estimable, recipe
seed-fragile. Arm A 187/512=36.52% remains best. Recommended next (not
run): exact Arm A recipe seed 2, and/or low-LR continue Arm A adapter
with channel-weighted loss. Adapter checkpoints not vendored (sha256 in
SCALE2_REPORT.md).

## Scale3 — Arm A seed-2 + channel/action-weighted continue: BLOCKED-capacity (2026-12-30/31)
See SCALE3_REPORT.md; driver `driver_scale3.py` (vendored, py_compile
clean, NOT executed — no GPU was provisioned). Prereg U1-U5 + S3>=50%
carried unchanged, appended before training. Leg A: exact Arm A recipe
seed 777 (2400 steps bs64 lr 8e-4, prefix weights [1,1,2,3,9],
corrected-EOS eval, test n=512 seed 99). Leg B: continue banked Arm A
adapter (sha256 e78b6a60…eb7cd, verified locally) at peak lr 1.5e-4,
cap 1200 steps, field-token weights kind1/action3/level1/scope1.5/
channel4/EOS1 via prefix-tokenization spans, checkpoint selection on
validation n=256 seed 12345 (distinct from test), plateau 3 ckpts.
Provisioning: 12/12 attempts gpu-unavailable over the ~60min cap
(primary + one fallback account, identifiers scrubbed); cap honoured,
Kaggle not used, nothing to tear down, active account restored.
U1-U5/S3 NOT RUN — not passed, not failed. No results JSON/adapters
exist for Scale3. Arm A 187/512=36.52% remains best; seed variance
still unestimated (n=1).

## Scale3 Kaggle result (2026-12-31)
Scale3 Kaggle update 2026-12-31: seed-2 DIVERGED exact 0/512 (U1 miss, recipe seed-fragile); channel/action-weighted continue from banked Arm A adapter exact 224/512=43.75% new best (U2 pass, S3>=50% miss, U3 channel .820<.90 miss, shuffle 6/256=2.34% U4 marginal miss, text 18/256) — see SCALE3_KAGGLE_REPORT.md.

## Seed-robust fix (2026-12-31)
FP32+no_tanh kernels/results vendored (kernel_seedrobust_*.py,
results-seedrobust-*.json): divergence cured, best 51.17%, median
23.44%, V1/V2 missed. See SEEDROBUST_REPORT.md.

## Validation selection + adapter averaging (2026-12-31)
Kernels/results vendored (kernel_valavg_a/b1/b2.py,
results-valavg-a/b1/b2.json): averaging A1-A4 0/512 collapse (W1
miss), logit ensembles 445/512=86.91% all5 / 432/512 top3 (W2/W5
pass), val selection best-val 1/140/105 vs final 5/120/82 per512
(W3/W4 miss). See VALAVG_REPORT.md.

## Ensemble distillation result (2027-01-01)
Distillation: student A (init seed123) selected exact 283/512=55.27% (X1 >=65% MISS, X3 >51.17% best single PASS, controls pass); student B (init median seed999) 160/512=31.25% (vs median 23.44%, below best single); ensemble controls null 0/256 shuffle 5/256, bandwidth 6/19/184/212/223 per256 at 4/8/16/32/64D monotonic. Ensemble 86.91% NOT absorbed into one adapter. See DISTILL_REPORT.md.
