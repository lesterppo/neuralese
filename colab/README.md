# Colab LLM latent leg — YELLOW — real T4 proof, prereg bars missed

**Status: YELLOW on real T4 (rerun 2026-12-30), prereg bars missed.**
Exact 35/512=6.84%, null 0/256, shuffle 2/256, partner 0/256.
Merged driver_4b.py is fix2; banked driver had NaN + no-EOS bugs.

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
