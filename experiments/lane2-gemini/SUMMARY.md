# Lane 2 — independent Gemini leg, Neuralese v2 (summary)

Verdict: **YELLOW** — capability NOT-YET at the preregistered 8D bar.
Independent implementation (pure-numpy sender/receiver MLPs, hand backprop +
Adam, real-valued z in [-1,1]^D, zero text scaffolding, zero predefined
semantics), hash-verified patch, tests 27/27 and learned bench re-run
byte-identical locally by the coordinating driver. The full patch is not
vendored into this tree; this summary preserves its findings, including
where they conflict with Lane 1B.

## Numbers (denominators stated)
Population 4×4 (12 trained pairs, 4 unseen), msg_dim=8, 1 round,
1800 steps × batch 64 = 115,200 episodes.
- Held-out int8: **76.67% (920/1200)** vs B13 bar ≥80% — **MISS**
  (float32 899/1200). Per family 73.7–79.2%.
- Null/shuffle collapse: zero 10/1200, random 15/1200, shuffle 22/1200;
  chance 1/96 ≈ 1.04% — PASS.
- Bits: 64b int8 vs JSON 458.33b avg = 0.140×; JSON accuracy 100%.
- Unseen partner zero-shot: 74.5% (447/600).
- **Unseen compositional combos: 8.75% (105/1200) — holistic protocol,
  compositional generalization essentially absent.** This directly
  conflicts with Lane 1B (unseen combos exact 100%, 4000/4000).
  **Settled 2026-12-30 (Leg 1): split structure / interaction coverage**
  — this lane's structured pair holdout vs Lane 1B's random holdout;
  see ../../COMPOSITIONALITY_REPORT.md. (At lane time this was v2's key
  open question.)
- Cross-architecture receiver: zero-shot 2.0% (6/300); few-shot (200 steps,
  frozen sender) 78.0% (234/300). Protocol is a population convention,
  not universal.
- Scaling (int8): 4D 74.0% (444/600), 8D 75.83% (455/600),
  **16D 84.17% (505/600) — clears 80%** (128b, 0.279× JSON);
  8D 2-round 71.33% (428/600) — recurrence did not help at equal steps.
- Diagnostics (post-hoc only): topographic similarity 0.7402; noise
  σ=0.1 drop 0.59pts (913/1200).
- Grammar scaffolding layer (demoted, not neuralese proper): round-trip
  1040/1040, bit-flip reject 7600/7600, bits 0.237× JSON, repair 285/300,
  interop 8/8.

## Caveats (from the lane itself, kept verbatim in substance)
1. Task suite is a 96-combo classification (6 families × 4 × 4) wearing
   general-task labels; entropy ~6.6 bits/episode, so a 64-bit message is
   not bit-efficient in absolute terms and the JSON baseline is
   verbose-label-inflated.
2. Held-out 76.67% mixes 75% seen combos + 25% unseen; seen-combo accuracy
   ~99% implied, unseen 8.75%.
3. Eval sets resampled per condition — comparisons are distributional,
   not paired episodes.
4. No LLM leg, no v1 baseline leg, numpy scale only (~2.2k params).
5. The 16D point suggests the bar is bandwidth/trainable, not fundamental
   — but it was a sweep point, not the preregistered primary config.
