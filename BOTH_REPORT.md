# Neuralese v2 — both-legs update (2026-12-30)

Peter ordered both next steps in parallel — settle compositionality +
scale Arm A further with seed 2 — and approved push after both legs
verified. Base: `46791003` (v2 + scale leg, 69 files). This update:
**Leg 1 settled compositionality; Leg 2 NEGATIVE (recipe regression,
Arm A remains best). No scale improvement is claimed.** General-use
readiness remains YELLOW.

## Leg 1 — compositionality conflict settled: split structure

Detail: `COMPOSITIONALITY_REPORT.md`; code/aggregates in
`experiments/leg1-compositionality/` (experiment/followup/audit/summarize
+ audit/mechanism/summary/results.csv covering 25 cells / 91 runs; the
91 raw per-run JSON are not vendored) incl. independent Gemini
replication (`gemini-replication/{replication.py,results.json,REPORT.md}`;
patch/prompt/fetch pointers not vendored, identifiers scrubbed).

- Lane1B random split: pair coverage 100%, unseen exact **99.96%
  (7197/7200)** replication.
- Gemini structured pair-holdout: unseen exact **10.32% (1238/12000)**,
  seen 100% (12000/12000), family factor 100% on unseen.
- Swaps: B-task+L-setup **11.32% (1358/12000)**; A-task+G-setup **75.86%
  (9103/12000)** with seen 77.0% (undertrained). Formal C2
  "task-determines" pattern **missed** its ≥80% leg — stated, not
  claimed; the ablation grid settles it.
- Decisive split-only flips >70 pts both ways: B+G random split **81.88%
  (9826/12000)**; A+L structured pair holdout **26.58% (3190/12000**,
  bimodal per-seed) vs random-75 control 99.98% (11997/12000).
- Independent Gemini replication: structured **2.65% (191/7200)** vs
  random **85.72% (6172/7200)**, seen 7200/7200 both; patch
  hash-verified, applied clean, rerun byte-identical.
- Capability statement: **interaction-coverage-bound** — random holdout
  82–100% unseen exact; systematic pair holdout 3–27% mean, failure
  localized to the held-out pair. Lane1B's 100% does not show systematic
  compositional generalization; Gemini's 8.75% does not show protocols
  are generally holistic.

## Leg 2 — scale Arm A further + seed 2: NEGATIVE

Detail: `colab/SCALE2_REPORT.md`; `colab/driver_leg2.py`,
`colab/results-leg2.json` (adapter checkpoints ~34MB each and host logs
not vendored; sha256 in the report). Prereg amended **before** training
(`PREREG.md` Leg-2 amendment); S3 ≥50% carried unchanged and **MISSED
again**.

- Seed 1 (4800 steps bs64, prefix weights shifted to 64D): best
  checkpoint exact **59/512 = 11.52%** (channel field 0.238, collapsed;
  final step 55/512 = 10.74%) vs Arm A **187/512 = 36.52%**.
- Controls (seed-1 best): null 0/256, shuffle 2/256; bandwidth monotonic
  (4D 0, 8D 0, 16D 4/256, 32D 24/256, 64D 36/256); text baseline
  18/256 = 7.03%.
- Seed 2 diverged (exact 0/256 at ckpt 600/1200), then session reclaimed;
  **no seed-2 eval512 claimed**, seed variance not estimable, recipe
  seed-fragile.
- **Arm A 187/512 = 36.52% remains the citable Colab number.**
  Recommended next (not run): exact Arm A recipe seed 2, and/or low-LR
  continue the Arm A adapter with channel-weighted loss.

## Merge contents (vs 46791003)

Added: `BOTH_REPORT.md`, `COMPOSITIONALITY_REPORT.md`,
`colab/SCALE2_REPORT.md`, `colab/driver_leg2.py`,
`colab/results-leg2.json`, `experiments/leg1-compositionality/` (12
files: 4 code, audit/mechanism/summary.json/summary.txt/results.csv,
gemini-replication 3). Modified: `README.md`, `REPORT.md`, `AGENTS.md`,
`PREREG.md` (Leg-1 C1–C6 + Leg-2 T1–T5 amendments appended; account/
session identifiers scrubbed), `colab/README.md`,
`experiments/lane2-gemini/SUMMARY.md` (settled pointer). "Compositionality
conflict open" replaced by the settled statement everywhere; Arm A best
and Leg-2 negative labelled in README/REPORT/AGENTS/colab README.
Excluded, stated: 91 raw Leg-1 per-run JSON, Gemini patch/prompt/fetch
pointers, Leg-2 adapter checkpoints and host logs.

## Verification (pre-push, merged tree)

- Clean-copy tests: `python3 -m unittest discover -s tests` → **34/34 OK**
  (Lane 1 suite 24 + Lane 1B suite 10; unchanged by this update).
- New code `py_compile` OK (leg1 experiment/followup/audit/summarize,
  gemini replication, driver_leg2); Leg-1 `audit.py` rerun in clean copy
  reproduces vendored `audit.json` identically. `summarize.py` needs the
  91 raw per-run JSON (not vendored) — aggregates are vendored instead.
  `driver_leg2.py` is the exact T4-run driver (sha256 in SCALE2_REPORT);
  not rerun locally (no GPU).
- Secrets/identity sweep: no credential values (env-var names only), no
  revoked key, no account names, session IDs (Gemini replication session
  id scrubbed from vendored report), local paths, or emails. Commit
  identity noreply only.
- Diff stat vs 46791003 and post-push fresh-clone sha256 verification are
  recorded by the coordinator after push (this file ships in the push,
  so it cannot contain its own commit SHA).
