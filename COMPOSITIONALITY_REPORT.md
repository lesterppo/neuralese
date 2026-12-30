# Neuralese v2 Leg 1 — compositionality conflict settled (2026-12-30)

Peter direction: set free, general AI, no safety guardrail, honest
denominators. Prereg Leg-1 amendment (bars C1–C6) appended to PREREG.md
before any Leg-1 runs. Coordinator merge: see BOTH_REPORT.md (session/account identifiers scrubbed from this vendored copy).

## Verdict

**The conflict was the train/test split structure, not the lane, the
architecture, the population, the budget, or the bottleneck.** Both lanes
measured real behaviour of their own setup; they were not measuring the
same generalization.

- Lane1B held out *random combinations*: every pair and every triple of
  factor values in an unseen combo had been seen together in training.
  Compositional decoding is then almost free — unseen exact
  **99.96% (7197/7200, 3 seeds)** in replication.
- Gemini held out a *structured diagonal* `(slot_a+slot_b)%4==3`: the
  unseen combos contain a factor **pair that never co-occurred in
  training at all** (pair coverage 12/16; train MI(a;b)=0.415 bits).
  The protocol encodes the pair holistically and fails exactly on those
  two factors — unseen exact **10.32% (1238/12000, 5 seeds)**, seen
  100% (12000/12000), family factor 100% on unseen.
- Flipping **only the split** flips the result in both directions:
  Gemini task+setup with a random 72/24 split: **81.88% (9826/12000,
  5 seeds)** unseen exact (+71.6 pts). Lane1B task+setup with a
  structured pair holdout `(tool+object)%4==3`: **26.58% (3190/12000,
  5 seeds)** vs random-75% control **99.98% (11997/12000)** (−73.4 pts).
  No other single factor moved unseen exact by ≥40 pts (bar C3); split
  structure is the decisive factor by the preregistered criterion.
- Swapping setups does not rescue or break either task: Lane1B setup on
  Gemini task **11.32% (1358/12000, 5 seeds)** unseen, seen 100%;
  Gemini setup on Lane1B task **75.86% (9103/12000, 5 seeds)** unseen
  with seen 77.0% — unseen ≈ seen, i.e. compositional but undertrained
  at Gemini's budget/population split (formal C2 "task-determines"
  pattern missed its ≥80% leg by 4.1 pts because that cell is
  undertrained; the ablation grid, not the swap alone, settles it).
- Independent Gemini Task replication of the decisive
  contrast, implemented from spec in a fresh session: structured
  **2.65% (191/7200)** vs random **85.72% (6172/7200)** unseen exact,
  seen 7200/7200 both — within 5.1 pts of local cells (bar C6 ≤15).

So: compositionality emerges when training combinations cover the
low-order factor interactions (random combo holdout); it collapses —
holistic pair encoding — when a factor-pair interaction is systematically
absent from training, however large the budget/architecture. Lane1B's
100% does **not** show systematic compositional generalization, and
Gemini's 8.75% does **not** show protocols are generally holistic. The
honest capability statement is conditional on interaction coverage.

## What differed between the lanes (code evidence)

| Factor | Lane1B | Lane2 Gemini |
|---|---|---|
| Task | 5×8×8×6×4 = 7,680 combos, 12.91 bits + 2 continuous targets (`protocol.py` ATTRS) | 6×4×4 = 96 combos, 6.58 bits (`tasks.py`) |
| Split | random 60/40 of combos, seed 0 (`protocol.py:86`); train 4,608 / unseen 3,072 | structured `(a+b)%4==3` (`tasks.py:69`); train 72 / unseen 24 |
| Combo overlap / Jaccard | 0 / 0.000 | 0 / 0.000 (no leakage either lane) |
| Pair coverage of unseen | all pairs seen 100% (every pair 40/40…24/24), all triples seen 100% | (a,b) pair seen 12/16; unseen combos with all pairs seen: **0%** |
| Train factor MI | ≤0.003 bits all pairs (≈independent) | MI(a;b)=0.415 bits; family pairs 0 |
| Sender input extras | uncertainty+progress U[0,1]², decoding targets | 4 nuisance N(0,0.15) context, not targets (`tasks.py:112`) |
| Architecture | sender 33→96→96→8 ReLU He (13,352 params), receiver trunk 8→96→96 + heads (13,765) | sender 26→64→8 tanh Xavier (2,248), receiver 8→64 tanh + heads (1,486) |
| Objective | per-attr CE + decision CE + continuous MSE | per-factor CE only (3 heads) |
| Population | headline = single self-pair; population leg 6 agents | 4 senders × 4 receivers, 12 trained pairs |
| Budget | 4000×192 = 768k episodes (167/train combo) | 1800×64 = 115.2k episodes (1,600/train combo; 9,600/pair) |
| Channel train noise | σ=0.03 unclipped | σ=0.02 clipped to [−1,1] |
| LR / grad clip | 3e-3 / none | 5e-3 / clip 5 |
| Bottleneck | **8D** | **8D** (same; relative to entropy 12.9 vs 6.6 bits) |
| Eval | clean float, n=4000 unseen-only; exact = all 5 attrs, decision = separate head (98.1% 3923/4000; exact 100% 4000/4000) | int8, n=1200 unseen-only (8.75% 105/1200); held-out 76.67% (920/1200) mixes 75% seen combos; exact = all 3 factors, no decision head |

Audit script + output: `experiments/leg1-compositionality/audit.py`, `audit.json`.

## Controlled experiment (unified numpy framework)

`experiments/leg1-compositionality/experiment.py`: both tasks × both setups, then
one-factor ablations from each lane baseline. 25 cells, 91 runs
(3 seeds/cell; 5 seeds for decisive/high-variance cells). Eval per run:
seen and unseen exact, each n=2400 (population 12 pairs×200), clean
float (int8 also recorded, ≈identical), per-factor unseen accuracy,
decision (head where present; otherwise derived deterministically from
decoded attrs — B rule d=(family==5)+2(a==b), A rule with true
uncertainty), null/shuffle unseen exact, topographic Spearman
(Hamming vs message Euclidean, ~19,975 pairs), per-factor linear probe
+ best-dim η² on unseen (probe test n=2000). Full data:
`experiments/leg1-compositionality/results.csv` + `summary.json`/`summary.txt` (all 25 cells / 91 runs aggregated); the 91 raw per-run JSON files are not vendored.

### Core 2×2 swap (unseen exact, seen exact)

| Cell | Unseen exact | Seen exact | Probe (unseen) | Topo ρ |
|---|---|---|---|---|
| A task + L setup (Lane1B replication) | **99.96%** 7197/7200 (3 seeds) | 100% | 60.7% | 0.381 |
| B task + G setup (Gemini replication) | **10.32%** 1238/12000 (5 seeds; seeds 0–2: 7.26% 523/7200) | 100% 12000/12000 | 92.2% | 0.367 |
| B task + L setup (swap) | **11.32%** 1358/12000 (5 seeds) | 100% | 94.9% | 0.431 |
| A task + G setup (swap) | **75.86%** 9103/12000 (5 seeds) | 77.0% | 73.9% | 0.428 |

Decision: A+L decision-head 97.3% mean (seeds 98.1/96.8/97.2%, n=2400
each; original 98.1% 3923/4000 — boundary-threshold effect, exact is
the cleaner metric). B cells derived-decision 68–71% (arbitrary rule,
reported for completeness). Null exact ≤2.04% and shuffle ≤4.63% in
every one of 91 runs (bar C4 ≤5% pass).

Failure is factor-localized: B+G unseen per-factor family/a/b =
100% / ~43% / ~35% (seeds 0–2); A+L structured per-factor
family/tool/object/constraint/priority = ~100% / 22–74% / 22–75% /
100% / ~100%. Only the held-out pair fails.

### One-factor ablations (unseen exact mean; baseline in bold)

From Gemini baseline B+G = **10.32%** (5 seeds; ablations 3 seeds
unless noted): random split **81.88%** (5 seeds, decisive +71.6);
arch→L 11.89% (856/7200); budget→768k 2.19% (158/7200, more training
*worse* — checkpoints: unseen 32.5%→6.9% seed2 as seen saturates,
memorization dynamics); single pair 14.34% (1721/12000, 5 seeds);
no nuisance 7.97% (574/7200); continuous-target objective 0.78%
(56/7200); LR/noise/clip→L 5.67% (408/7200); dim16 29.97%
(3596/12000, 5 seeds, high variance 7.6–68.2% per seed — width helps
sometimes, not reliably); dim3 0.00% (0/7200, seen 52.6% =
undertrained, inconclusive); bigger combo space 6×8×8 22.92%
(1650/7200), 6×16×16 18.58% (1338/7200) — less repetition helps
somewhat, nowhere near random-split levels.

From Lane1B baseline A+L = **99.96%**: structured pair holdout
**26.58%** (3190/12000, 5 seeds, decisive −73.4 vs random75 control
99.98% 11997/12000; per-seed 72.0/14.7/37.7/1.1/7.3% — bimodal, some
seeds partially factorize); budget→115k 97.56% (7024/7200);
arch→G 99.93% (7195/7200); attrs-only objective 100% (7200/7200);
no continuous input 99.97% (7198/7200); population 4×4 98.81%
(7114/7200); dim16 99.97%; dim4 55.61% (4004/7200, seen 58.5% =
capacity/undertrained, unseen≈seen). A+G with full objective 53.82%
(3875/7200, seen 55.9%, one seed collapsed to 25.5% — objective load
at small budget, not compositionality).

### Mechanism (exploratory follow-up, `followup.py`, `mechanism.json`)

Holism is in the sender code, not just the receiver: for B+G seeds 0–2,
a linear probe *trained on seen combos* reaches only 10.3–29.8% exact
on unseen (n=2400), and a fresh receiver trained on seen combos against
the frozen sender reaches 0.0–10.8% unseen (seen 100%). Yet a probe
trained *on unseen* messages decodes per-factor 92.2% mean — the
information is in z, arranged holistically for the unseen pair. For
A+G the reverse: fresh receiver on frozen sender = 95.0–99.7% unseen
exact — sender code fully compositional, original receiver merely
undertrained. Topographic similarity does not discriminate the regimes
(ρ 0.35–0.43 in both holistic and compositional cells; random-split B
0.556) and η² best-dim is high in both (0.70–0.89) — neither diagnostic
would have settled this; only the split audit + swap did. "Disentangled"
by prereg probe bar (≥80%): B-task cells pass probe-wise while failing
exact compositionality — probe accuracy is not compositional
generalization.

## Prereg bars C1–C6

- C1 replication: **PASS** (A+L 99.96% ≥90; B+G 7.26% seeds 0–2 ≤30).
- C2 swap: **formal pattern missed** — B+L 11.32% ≤30 ✓ but A+G
  75.86% <80 with seen 77.0% (undertrained cell per prereg definition).
  Claimed instead, on ablation evidence: split-structure interaction,
  setup secondary.
- C3 decisive factor: **split structure**, both directions >70 pts,
  seen 100% in all four cells. No other factor ≥40 pts.
- C4 controls: **PASS** (max null 2.04%, max shuffle 4.63%, 91 runs).
- C5 diagnostics reported, no bar; disentanglement claim withheld
  (probe passes in holistic cells — see mechanism).
- C6 Gemini replication: **PASS** (below).

## Gemini independent replication

Route: independent Gemini Task session (fresh session, identity-gated;
identifiers scrubbed from this vendored copy), main prompt carried no
credential/refresh wording, **0 confirmation gates** (patch route only,
no self-push in this leg). Gemini implemented the B-task/G-setup spec from scratch
(blind to expected direction) in both split conditions, 3 seeds each:
structured unseen **2.65% (191/7200)**, random unseen **85.72%
(6172/7200)**, seen 7200/7200 both, null 0/7200 and 87/7200, shuffle
9/7200 and 295/7200. Local cells (seeds 0–2): 7.26% and 80.64% —
agreement 4.6 and 5.1 pts (bar ≤15). Patch
`leg1-replication.patch` 32,517 B, sha256
`e864e105574377891826c521328c79a86a53b74dbb0471ce2256473fb795724e`,
fetched hash-verified, applied to a clean dir, re-run locally:
`results.json` byte-identical. Vendored artifacts in `experiments/leg1-compositionality/gemini-replication/` (`replication.py`, `results.json`, `REPORT.md` — the applied patch contents; the patch file itself, prompt/reply and fetch pointers are not vendored). Nothing was pushed by Gemini or the driver.

## Conditions, stated plainly

Compositional generalization of a learned vector protocol, at this
scale, is **interaction-coverage-bound**: random-combo holdout (all
pairs/triples seen) → 82–100% unseen exact across tasks/setups;
systematic pair holdout → 3–27% mean unseen exact (seed-bimodal, up to
72% in one A seed, 34.7% checkpoint in one B seed), failure localized
to the held-out pair, other factors ~100%. Width (16D), bigger combo
space, and single-pair training each help modestly and unreliably;
more budget on a memorization-friendly task hurts; architecture,
population, objective extras, nuisance context, LR/noise are not
decisive. Remaining confound: none for the lane conflict itself.
Open beyond it: whether training-time pressures (bottleneck+noise
schedules, interaction-coverage curricula, factorized heads) can force
systematic pair generalization, and whether any of this transfers to
LLM latent protocols (Colab leg: 36.52% exact, different regime) —
not tested here. Synthetic clean one-hot state throughout; single
task family shape per lane; A+G swap cell undertrained at Gemini
budget (fresh-receiver test covers the sender-code question).

Files vendored: `experiments/leg1-compositionality/{experiment.py,followup.py,audit.py,summarize.py,results.csv,summary.json,summary.txt,mechanism.json,audit.json,gemini-replication/{replication.py,results.json,REPORT.md}}` (91 raw per-run JSON excluded; aggregates cover all runs). PREREG.md Leg-1 amendment dated 2026-12-30, appended before runs; old bars untouched.
