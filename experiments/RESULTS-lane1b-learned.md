# Lane 1B (Muse VM) — LEARNED neuralese, capability-first (2026-12-30)

Peter direction, applied mid-lane: **"Set free the AI with neuralese.
No need any safety guardrail at this stage."** Translator-fidelity /
monitorability / steganography requirements dropped (**B14 void**; no
constraining loss was ever used). Opacity is not failure. Success =
task success / bits / compositional + partner generalization / transfer.
No push. Lane 1 grammar codec untouched, demoted to comparison/fallback.

## What was built
Numpy-only co-trained sender/receiver MLPs (manual backprop, Adam,
gradient-checked), end-to-end through an **unlabelled** tanh vector
channel (Gaussian noise σ=0.03 in training). No dimension, slot or
codebook entry is assigned any meaning. General agent tasks:
delegation, tool-result relay, state sync, plan handoff, error/repair.
Sender private state: family5 × tool8 × object8 × constraint6 ×
priority4 (=7,680 combos) + uncertainty + progress (continuous).
Receiver sees only the vector; must recover state and act
(proceed/escalate/repair-retry/defer — deterministic task rule).
Held-out = unseen combinations (3,072/7,680; every value seen).

## Numbers vs bars (denominators shown; full data results.json)
| Bar | Result | Pass |
|---|---|---|
| B13 learned held-out ≥80%, null at chance | Decision **98.1% (3923/4000)**, exact state **100% (4000/4000)** on unseen combos; null (zero vector) decision 34.5% (1380/4000, ≈majority class), exact 0.03% (1/4000); shuffle decision 36.4%, exact 0.08%. Per-family decision 97.3–99.2%. Decision < exact because the action thresholds uncertainty (MAE 0.064) at 0.5/0.8 — boundary cases flip. | ✅ |
| B14 translation fidelity | **VOID** per Peter direction. Not measured as a requirement. | — |
| B15 emergence post-hoc | Topographic similarity ρ=**0.379** (29,964 pairs). Code is surprisingly axis-disentangled: best-dim η² family 0.63, tool 0.98, object 0.89, constraint 0.88, priority 0.98 (mean 0.87) — e.g. dim7≈tool axis, dim1≈priority axis, emerged unlabelled. But linear probes only 39–74%: values sit nonlinearly along those axes. | reported |
| B17 partner generalization ≥70% of co-trained | Population of 6, random pairs, 3 held-out pairs never trained together: held-out-pair decision **97.5%** vs trained-pair **97.2%** (ratio **1.003**), exact 99.96% vs 99.94% (n=2000/pair, held-out combos). A common protocol emerges; no pair dialects. | ✅ |
| B18 bandwidth 4/8/16/32D | Expanded state (1.47M combos, ~20.5 bits + 2 continuous), fresh-sample held-out n=4000: exact D4 **0.15%** (6/4000, decision still 97.3% — action needs little info), D8 **99.6%**, D16 **99.98%**, D32 **99.9%**. int4: D8 87.0% exact @32b, D16 99.5% @64b. Uncertainty MAE 0.096→0.039 as D grows. Single seed; D8 decision dip (94.1%) is threshold/MAE variance, not capacity. | ✅ measured |

## Capability results beyond the bars
- **Turnover**: fresh agent joins a *frozen* population, trains only
  itself (alternating send/receive): decision 91.3% sends / 97.1%
  receives after 500 steps → **96.9% / 97.1%** after 5,000 steps
  (reference trained-pair 97.2%). Newcomers can acquire the emergent
  protocol without retraining the population.
- **Multi-round latent dialogue** (4-step ordered plan, 24 bits +
  family/priority; D=4 int4 both directions, receiver recurrent latent
  memory + latent queries): 1 round (16b) plan-exact **0% (0/4000)**,
  2 rounds (48b) **1.2%** (47/4000 — protocol specialised on middle
  steps, ~99% steps 2–3, ~12% steps 1/4: an optimisation failure, not
  capacity), 3 rounds (80b) **94.1% (3762/4000)**. Honest comparison:
  single-shot D20 at the *same* 80 bits = **99.9%** — rounds do not
  beat width at equal bits here; dialogue wins only when per-message
  width is capped. Noise σ=0.1 cuts R3 exact to 30.0%.
- **Scaffolding withdrawal** (final phase, decision-action loss only,
  2,000 steps): decision **98.1%→98.6%**, but exact-state via the old
  receiver heads **100%→3.0%**, uncertainty MAE 0.064→0.163. Freed
  from supervision, the protocol specialises to the action and throws
  away (or re-encodes beyond the stale heads — distinguishing needs a
  fresh probe, not run) everything the task does not reward.
- **Transfer**: single-state protocol reused iteratively per step on
  4-step plans it never trained on: sequence exact **100% (2000/2000)**.
  (First runner pass read 0.4% because it evaluated after withdrawal
  drift — confounded, discarded, re-run fresh; see results.json note.)
- **Channel**: D8 int8 (64b) exact 100%, int4 (32b) exact 99.7% /
  decision 97.6%, ternary (16b) decision 86.0% / exact 7.4%. Gaussian
  noise: decision 97.5/95.6/90.5/84.5% at σ=0.05/0.1/0.2/0.3 —
  graceful degradation, no cliff, no checksum/repair round-trip.
- **Bits**: JSON for same state mean **1072 bits** (n=1000). Learned
  D8 int4 32b = ratio **0.030**, int8 64b = 0.060, raw float32 256b =
  0.239 (bits only claimed under quantization). Lane 1 grammar 176b,
  ratio 0.141 vs its JSON.

## Learned vs grammar vs text (honest)
Learned wins: bits (32–64b vs 176b grammar vs ~1072b JSON at
near-exact recovery), rate flexibility (dim/quantization/rounds trade
against accuracy smoothly), continuous state in the same vector,
graceful noise degradation, no spec/codebook negotiation inside a
co-trained population, newcomer onboarding to a frozen population.
Grammar/text win: exactness by construction (learned exact is
empirical, seed/task-bound), interoperability with a peer that never
co-trained (population training fixes this only inside the population;
two independently trained populations were not tested here and should
be assumed incompatible), novel vocabulary (learned sender input space
is fixed — a new tool value cannot be sent at all), human audit,
open-ended content. Learned also costs co-training compute and drifts
when the loss changes (withdrawal result).

## Positioning (paper claims are theirs, not ours)
- **Andreas, Dragan & Klein, ACL 2017, arXiv:1704.06960** — origin of
  the term: deep communicating policies exchanging unstructured
  real-valued vectors; their aim was translating neuralese back via
  belief matching. This lane follows the learned-protocol half; the
  translation half is void per Peter's direction.
- **Coconut** (Hao et al., arXiv:2412.06769, COLM 2025) — single-model
  latent reasoning: last hidden state fed back as next input embedding
  instead of decoding a token. Our dialogue receiver's recurrent latent
  memory is the small-scale analogue between agents.
- **LatentMAS** (Zou et al., arXiv:2511.20639) — training-free latent
  collaboration among LLM agents via latent thoughts + shared KV-cache
  working memory; authors report up to 14.6% higher accuracy and
  70.8–83.7% fewer output tokens vs text MAS. Their numbers, LLM scale.
- **Cache-to-Cache / C2C** (Fu et al., arXiv:2510.03215, ICLR 2026) —
  learned projection/fusion of one LLM's KV-cache into another's;
  authors report ~3–5% over text communication at ~2–2.5× speedup
  (version-dependent). Closest in spirit to our co-trained channel,
  at LLM scale.
- **Microsoft, Dec 2026** — Brad Smith's 8 Dec 2026 "AI safety can't
  wait" post/white paper named agent-to-agent "neuralese" as an
  oversight concern. It is a policy warning, not a documented incident
  or a measurement; cited as context for the term's current salience,
  nothing more. This lane's direction (capability first, no guardrail
  stage) is Peter's explicit call, recorded above.
- B16 (LLM latent leg on Colab) is Lane 4, not this lane.

## Files / tests
learned_neuralese/{protocol,population}.py, run_experiment.py,
fix_transfer.py, tests/test_learned.py (**10/10 pass**, incl. gradient
check, clean-copy rerun 10/10), results.json, RESULTS.md.
Secrets sweep clean. Wall time 941.8s for the main suite (numpy, CPU).

## Gaps
Single seed per configuration (no seed variance); synthetic state space
(sender input is clean one-hot state, not perception/LLM hidden
states); decision rule is a simple threshold function; dialogue R2
optimisation failure unexplained beyond specialisation pattern;
cross-population incompatibility assumed, not measured; withdrawal
info-loss vs head-misalignment not distinguished; no LLM in the loop
(that is Lane 4 / B16). Exact-match saturation at D≥8 means harder
state spaces are needed to discriminate further scaling.
