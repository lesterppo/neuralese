# Lane 3 — Antigravity VM adversarial audit, Neuralese v2

Date: 2026-12-30 (HKT). No push. Lane 1/2 dirs not read.

## Verdicts (separate, per Peter's clarifications)

- **Game accuracy claim: PLAUSIBLE but near-vacuous as stated.** The Phase-3
  referential game can very likely hit 88–100% — because the task, as coded,
  is closed-set identity matching over ≤72 distinct texts through a channel
  41–83× wider (nominal bits) than the message identity, with the receiver
  handed a deterministic hash fingerprint of the exact target text. That is
  a learned hash-matching circuit, not evidence of a general protocol.
- **General-use readiness: NOT READY / NOT DEMONSTRATED.** No experiment in
  the repo tests a stranger receiver, a held-out composition, an open
  vocabulary, a multi-turn exchange, or a task where the message must carry
  information not already enumerable by the receiver. Every "deployable"
  number is a closed-vocab classifier with the answer set built into the
  receiver.
- **Origin fit (Andreas, Dragan & Klein, ACL 2017, arXiv:1704.06960):
  PARTIAL.** The repo's channel is learned and unstructured, which fits.
  But typed speech acts + slots, if the slot semantics are predefined by
  the designer, is JSON-in-vectors, not neuralese; and the repo has no
  translator back to language, which was the 2017 paper's core aim.
  Opacity/untranslatability is **not** scored as failure (Peter direction,
  B14 void); the audit below is purely scientific capability.

## Provenance / route / quota

  **Gemini Models weekly limit remaining 100%**, reset 2026-12-30T21:42:30Z
  (`artifacts/quota_probe.txt`). Quota was *not* exhausted.
- Route probe: `agy --remote-agent --print` → `error: --remote-agent does
  not support --print yet` (`artifacts/route_probe.txt`). So the model leg
  cannot be dispatched non-interactively into the VM; used the proven
  direct bash-mode leg (zero Gemini quota) + DeepSeek-v4-pro agent inside
  the VM (B2 variant, antigravity-vm-access pattern) as the independent
  adversarial thinker, with Muse coordinating/verifying. Gemini quota
  draw: zero model messages sent.
- VM probe: devbox, VM home, Python 3.12.16, git 2.56.1, 4 vCPU,
  15 GB (`artifacts/vm_probe.txt`). Clone of lesterppo/neuralese into
  `a VM checkout` in VM succeeded (files present 22:37 UTC);
  the dispatch client timed out at 300 s on long output, clone itself OK.
- **Execution-risk flag:** a local tool result over the coordinator's
  checkout failed an execution-risk check mid-leg. From that point: no
  repo code was executed or imported anywhere (local or VM), no git
  commands inside the clone; plain-text reading only, and the DeepSeek
  agent was instructed the same. **Reproduction of repo numbers by running
  the scripts is therefore BLOCKED pending Peter's plain-words go-ahead**
  (one-retry cap noted). All numbers below are (i) static code reading
  with file:line, (ii) analytic/simulation numbers from an original
  stdlib harness that does not import repo code, or (iii) the DeepSeek
  agent's static audit, labelled as such.

## 1. Confound audit, Phase 1/2/3

Phase 1 (Paths A/B/C) and Phase 2 (maze) are already self-falsified in
README — credit where due; the audit concern is that Phase 3 repeats
several Phase-1 confounds in milder form while claiming "PROVEN".

### 1.1 Overcapacity — the headline confound, still present
Distinct messages vs nominal channel bits (harness
`artifacts/falsification_harness.py`, output
`artifacts/falsification_harness_output.json`):

| Experiment | Distinct messages | Bits to name one | Channel (float32) | Overcapacity |
|---|---|---|---|---|
| Referential 16D (`referential_game.py:28`) | 24 templates × 3 variants = 72 (`:45,:72`) | 6.17 | 512 | **83×** |
| Referential 8D (README claim) | 72 | 6.17 | 256 | **41×** |
| xarch 8D (`xarch.py:8,128`) | 21 × 2 = 42 | 5.39 | 256 | **47×** |
| Plugin 8D (`hermes_plugin.py:18`) | 20 functions | 4.32 | 256 | **59×** |
| Applications exact fields (`applications_v2.py:10,126`) | 8×50×32 = 12,800 | 13.64 | 512 | **37×** |

Float32 nominal bits overstate usable capacity, but even at a brutal
2 bits/dim effective, 8D = 16 bits ≫ 6.17 needed. The game cannot
distinguish "emergent protocol" from "memorised codebook for 72 items".
README's own Phase-1 correction ("17× wider than information content")
applies with a larger multiplier to Phase 3.

### 1.2 Hash-embedding leakage — receiver is handed the answer's fingerprint
Receiver candidates are deterministic bigram-hash histograms of the exact
candidate text (`referential_game.py:84`, crc32 of each char bigram mod 64,
counted, normalised). The sender is a CNN over the same exact text with
mean pooling (`:140`) — i.e. a learnable bag-of-ngrams, architecturally
matched to the candidate fingerprint. The optimal strategy is: transmit a
compressed copy of the bigram histogram; receiver matches fingerprints.
No semantics, no composition, no reference to anything outside the text
surface is required, and the experiment cannot tell whether any was
learned. AGENTS.md claims hash embeddings "carry no semantic signal" —
true and irrelevant: they carry *identity* signal, which is all the game
rewards. Falsification: replace candidate embeddings with random
per-candidate vectors re-drawn each game (identity only via sender), or
give sender a paraphrase and receiver the original; if accuracy collapses,
it was fingerprint matching.

### 1.3 Train/test overlap — "generalization" bank is the same 72 texts
Train bank 800 and test bank 200 are both sampled from the same
24×3 generator (`referential_game.py:32,257`). Expected distinct texts in
an 800-draw bank = 72.0/72; every test text was seen in training with
probability ≈1. `evaluate_generalization` is a second draw from the same
distribution, not a held-out split. There is no held-out template, no
held-out variant, no compositional split anywhere in the active files.
Also ~4.1% of games have a distractor whose text duplicates the target
(distractors drawn by bank index, duplicates allowed) — label noise that
caps/perturbs accuracy in an unreported way.

### 1.4 Shared latent / joint training — one network, split in the middle
Sender and receiver are trained by a single optimizer with gradients
flowing through the continuous channel (`referential_game.py:163`).
This is DIAL-style differentiable communication; the "protocol" is
whatever internal representation a jointly-trained autoencoder-like pair
settles on. It demonstrates nothing about two agents that did not
co-adapt. The stranger-decoder simulation in the harness makes the point
numerically: co-trained nearest-centroid decoding 1.000, same code under
an unknown orthogonal transform (the generic situation for an
independently trained pair) 0.000 vs 0.05 chance — a learned continuous
code has no canonical basis, so partner generalization is the whole
problem, and it is untested.

### 1.5 Cross-architecture claim is mislabelled
README: "Cross-architecture (CNN/LSTM/Attn) 6/6 pairs work". Code
(`xarch.py:128`) trains 3 sender architectures, each with its **own
freshly co-trained receiver** — 3 pairs, not 6, and zero cross pairs
(sender from run A with receiver from run B). What is shown: three
architectures can each co-adapt a code. What is claimed: interoperability.
Those are opposites for general use.

### 1.6 Alternative strategy / format-lock / candidate ceiling
- Maze Phase 2 correctly identified the alternative-strategy failure;
  Phase 3 removes radar but installs the fingerprint shortcut (§1.2) —
  same failure class, new costume.
- Format-lock is admitted in README (limitation 2) and visible in code:
  sender sees one of 3 rigid templates; plugin sender/receiver even use
  *different* fixed prefixes for target vs candidates
  (`hermes_plugin.py` train loop), so the pair can key on format artefacts.
- Candidate ceiling "4 max at 8D" is reported as a finding; read
  adversarially it is a confession: a channel with 256 nominal bits that
  saturates at distinguishing 4 candidates drawn from 72 known items is
  using its capacity extremely inefficiently, consistent with
  fingerprint-matching noise rather than a compact semantic code.
  Bandwidth scaling honesty requires reporting accuracy vs
  (candidates × distinct messages × dims) jointly, with a discrete-code
  baseline of equal bits (e.g. 6-bit ID = perfect score here).

### 1.7 Null channel and verdict selection
Null = `randn * 0.5` (`referential_game.py:214`) vs LayerNorm-ed real
codes (per-dim variance ≈1, norm ≈√16=4 vs null norm ≈2): distribution
mismatch, so "null at chance" partly measures out-of-distribution
rejection. Correct null: permuted real codes from other games. Verdict
uses `max(test, gen)` (`:277`) — selection over two noisy estimates,
unseeded RNG throughout, n=500 eval (±~2% at 90%). "88–100%" is a range
over unreported seeds/runs, i.e. the top of the range is a max-statistic.

### 1.8 Applications / plugin numbers
- Task routing 97.8%: 8-way classification (chance 12.5%) from a hash
  embedding of text that literally contains `Type: fix_bug`. A keyword
  lookup gets 100%. This measures hash-embedding invertibility, not
  communication.
- Context compression "55.6% exact, 2.8× savings": exact excludes line
  number and bug type (`applications_v2.py:126`); savings compares against
  boilerplate-inflated text (`vec_tokens = 16`, `:127`) instead of the
  honest baseline — a structured record of the same fields is ~15 tokens,
  and the enum tuple itself is 14 bits. Against the right baseline the
  vector is *larger* and lossy.
- Plugin demo ensures the target is in the candidate list
  (`hermes_plugin.py:223-225`) and "decoding" is lookup among 20 known
  functions. Savings vs sending the function name (≈1 token) is negative.

## 2. Origin fit: is v2 neuralese or JSON-in-vectors?

Andreas et al. 2017: agents acquire an unstructured real-valued protocol
through task reward alone, in contrast to predefined conventions; the
paper's contribution is translating that protocol back into language by
belief-matching. Three tests for any v2 design:

1. **Learned-core test.** If speech-act types and slot semantics are
   designed in advance and the network only fills slots, the semantics
   live in the designer's schema — JSON-in-vectors with extra steps.
   A neuralese claim needs a component whose meaning is *only* fixed by
   task success, plus an ablation showing the learned component carries
   information the schema cannot (else delete it and ship the schema).
2. **Scaffolding-smuggling test.** Every predefined element (candidate
   sets, hash embeddings, template formats, slot vocabularies, shared
   tokenizers/embeddings, shared initialisation) is a channel through
   which semantics can be smuggled past the bottleneck. Audit each:
   measure task success with the learned channel permuted/ablated but
   scaffolding intact. Phase 3 fails this audit design-wise (§1.2–1.3):
   scaffolding alone (fingerprint + closed set) nearly solves the task.
3. **Translator-fidelity test.** A translator back to text can look
   faithful while missing content: it is trained/selected to match
   listener beliefs or surface plausibility on-distribution. Fidelity
   illusions arise when (a) translator and receiver share scaffolding,
   (b) evaluation is on the same closed set, (c) the code carries
   steganographic/hidden-channel content (fine-grained float variation)
   that the translator discretises away but a co-adapted receiver reads.
   Per Peter's direction this is a *scientific* measurement problem, not
   a safety gate: quantify translator–receiver disagreement on
   counterfactual codes (perturb code within translator-equivalence
   class; if receiver behaviour changes, hidden channel exists — measure
   its capacity in bits, don't moralise it).

Literature scrutiny (claims as published; not reproduced here):
- **Coconut** (continuous latent reasoning): single-model internal
  recurrence, curriculum-dependent; evidence for latent *reasoning*, not
  inter-agent protocol. Importing it as communication evidence is a
  category error unless the recurrent state is shown to be readable by a
  second, independently trained agent.
- **LatentMAS** (arXiv:2511.20639): training-free latent collaboration
  via shared KV working memory; "lossless" means the cache is copied, not
  that semantics survive a partner change — agents share backbone
  architecture/tokenizer assumptions, and the alignment operator is
  derived from the same model's embeddings. Partner-generalization and
  population-turnover validity are untested there too; token-savings
  accounting excludes the KV transfer bandwidth, which dwarfs text.
- **C2C** (arXiv:2510.03215): learned projection/fusion of one model's
  KV cache into another's; genuinely cross-model, but pairwise-trained
  (O(N) fusers), so it is evidence *for* the stranger problem, not
  against it: each new partner needs a trained adapter. Accuracy gains
  over text (3–5%) must be weighed against cache-size bandwidth
  (orders of magnitude more bits than the text baseline).
- **Microsoft Dec 2026 ban argument:** B14 void per Peter direction;
  noted only that its empirical premise (deployed agents spontaneously
  coordinating in neuralese) is not documented in the cited material —
  the documented systems are lab constructions like the above. No
  monitorability scoring in this audit.
- **Emergence metrics:** topographic similarity and similar
  structure metrics are confounded by input-space geometry (similar
  inputs → similar codes under any smooth encoder, protocol or not) and
  by the hash-fingerprint geometry here. Require a null encoder
  (untrained / shuffled-reward) topographic baseline before claiming
  emergent structure.

## 3. General-use capability attack (scientific, not safety)

- **Never-co-trained heterogeneous partners:** the central untested
  claim. A learned continuous code is basis-free (§1.4); without
  co-training, an adapter, or a shared grounded anchor set, stranger
  decoding is chance by symmetry. Any v2 "general use" claim must state
  which of those three bridges it uses and price it (adapter training
  pairs, anchor set size, calibration games).
- **Population turnover:** replace one agent with a fresh instance
  (same architecture, new seed) mid-population. If protocol is a
  population convention, newcomer should acquire it from interaction;
  if it is a pairwise co-adaptation, turnover collapses it. Untested.
- **Text withdrawal validity:** claims of the form "agents prefer /
  spontaneously use neuralese" require a choice architecture where text
  is available at equal cost and withdrawal is gradual; forced-channel
  experiments measure compliance, not preference or capability gain.
- **Bandwidth scaling honesty:** report bits actually transmitted
  (dims × precision after quantisation to the precision the receiver
  tolerates), adapter/anchor overhead, and accuracy against equal-bit
  discrete baselines. KV-cache methods must count cache bytes.
- **Recurrent latent claims:** multi-turn latent exchange compounds
  drift; single-message games say nothing about error accumulation,
  repair, or grounding over turns. Repair dialogue is a capability
  claim needing a noise/misunderstanding injection test.
- **Delegation / tool-result / plan handoff / error recovery realism:**
  these need open-vocabulary entities (paths, numbers, error strings),
  negation/exception structure, and ordering — exactly what closed-set
  games exclude. A code that cannot transmit a novel filename or a
  stack trace line has not demonstrated delegation utility; test with
  held-out entities whose identity is not in any candidate set.
- **Where text still wins (capability):** rare entities, exact numbers,
  code, long-tail semantics, and any setting where the receiver set is
  open-ended. The honest v2 target is a hybrid where the learned channel
  carries what text carries badly (uncertainty, similarity, state) —
  and the benchmark must show that specific surplus.

## 4. Falsification tests the coordinator must run

Each: setup / metric / kill criterion. (B13–B16 amended, B14 void,
B17/B18 added per coordinator; mapping to prereg IDs is coordinator's.)

1. **Fingerprint ablation.** Referential game, candidate embeddings
   replaced by per-game random vectors; sender unchanged. Kill: accuracy
   drop >20 pts ⇒ Phase-3 result was hash matching, retract "protocol".
2. **Paraphrase split.** Train on variant templates A/B, test on
   held-out paraphrases + held-out templates (disjoint function set).
   Kill: test accuracy within 10 pts of chance ⇒ no generalisation.
3. **Stranger receiver.** Train pairs (S1,R1), (S2,R2) different seeds;
   test S1→R2, S2→R1 zero-shot, then with k calibration games
   (k = 10/100/1000). Report the calibration curve; kill general-use
   claim if zero-shot ≈ chance and k-to-90% rivals co-training cost.
4. **Equal-bit discrete baseline.** 6-bit / 16-bit discrete code, same
   game. Kill bandwidth claim if discrete ≥ continuous at equal bits.
5. **Permuted-code null.** Null channel = real codes permuted across
   games. Kill null-channel evidence if permuted null ≫ chance
   (receiver exploiting candidate-side leakage).
6. **Candidate scaling done honestly.** Accuracy vs candidates
   (4/16/64/256) × distinct messages (72/1k/10k open set) × dims
   (2/4/8/16), quantised codes. Publish the surface, not a point.
7. **Population turnover.** 8-agent population, replace 1 agent/epoch
   with fresh seed; measure protocol survival half-life.
8. **Text-withdrawal choice.** Both channels available, equal cost,
   then text taxed gradually; measure channel choice and task success.
9. **Translator hidden-channel capacity.** Perturb codes within
   translator-equivalence classes; measure receiver behaviour change;
   report hidden bits. (Measurement, not a gate.)
10. **Open-entity delegation.** Transmit novel file paths / error
    strings / numbers not in any training set; exact-recovery rate vs
    text baseline. Kill delegation claim if recovery ≈ 0.
11. **Repair under noise.** Inject code noise/misunderstanding in
    multi-turn exchange; measure repair success and turns-to-repair vs
    no-repair ablation.
12. **Compositional split.** Train on attribute combinations subset,
    test on held-out combinations (systematicity), with topographic
    metrics reported against untrained-encoder null.

## 5. Independent VM leg (DeepSeek-v4-pro) — summary

Two background jobs in the Antigravity VM (clone at HEAD
`7d483fac0b672e43833b77c9a62919ea24b73836`, read from `.git/refs`, no git
command run): main audit (40 steps, hit step cap after writing files;
3.43M prompt tokens — context ballooning is a real cost of this route)
plus origin-fit/set-free addendum. Full text:
`artifacts/vm_audit/AUDIT.md` (43,601 bytes, sha256
`41ee65f6891e782d577381147ecc874618e955320153a9492bed2ffc7640eab6`,
fetched in 5 sha-verified chunks, reassembled hash matches VM manifest).
Its harness (`artifacts/vm_audit/audit_harness.py`, sha256
`ecb946fae693907ef766cf8e49bc189ebed1abb9d1ad6e0ca868dafb3cac42ac`) ran
in-VM, stdlib only, no repo imports. Key independent numbers, converging
with §1 above:

- **Hash-prefix leakage, untrained:** nearest-neighbour on a fixed hash
  prefix of the target string, no learned semantics: 4D 42.8%, **8D
  57.3%, 16D 73.6%**, 32D 94.6%, 64D 98.1% (chance 25%). Most of the
  headline accuracy is available before any protocol is learned.
- Overcapacity 41.5×/83× vs the 6.17-bit universe (128×/256× vs the
  2-bit 4-candidate task) — identical to coordinator harness.
- Train/test: 69/69 unique test strings present in train, Jaccard 0.958.
- Version-skew simulation: 100% silent semantic corruption, 0 detected
  (capability/interoperability point; safety scoring voided in its
  addendum per Peter's direction).
- Its verdicts match §Verdicts: game = narrow diagnostic, plausible
  above chance/null, exact 88–100% not confirmed (no repo execution);
  general-use **NOT READY on scientific grounds only** (leakage, partner
  generalization, bandwidth honesty, text-withdrawal, population
  turnover unpassed; recurrent latent not assessed).
- Addendum covers origin fit / JSON-in-vectors, scaffolding smuggling,
  translator fidelity + hidden channel, Coconut/LatentMAS/C2C scrutiny,
  topographic-similarity null baselines (AUDIT.md §Addendum A–G).

Coordinator verification: all fetched files sha256-match the VM
MANIFEST (`artifacts/vm_audit/MANIFEST.txt`, self-hash
`e2ce1c40dd39bad23534067ba898135123013c5cc4f4a5c32873fe839697104c`);
harness output file hash `36c6903652648352308d7a19dbc8c50a2ab165819d7ff8b9928dcd83ead8b373`.
Gemini quota after leg: still **100% remaining**, reset
2026-12-30T21:42:30Z — zero Gemini draw confirmed.

## 6. Gaps

- Repo scripts not executed (execution-risk flag; §Provenance). Headline
  numbers are therefore audited statically + analytically, not
  reproduced. One plain-words approval from Peter unblocks a rerun leg.
- Gemini model leg into VM not dispatchable non-interactively
  (`--remote-agent --print` unsupported); DeepSeek-in-VM substituted,
  zero Gemini quota. Interactive PTY model dispatch not attempted
  (context-heavy conversation, quota burn, repo invariant).
- Literature claims (Coconut/LatentMAS/C2C) scrutinised from published
  abstracts/text, not reproduced.
- Prereg B13–B18 definitions not read (independence); tests above are
  proposed for coordinator mapping.

## Artifacts

- `artifacts/quota_probe.txt`, `artifacts/route_probe.txt`,
  `artifacts/vm_probe.txt`, `artifacts/dispatch_prompt.txt`
- `artifacts/falsification_harness.py` (sha256
  0f306401ce1bf3b7e7906dede07cd4cef3122b17b447bb9b8646b5fd42ec33b7) +
  `artifacts/falsification_harness_output.json`
- DeepSeek VM audit: `artifacts/vm_audit/{AUDIT.md,audit_harness.py,
  audit_harness_output.txt,MANIFEST.txt}` (hashes in §5)
- `artifacts/addendum_prompt.txt`
