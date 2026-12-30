# Lane 1 (Muse VM) — Neuralese v2 results (2026-12-30)

Design centre per Peter clarification: **general-purpose AI-to-AI
communication protocol** (library + CLI + interop + real-task benchmarks).
Referential game = one historical control. No GitHub push. Shared clone
untouched; all work in `lane1-muse/`.

## Verdicts
- **General-use readiness: YELLOW-GREEN.** Usable today as a typed
  coordination protocol among spec-sharing agents: exact round-trip,
  negotiation with graceful degradation to string-table/text, repair
  dialogue, 176 bits/typed message. Not yet proven: adoption by a real
  LLM agent in the loop (Lane 4 / future), codebook governance as
  vocabulary grows, token-cost measurement with a real tokenizer,
  latency (Python codec slower than json locally).
- **Game/control accuracy: GREEN** vs B1 (below), with inherited caveat:
  24 templates ≈ 24-way ID, 8D ≫ ~5 bits needed; not open-ended emergence.

## Numbers vs prereg bars (denominators shown; full data results.json)
| Bar | Result | Pass |
|---|---|---|
| B1 baseline referential ≥80%, null 15–35% | **98.2% (1948/1984)**, null **25.8% (512/1984)**, chance 25%. Numpy MLP reimpl (no torch: ~200MB+ wheel, RAM-tight VM; manual backprop). Deviations: MLP over trigram-hash sender vs CNN; direct CE through differentiable 8D channel vs actor-critic REINFORCE; same 24 templates/4 cand/bigram-hash receiver. Train 3000 steps, 27.6s. | ✅ |
| B2 round-trip exact; checksum rejects 100% single-bit flips | **97/97 exact** (incl. unknown-vocab escape + payload); **1056/1056 flips rejected** | ✅ |
| B3 compositional ≥90% slot acc, held-out combos | Rule codec **2000/2000 slots (500 combos)** — by construction, NOT emergence. Learned MLP decoder **2000/2000 slots, 500/500 exact** (train 1600 combos, fixed random slot embeddings summed to 32D) | ✅ both arms |
| B4 scaling 16 cand ≥70%, null 6.25%±5 | Residual-only NN decode σ=0.1: 4/8/16/32 cand all **2000/2000**; nulls 24.3/13.8/**5.9**/2.9% (chance 25/12.5/6.25/3.125) | ✅ (saturated: 16D codebook, 64 concepts well separated) |
| B5 noise σ=0.1 drop ≤15pts | 100%→**100% (4000/4000)**; σ=0.2: 95.7%, σ=0.3: 70.7% (bar too easy at 0.1) | ✅ |
| B6 bits ≤50% of JSON | 8 real tasks: wire 176 bits each; mean ratio **0.141 vs JSON**, **0.227 vs minified-key JSON**; all exact slot recovery | ✅ |
| B7 repair recovers ≥80% initially-wrong, ≤2 rounds | **612/613 = 99.8%**, mean 1.08 rounds (channel: 30% byte-corruption/transmission, CRC-detected, resend redundancy grows) | ✅ |
| B8 cross-arch ≥90% agreement | nearest-centroid vs numpy MLP: **4000/4000 agreement**, both 100% acc at σ=0.1 | ✅ (saturated) |
| B9 Colab LLM adapter | not Lane 1 | — |
| B10 tests clean-copy + secrets sweep | **24/24 unittest pass** in lane dir and clean copy; secrets grep clean | ✅ |

## Real-task benchmark (vs text baseline)
8 tasks (delegation, tool-result relay, plan handoff, error recovery,
state sync, uncertainty query, context handoff, human-approval request):
176 wire bits vs 1112–1392 JSON bits each, exact recovery 8/8.
Latency (delegation task, this VM): encode 41.5µs, decode 28.9µs vs
json dumps 10.9µs / loads 17.2µs — **text wins local CPU latency**;
Neuralese win is bits/context/network.
Broadcast to 4 heterogeneous receivers (native/string-table/text/text):
3224 total bits vs 5184 for JSON-to-each, all exact.

## Where text still wins (measured)
Open-ended reasoning payload: wire/JSON = **0.82** (4704/5712 bits) —
payload travels verbatim. Novel vocabulary: 0.41 (escape strings).
Plus: nuance/argument, peers without the spec, human auditability.
Neuralese wins only for repeated typed coordination among spec-sharing
agents. Uncertainty quantized 1/255, residual int8 — exactness is for
typed slots, not continuous values.

## Related-repo takeaways (skimmed READMEs via gh-ai)
- deepworld-rs: tensor-native multi-agent, deterministic hash embeddings,
  fidelity projectors — supports residual-vector + typed-slot hybrid.
- laya-agents: typed decisions (choice/score/noul) in one forward pass,
  confidence gating — validates typed-act + uncertainty-trigger design.
- hermes-token-efficiency: mechanical compression layers (RTK/Caveman)
  cut 65–80% — Neuralese is the protocol-layer analogue for agent↔agent.
- colab-llm-deploy BrainToken (per prereg; README skim had no BrainToken
  section): discrete codebooks precedent for the token half of the codec.

## Files
neuralese_v2/{__init__,__main__,grammar,codec,interop,dialogue,learned,
benchmarks,cli}.py, tests/test_neuralese_v2.py (24 tests),
README_SECTION.md, results.json, RESULTS.md.
Protocol core is stdlib-only; numpy only in learned.py/benchmarks.

## Gaps
No LLM-in-the-loop adoption test (Lane 4); no real-tokenizer token count
(chars/bits only); codebook evolution/governance unspecified beyond
hash+string-table fallback; residual semantics are hash-projection
(constructed) unless a learned encoder supplies one; B4/B5/B8 saturated
— harder settings (more concepts, σ≥0.2, smaller dim) needed to
discriminate; baseline is a reimplementation, not the original CNN/REINFORCE.
