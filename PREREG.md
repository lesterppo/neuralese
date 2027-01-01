# Neuralese v2 preregistration (2026-12-30, before any v2 training)
Baseline pinned: lesterppo/neuralese HEAD 7d483fa. Peter approved all four lanes; pushes only on Peter's explicit approval (v2 pushed 46791003; both-legs update approved 2026-12-30 after Leg 1 + Leg 2 verification). Account names/session IDs scrubbed from this vendored copy; bars unchanged.
## Bars (missed = reported missed)
B1 Baseline reproduction: referential game >=80% (4 cand, chance 25%), null channel 15-35%.
B2 Codec: v2 wire round-trip exact for typed messages (grammar slots), checksum rejects 100% single-bit flips in test set.
B3 Compositional generalization: held-out unseen slot combinations decoded >=90% slot accuracy (trained/constructed codec; if rule-based codec, say so — not emergence).
B4 Candidate scaling: referential accuracy at 16 candidates >=70% with v2 code (vs 8D baseline ceiling ~4), null ~6.25%±5.
B5 Noise: accuracy drop <=15pts at Gaussian noise sigma=0.1 on continuous residual (or quantized equivalent).
B6 Bits/task: v2 message <=50% bits of equivalent JSON text for same typed task, counted exactly.
B7 Repair: entropy/uncertainty-triggered clarification recovers >=80% of initially-wrong decodes in simulation, <=2 rounds.
B8 Cross-arch: same codebook decoded by >=2 architectures (e.g. numpy MLP + rule/linear) >=90% agreement.
B9 Colab LLM adapter: small FP16 model on T4, soft-prompt adapter trained, held-out task accuracy > text-free null and >=50% absolute; report VRAM/speed. If capacity-blocked, BLOCKED not failed.
B10 Tests: full test suite passes in clean-copy dir; secrets sweep clean.
Related repos to cite: deepworld/deepworld-rs (tensor-native multi-agent), colab-llm-deploy BrainToken recipe (discrete codebooks), hermes-token-efficiency, laya-agents (typed decisions), arxiv-lab (prereg/verdict discipline), antigravity-vm-access (lane route).

## Addendum 2026-12-30 Peter clarification
"Make it for general use among AI, not just maze simulation." Maze/game = diagnostics only.
B11 General-use: library+CLI encode/decode/validate/negotiate works stdlib; interop bootstrap spec + text fallback tested (unknown version/codebook -> fallback, never silent misdecode).
B12 Real-task suite: delegation, tool-result relay, plan handoff, error recovery each measured vs JSON text baseline bits + accuracy; report where text wins.
General-use readiness verdict reported separately from game accuracy.

## Amendment 2026-12-30 origin-fit (Peter: search original term, fit its aim)
Neuralese = Andreas, Dragan & Klein ACL 2017 arXiv:1704.06960: LEARNED real-valued vector protocols, not predefined conventions; aim includes translating back to English/belief. Grammar/slots = eval scaffolding + audit target only, never forced message format. Lane1 hand-designed codec demoted to scaffolding/fallback layer.
B13 Learned core: agents trained end-to-end on general tasks (delegation/tool/state/plan/handoff/repair) acquire vector protocol; held-out task success >=80% vs null at chance, no hand-designed message semantics.
B14 Translation: probe/translator renders message to human-readable belief; fidelity = translated text induces same receiver decision >=85% agreement; report translator-vs-receiver info gap (steganography test: receiver accuracy minus translator-predicted accuracy).
B15 Emergence post-hoc: topographic similarity + disentanglement probes + unseen-combination generalization reported as measured, holistic result acceptable finding.
B16 LLM latent leg (Colab): hidden-state/soft-embedding exchange between small models vs text baseline tokens/accuracy; LatentMAS/C2C numbers are paper claims, not ours.

## Amendment 2026-12-30 Peter direction: set free, no safety guardrail at this stage
DROP auditable positioning, monitorability/translator-fidelity bars (B14 void as requirement; probes optional diagnostics only, must not constrain training), steganography policing, human-fallback requirement. Optimize capability: unconstrained emergent protocol, adaptive bandwidth, recurrent latent reasoning core if feasible, population training/turnover partner generalization, cross-arch/cross-model, text scaffolding withdrawn final phase. Success=task success vs text, bits/speed, compositional+partner generalization, scaling, transfer. Null/shuffle controls remain (science). Opacity not failure.
B17 Partner generalization: protocol works with unseen partner agent (population turnover) >=70% of co-trained pair success.
B18 Bandwidth scaling curve reported (e.g. 4/8/16/32D); text-withdrawn final phase success reported separately.

## Amendment 2026-12-30 scale leg (Peter: "Scale Colab training first, push after")
Baseline fix2: Qwen3-0.6B -> 64D -> SmolLM2-360M exact 35/512=6.84%, null 0/256, loss falling at 4000 steps bs16, VRAM 3.63GiB. Text baseline invalid (format echo).
Arms priority: A longer training same pair (~3x examples, bs64, checkpoint evals); B bigger cross-family receiver SmolLM2-1.7B-Instruct (SmolLM family) with Qwen sender; C field-weighted/curriculum only if A/B plateau. Valid few-shot text baseline. Controls null/shuffle/bandwidth at best. Second seed of best arm preferred over extra arms if session budget allows.
Bars (missed = reported missed):
S1 Arm A exact >=20% on held-out n=512 (vs 6.84% baseline).
S2 Arm B exact >=30% on held-out n=512.
S3 Best arm exact >=50% (original B9) — stretch.
S4 Valid text baseline exact reported n=256; latent>text claimed only if best latent exact beats it on comparable items.
S5 Null and shuffle exact each <=2% at best arm (n=256).
S6 Bandwidth curve at best arm reported 4/8/16/32/64D n=256; monotonicity reported as measured.
Push authorized after scale completes + merged tree updated/verified; if scale BLOCKS, do not push stale tree.

## Amendment 2026-12-30 20:34 HKT Leg-2 scale-further + seed 2 (BEFORE any Leg-2 training)
Peter direction carried: set free, general AI use, no safety/monitorability guardrail, honest denominators, flag override carries. Baseline Arm A (scale leg): Qwen3-0.6B -> 64D tanh z -> 16 soft embeddings -> SmolLM2-360M-Instruct FP16 T4, 2400 steps bs64 lr 8e-4 cosine, seed 20261230, exact 187/512=36.52% corrected-EOS eval (raw eval had EOS bug; corrected eval ONLY in Leg 2), fields kind/action/level/scope/channel .998/.615/.916/.785/.838, null 0/256, shuffle 5/256, loss ->0.0044, 2326s train. Valid 4-shot text baseline 360M 18/256=7.03%. S3>=50% MISSED in scale leg; single seed (seed 2 lost to reclaim).
Recipe Leg 2 (both seeds identical except seed): same pair/architecture/bs64/lr peak 8e-4, fresh training, cap 4800 steps (2x Arm A examples, cosine stretched to cap), prefix weights [1,1,2,3,9]->[1,1,1,2,11] over 4/8/16/32/64D (64D share 56%->69%; disclosed change, attribution approximate), checkpoint corrected-EOS eval n=256 (eval seed 99) every 600 steps. Plateau stop: after step 2400, stop if 3 consecutive checkpoints fail to beat best checkpoint exact by >=2/256, or checkpoint exact >=50% (S3 hit, confirm at n=512), or 4800 cap. Headline = best checkpoint (by ckpt n=256) evaluated n=512; selection on the 256 subset of the 512 eval items disclosed as mild selection bias; final-step adapter also evaluated n=512 if different. Seed 1 = 20261230 (same as Arm A), seed 2 = 777 (init+data; eval items identical).
Bars (missed = reported missed):
T1/S3 CARRIED UNCHANGED: best seed-1 exact >=50% on held-out n=512. Not re-barred down after the scale-leg miss; original B9 target stands.
T2 Improvement: seed-1 exact n=512 > 36.52% (Arm A), delta reported with denominators.
T3 Seed replication: seed-2 exact n=512 >=25% and |seed1-seed2| exact delta + per-field both seeds reported (variance estimate n=2 seeds only).
T4 Controls at seed-1 best checkpoint: null and shuffle exact each <=2% (n=256); bandwidth 4/8/16/32/64D exact n=256 reported as measured.
T5 Valid text baseline re-run same 4-shot format n=256; latent>text claimed only if seed-1 latent beats it.
Infra: Colab T4 FP16 never BF16, isolated registry, start one account ONE fallback account, provisioning cap ~60min spaced retries; checkpoint/results pulled incrementally; if capacity BLOCKED or session reclaimed, banked phases only, no numbers claimed for lost phases. Kaggle NOT authorized. No push; merged/ untouched (coordinator merges).

## Amendment 2026-12-30 Leg 1 compositionality conflict (before any Leg-1 runs)
Peter direction stands: set free, general AI, no safety guardrail, honest
denominators. Conflict: Lane1B unseen-combos exact 100% (4000/4000),
decision 98.1% (3923/4000) vs Lane2 Gemini unseen-combos 8.75%
(105/1200), held-out (75% seen combos) 76.67% (920/1200).
Design: unified numpy framework, both tasks x both setups (swap),
then one-factor-at-a-time ablations from each lane baseline toward the
other. >=3 seeds for decisive cells. Metrics every cell: unseen-combo
exact + decision (decision head where the setup has one; otherwise
decision derived deterministically from decoded attrs, definition in
report), seen-combo exact, per-factor accuracy, topographic similarity
(Spearman, meaning Hamming vs message Euclidean), per-factor linear
probe accuracy, null (zero) and shuffle controls. Denominators on
every number. Local VM CPU.
Definitions fixed in advance: compositional = unseen exact >=80%;
holistic = unseen exact <=30% while seen exact >=80% (a cell with
seen exact <80% is undertrained/inconclusive on compositionality,
not holistic); intermediate otherwise.
Bars (missed = reported missed):
C1 Replication in unified framework: Lane1B task+setup unseen exact
>=90% and Gemini task+setup unseen exact <=30% (means over 3 seeds).
If missed, framework mismatch is investigated before attribution.
C2 Swap: both swapped cells reported; setup-determines claimed only if
Gemini-task+Lane1B-setup >=80% AND Lane1B-task+Gemini-setup <=30%
(with seen >=80%); task-determines claimed only if the reverse
pattern holds; anything else = interaction, stated as such.
C3 Single-factor attribution: a factor is called decisive only if
flipping it alone (all else at lane baseline) moves mean unseen exact
by >=40 points or across the 50% line, over >=3 seeds, with seen
exact >=80% in both cells. Smaller moves = contributing, not decisive.
C4 Controls: null and shuffle unseen exact each <=5% in every cell
reported as compositional or holistic.
C5 Topographic similarity and probe accuracy are diagnostics with no
pass bar; "disentangled" claimed only if mean per-factor linear probe
>=80% on unseen combos.
C6 Gemini Task independent replication of the decisive
cell: agreement = mean unseen exact within 15 points of local cell;
if route/quota blocks, labelled BLOCKED with reason, no account switch.
No push; merged/ untouched (coordinator merges).

## Amendment 2026-12-30 23:17 HKT Scale3: Arm A seed-2 + channel-weighted continue (BEFORE training)
Peter chose this leg; flag override carries. Baseline Arm A exact 187/512=36.52%, fields kind/action/level/scope/channel .998/.615/.916/.785/.838, null 0/256, shuffle 5/256, text 18/256=7.03%. Scale2 longer recipe seed1 59/512=11.52% channel .238 collapsed; seed2 diverged/reclaimed.
Note field naming: Arm A bottleneck is action (.615, 2nd field); channel (.838, 5th) is the field that collapsed in scale2 (.238). Leg B therefore weights BOTH action and channel answer tokens, channel highest, to attack exact-match cap + prevent collapse recurrence; weights preregistered in driver/report before training.
LEG A seed-2: EXACT Arm A recipe — Qwen3-0.6B frozen -> 64D tanh z -> 16 soft -> SmolLM2-360M-Instruct FP16 T4, 2400 steps bs64 lr 8e-4 cosine (100 warmup, floor 10%), prefix weights [1,1,2,3,9], same data split/templates/eval items seed99, corrected-EOS eval only; ONLY training seed changes 20261230 -> 777.
LEG B continue: low-LR continue from banked Arm A adapter (results-scale2/adapter_armA.pt sha256 e78b6a60f1c0ac3a624277f2fa07c38e43db545ec25dd9d2f0d025e4354eb7cd; if hash/load fails, regenerate Arm A seed1 recipe and state it), field-token-weighted loss (channel highest, action second), checkpoint selection on validation split distinct from test512 (val seed fixed in driver), final test512 once for selected + final checkpoint.
Bars (missed=missed): U1 seed2 exact >=25% n=512 and |seed1-seed2| delta + per-field reported (variance n=2). U2 continue selected exact >36.52% n=512, paired field movement vs Arm A reported. S3 CARRIED: best exact >=50% n=512. U3 continue channel field >=.90 and action field >.615 n=512. U4 controls null/shuffle each <=2% n=256 at seed2 and continue-selected; bandwidth 4/8/16/32/64D reported. U5 text baseline carried 18/256 (rerun optional same format).
Infra: Colab T4 FP16, isolated registry, provisioning cap ~60min one fallback, incremental banking, teardown, restore primary account (identifier scrubbed in vendored copy). Kaggle not authorized. Push update after verified merge; if blocked, honest labelled update only.

## Amendment 2026-12-31 seed-robust training fix (BEFORE any seedrobust training)
Peter chose seed-robust fix. Facts: Arm A seed20261230 exact 187/512=36.52%,
loss 10.85->1.76 by step250; seed777 exact 0/512, loss flat ~10.5-10.9;
Scale2 seed2 diverged; weighted continue from good adapter 224/512=43.75%.
Variance is binding constraint. Task/eval/splits/templates identical,
corrected-EOS eval only, Qwen3-0.6B -> 64D tanh z -> 16 soft -> SmolLM2-360M
FP16 T4 (Kaggle; quota checked before push).
PROBE (300 steps bs64, LR schedule = first 300 steps of 2400-step recipe,
seed777 unless stated, one factor at a time vs baseline lr8e-4/warmup100/
clip1.0/prefix[1,1,2,3,9]/tanh): baseline, baseline-seed20261230 ref,
lr2e-4, lr2e-3, warmup400, clip0.25, clip5, queries-init0.1, init-small
(queries0.005 + linear weights x0.5), no-tanh, prefix-uniform,
trans-lr-x0.3 (queries/proj full), soft-scale-x0.5, soft-scale-x2.
Diagnostics: loss every 10 steps, grad norm, z std/saturation, soft norm,
log_scale, per-module grad norms early. ESCAPE = mean loss steps250-300 <3.0.
Round 2 (same kernel, rule fixed here): up to 3 escaping variants with lowest
probe mean loss rerun 300 steps on seeds 123, 999, 20261230. Winner = most
escapes across seeds {777,123,999,20261230}, tie-break lowest mean loss.
If NO variant escapes seed777, winner = lowest-loss variant and confirm still
runs (fix claimed only if confirm bars pass). Attribution: one-factor probes
identify candidate mechanism; interactions not excluded.
CONFIRM: winner recipe full 2400 steps bs64, seeds [20261230,777,123,999,31337],
eval512 seed99 each, adapters banked per seed.
Bars (missed=missed): V1 >=4/5 seeds exact>=25% (128/512). V2 median exact>=30%
and zero diverged seeds (exact 0/512 or final loss>5). V3 best confirm exact
reported vs 43.75% continue best (exceeding not required). V4 controls on
median-seed and best-seed adapters: null and shuffle each <=2% n=256;
bandwidth curve median adapter. V5 weighted continue (Scale3 Leg B recipe)
from median-seed adapter: S3>=50% exact n=512 tested, reported as measured.
Quota state before/after reported. Push after verified merge only.

### Seedrobust probe round 1 result + round 3 amendment (before round-3 training)
Round1/2 (Kaggle probe v1, 20 probes): winner no_tanh escapes 2/4 seeds,
prefix_uniform 2/4, complementary; all other single factors 0/1 on seed777.
Diagnostics: stuck seeds have NaN adapter grads at every sampled step ->
clip_grad_norm NaN -> optimizer step skipped (finite-check) -> weights barely
move, loss flat ~10.8. Escaping seeds show huge early grads (queries norm
~396) then finite. Mechanism hypothesis: FP16 backward overflow through
frozen sender/receiver producing NaN grads seed-dependently.
ROUND 3 candidates (300 steps, escape same definition): combo
no_tanh+prefix_uniform; loss_scale0.01 (loss x0.01 before backward, Adam
scale-invariant in exact arithmetic); loss_scale0.001; grad_nan_zero
(nan_to_num_ on grads before clip); loss_scale0.01+combo;
grad_nan_zero+combo. Seeds 777+999 first (both stuck under every round1/2
variant); candidates escaping BOTH then also seeds 123, 20261230, 31337.
Winner = most escapes/5, tie lowest mean tail loss. Confirm bars V1-V5
unchanged, winner recipe from round3 if it beats round1 winner escape count,
else round1 winner. Attribution limits stated in report.

### Seedrobust round3 result + round4 amendment (before round-4 training)
Round3: 0/12 escapes. Loss downscale x0.01/x0.001 and grad nan_to_num do
NOT cure NaN grads (post-zeroing grad norms exactly 0.0: essentially all
grad elements NaN at sampled steps); combo stuck where components escaped.
Revised mechanism: NaN likely generated in FP16 forward/backward through
frozen models (activation overflow -> inf/NaN logits masked by nan_to_num
in loss, finite loss, NaN grad), not gradient magnitude.
ROUND4 candidates (300 steps, escape same): soft_scale0.1 and soft_scale0.03
(FP16, seeds 777+999); fp32_baseline (sender+receiver cast FP32, soft FP32,
seeds 777+999, if both escape also 123/20261230/31337); fp32_no_tanh only
if fp32_baseline fails a stage-1 seed (seeds 777+999, then same extension).
Winner = most escapes (max 5), tie lowest mean tail. Confirm V1-V5 unchanged
with round4 winner if escapes>=4/5 or beats no_tanh 2/4; else confirm
no_tanh as preregistered and report fix NOT found. FP32 confirm runtime/VRAM
reported; recipe change (model dtype) disclosed as the fix if it wins.
Round4 result: fp32_no_tanh escapes 4/5 (31337 tail4.05 fail), fp32 grads
all finite, FP16 soft-scale grads still NaN. Winner fp32_no_tanh per rule.
Confirm execution split for Kaggle runtime ceiling (bars/recipe unchanged):
kernel A seeds 20261230/777/123, kernel B seeds 999/31337, each 2400 steps
bs64 eval512, adapters banked; then controls+weighted-continue kernel from
median/best adapters. FP32 OOM fixes from probe4 v2 carried (gradient
checkpointing, logits_to_keep, expandable_segments; math identical).

## Amendment 2026-12-31 validation selection + adapter averaging (BEFORE any valavg run)
Peter chose validation selection + adapter averaging. Facts: fp32_no_tanh
confirm 5 seeds exact/512 seed99: 20261230 126 (24.61%), 777 82 (16.02%),
123 262 (51.17%), 999 120 (23.44%, median), 31337 5 (0.98%); V1/V2 missed,
zero diverged. All 5 final adapters banked locally (sha256 verified vs
SEEDROBUST_REPORT for best/median; all five hashed in VALAVG_REPORT).
No periodic checkpoints exist from confirm.
QUOTA/BUDGET PLAN (hard): Kaggle lesteryannes GPU quota read before run
19:16:14 used / 30h (~10.7h left). Plan: Leg A eval-only averaging kernel
est <=0.7h; Leg B retrain 3 seeds (31337 worst, 999 median, 777) FP32
2400 steps bs64 with val checkpointing est ~2.2h/seed = ~6.6h; total est
<=7.3h, reserve >=3h. This exceeds ~6h soft cap, stated here in advance per
instruction. If Leg A or first Leg B kernel shows runtime >> estimate,
drop seed 777 retrain (label reduced) rather than breach reserve.
Validation set: held() messages, seed 12345, n=256 (same val definition as
Scale3/seedrobust continue; distinct from test seed99 n=512). ALL selection
(top-k, checkpoint, arm choice) on validation only; test512 once per arm.
LEG A arms (single-adapter unless labelled ensemble): A0 median seed999
control (val+test re-eval), A1 uniform weight average all5, A2 uniform
weight average top3 by val exact, A3 trimmed average all5 (per-coordinate
trim min/max across 5), A4 sign-aware (TIES-style: keep params where >=3/5
agree in sign with mean, else mean) — A3/A4 run regardless, not only on
collapse, to avoid conditional-arm bias; A5 logit ensemble all5 (mean
log-prob next token, 5 adapters, NOT a single adapter, labelled);
A6 logit ensemble top3-by-val. Per-seed val256 for all 5 first.
Controls null/shuffle n=256 on best single-adapter arm by val.
LEG B: retrain fp32_no_tanh exact confirm recipe seeds 31337, 999, 777,
2400 steps bs64, val256 eval every 200 steps, save best-val adapter +
final adapter per seed; test512 once each for best-val and final.
Replication check: retrained final exact vs original confirm exact reported
(GPU nondeterminism may shift trajectory; selection claim rests on
within-run best-val vs final, not cross-run).
Bars (missed=missed): W1 best single-adapter averaging arm (A1-A4, chosen
by val) test exact >=30% (154/512). W2 ensemble A5 or A6 test exact >=30%
and > median control test. W3 validation selection: median of 3 seeds'
best-val test exact >=25% (128/512) AND >=2/3 seeds best-val test >=
their final test. W4 rescue: seed31337 best-val test exact >=10% (52/512)
vs original 0.98%. W5 best overall test exact vs 51.17% (262/512) reported,
maintained if >=262. W6 controls null/shuffle <=2% n=256 best arm.
Quota before/after reported. Push after verified merge only.

## Amendment 2027-01-01 ensemble distillation into single adapter (BEFORE any distill run)
Peter chose distill ensemble into single adapter. Facts: logit ensemble
all5 test 445/512=86.91%, top3 432/512=84.38%, best single seed123
262/512=51.17%, median seed999 120/512=23.44%, weight averaging 0/512.
Ensemble null/shuffle controls were NOT run last leg (named gap).
COMPUTE (hard budget): Kaggle lesteryannes quota read 2027-01-01 before
run: used 26:09:15/30h, left 3:50:45. Keep >=1h Kaggle reserve. Prefer
Colab free T4 first: provisioning cap ~30min, primary account + ONE
fallback account (identifiers scrubbed), isolated registry, restore primary after, teardown
verified. Kaggle only if Colab blocks AND estimated kernel runtime fits
within left-minus-1h-reserve (<=~2.8h). Route/quota before/after reported.
TEACHER: all5 logit ensemble (mean next-token log-prob, fp32_no_tanh
adapters, sha256 as VALAVG_REPORT). Teacher soft targets precomputed ONCE
on training-distribution pool only (held() combos excluded; templates
0-2 as training, prefix 64D): pool = all non-held combos shuffled
seed777001, tpl=i%3, adaptively truncated to 8192/6144 only if measured
precompute rate projects >25min (truncation stated). Store top-64 mean
log-prob values+indices per answer token position (teacher forcing on
ground-truth answer prefix); KD uses top-64 renormalized at temperature
T=2 (truncation approximation stated). Cache reused across student arms.
STUDENT arms prioritized: A init seed123 adapter, B init median seed999
(if compute budget after A), C fresh init only if budget remains.
Recipe: FP32 sender+receiver, no_tanh (FP16 NaN lesson), full 64D z
(no prefix masking in KD phase, stated deviation from confirm recipe),
bs64, cap 1000 steps/arm, lr peak 3e-4 cosine warmup50 floor10%,
loss = 0.7*KD(T=2, top64) + 0.3*hard CE, clip1.0. Validation exact
n=256 seed12345 every 100 steps, best-val checkpoint selection
(plateau stop stale>=4), test512 seed99 ONCE for selected checkpoint.
CHEAP CONTROLS first: ensemble null (all z=0) + shuffle (same permutation
all adapters) n=256; ensemble bandwidth prefix 4/8/16/32/64 n=256.
Student selected controls null/shuffle n=256.
Bars (missed=missed): X1 PRIMARY student A selected test exact >=65%
(333/512). X2 stretch >=75% (384/512), >=80% (410/512) reported.
X3 student A >262/512 best single. X4 ensemble null AND shuffle each
<=2% n=256; student A selected null/shuffle each <=2% n=256.
X5 ensemble bandwidth curve reported (monotonicity stated, no pass bar).
X6 arm B if run: exact vs median 120/512 and vs 262/512 reported.
If both compute routes block: BLOCKED, no numbers claimed, honest
labelled push only. Push after verified merge only.
