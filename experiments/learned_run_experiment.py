"""Lane 1B capability-first experiment runner -> results.json.
Peter direction: set free, no guardrail stage; B14 void. Bars here:
B13 learned held-out >=80%, B15 emergence reported, B17 partner
generalization >=70% of co-trained, B18 bandwidth scaling 4/8/16/32D.
(B16 LLM latent leg = Lane 4 Colab, not this lane.)"""
import json
import os
import time
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import numpy as np

from learned_neuralese.population import (Dialogue, onboard_newcomer,
                                          pair_matrix, sample_plans,
                                          train_population)
from learned_neuralese.protocol import (EXP_ATTRS, EXP_SIZES, Protocol,
                                        decision_rule, disentanglement,
                                        evaluate, json_bits, sample_states,
                                        split_combos, topographic_similarity)

t0 = time.time()
train_combos, held_combos = split_combos(seed=0)
res = {"combo_space": {"total": int(len(train_combos) + len(held_combos)),
                       "train_combos": int(len(train_combos)),
                       "heldout_unseen_combos": int(len(held_combos)),
                       "note": "every value seen; held-out = unseen combos"},
       "direction": "capability-first, unconstrained emergent protocol; "
                    "translator/monitorability/stego dropped (B14 void)"}

# 1) Main co-trained pair D8 ----------------------------------------------
proto = Protocol(dim=8, seed=0).train(train_combos, steps=4000, batch=192, seed=1)
res["main_D8"] = {"train_steps": 4000, "train_seconds": proto.train_seconds}
res["main_D8"]["iid_train_combos"] = evaluate(proto, proto, train_combos)
res["main_D8"]["heldout_unseen_combos"] = evaluate(proto, proto, held_combos)
for ch in ["null", "shuffle"]:
    res["main_D8"][f"heldout_{ch}_control"] = evaluate(
        proto, proto, held_combos, channel=ch)
res["channel_heldout_D8"] = {}
for ch, bits in [("clean", 256), ("int8", 64), ("int4", 32),
                 ("ternary", 16)]:
    ev = evaluate(proto, proto, held_combos, channel=ch)
    res["channel_heldout_D8"][ch] = {
        "bits_per_message": bits, "decision_accuracy": ev["decision_accuracy"],
        "exact_match": ev["exact_match"],
        "uncertainty_mae": ev["uncertainty_mae"]}
for sigma in [0.05, 0.1, 0.2, 0.3]:
    ev = evaluate(proto, proto, held_combos, channel="noise", sigma=sigma)
    res["channel_heldout_D8"][f"gaussian_sigma_{sigma}"] = {
        "decision_accuracy": ev["decision_accuracy"],
        "exact_match": ev["exact_match"]}
print("main done", round(time.time() - t0), flush=True)

# 2) Emergence post-hoc (report only) --------------------------------------
res["emergence"] = {
    "topographic_similarity_heldout": topographic_similarity(proto, held_combos),
    "disentanglement_heldout": disentanglement(proto, held_combos)}

# 3) Scaffolding withdrawal: decision-only final phase ---------------------
before = evaluate(proto, proto, held_combos)
proto.train(train_combos, steps=2000, batch=192, seed=2, decision_only=True)
after = evaluate(proto, proto, held_combos)
res["scaffolding_withdrawal"] = {
    "phase": "2000 extra steps, decision-action loss ONLY "
             "(attribute/continuous supervision withdrawn)",
    "before_decision_accuracy": before["decision_accuracy"],
    "after_decision_accuracy": after["decision_accuracy"],
    "before_exact_match": before["exact_match"],
    "after_exact_match": after["exact_match"],
    "before_uncertainty_mae": before["uncertainty_mae"],
    "after_uncertainty_mae": after["uncertainty_mae"], "n": 4000}
print("scaffold done", round(time.time() - t0), flush=True)

# 4) Transfer: single-step protocol reused iteratively for plan sequences --
rng = np.random.default_rng(5)
plans = sample_plans(rng, 2000, L=4)
seq_ok = np.ones(2000, bool)
for s in range(4):
    attrs = np.stack([np.full(2000, 3), plans["steps"][:, s, 0],
                      plans["steps"][:, s, 1], np.zeros(2000, int),
                      plans["pri"]], 1)
    st = {"attrs": attrs, "cont": plans["cont"],
          "decision": decision_rule(attrs, plans["cont"][:, 0])}
    logits, _ = proto.receive(proto.message(st))
    seq_ok &= (logits[1].argmax(1) == plans["steps"][:, s, 0]) & \
              (logits[2].argmax(1) == plans["steps"][:, s, 1])
res["transfer_iterative_sequence"] = {
    "n_plans": 2000, "steps_per_plan": 4,
    "sequence_exact_match": float(seq_ok.mean()),
    "note": "protocol trained on single coordination states, never on "
            "sequences; reused per step (family=plan_handoff). "
            "4 messages/plan."}

# 5) Bandwidth scaling B18 on expanded harder state ------------------------
res["bandwidth_scaling_expanded"] = {
    "state": "family5 x tool12 x object12 x constraint8 x actor8 x "
             "provenance8 x priority4 = 1,474,560 combos (~20.5 bits) "
             "+ uncertainty + progress; fresh-sample held-out"}
for dim in [4, 8, 16, 32]:
    p = Protocol(dim=dim, seed=0, sizes=EXP_SIZES).train(
        None, steps=3000, batch=192, seed=1, expanded=True)
    ev = evaluate(p, p, n=4000, expanded=True,
                  attr_names=[a[0] for a in EXP_ATTRS])
    ev4 = evaluate(p, p, n=4000, expanded=True, channel="int4",
                   attr_names=[a[0] for a in EXP_ATTRS])
    ev8 = evaluate(p, p, n=4000, expanded=True, channel="int8",
                   attr_names=[a[0] for a in EXP_ATTRS])
    res["bandwidth_scaling_expanded"][f"D{dim}"] = {
        "decision_accuracy": ev["decision_accuracy"],
        "exact_match": ev["exact_match"], "exact_correct": ev["exact_correct"],
        "n": 4000, "uncertainty_mae": ev["uncertainty_mae"],
        "int4_bits": dim * 4, "int4_exact_match": ev4["exact_match"],
        "int4_decision_accuracy": ev4["decision_accuracy"],
        "int8_bits": dim * 8, "int8_exact_match": ev8["exact_match"],
        "train_seconds": p.train_seconds}
    print(f"bandwidth D{dim} done", round(time.time() - t0), flush=True)

# 6) Population + partner generalization B17 + turnover --------------------
agents, pop_info = train_population(train_combos=train_combos)
matrix = pair_matrix(agents, held_combos, n=2000)
held_pairs = [(0, 1), (1, 0), (2, 3), (3, 2), (4, 5), (5, 4)]
trained = [v for k, v in matrix.items()
           if tuple(map(int, k.split("->"))) not in held_pairs]
held = [matrix[f"{i}->{j}"] for i, j in held_pairs]
self_acc = np.mean([evaluate(a, a, held_combos, n=2000)["decision_accuracy"]
                    for a in agents])
res["population"] = {
    **pop_info, "n_agents": 6, "dim": 8,
    "heldout_pairs_never_trained_together": [f"{i}->{j}" for i, j in held_pairs],
    "trained_pair_decision_accuracy_mean":
        float(np.mean([v["decision_accuracy"] for v in trained])),
    "trained_pair_exact_match_mean":
        float(np.mean([v["exact_match"] for v in trained])),
    "heldout_pair_decision_accuracy_mean":
        float(np.mean([v["decision_accuracy"] for v in held])),
    "heldout_pair_exact_match_mean":
        float(np.mean([v["exact_match"] for v in held])),
    "self_pair_decision_accuracy_mean": float(self_acc),
    "partner_generalization_ratio_decision":
        float(np.mean([v["decision_accuracy"] for v in held]) /
              np.mean([v["decision_accuracy"] for v in trained])),
    "partner_generalization_ratio_exact":
        float(np.mean([v["exact_match"] for v in held]) /
              np.mean([v["exact_match"] for v in trained])),
    "pair_matrix": matrix, "eval_n_per_pair": 2000}
print("population done", round(time.time() - t0), flush=True)

new, onboard_info = onboard_newcomer(agents, train_combos, held_combos)
res["turnover_onboarding"] = {
    **onboard_info,
    "population_frozen": True,
    "reference_trained_pair_decision_accuracy":
        res["population"]["trained_pair_decision_accuracy_mean"]}
print("turnover done", round(time.time() - t0), flush=True)

# 7) Multi-round latent dialogue -------------------------------------------
res["latent_dialogue_plan"] = {
    "state": "ordered 4-step plan (tool8 x object8 per step = 24 bits) "
             "+ family + priority; D=4, int4-quantized both directions "
             "(STE training), noise sigma=0.03 in training"}
for rounds in [1, 2, 3]:
    d = Dialogue(dim=4, rounds=rounds, seed=0).train(steps=3000, batch=192, seed=1)
    evq = d.evaluate(n=4000, quant_levels=7)
    evn = d.evaluate(n=4000, quant_levels=7, noise=0.1)
    bits = rounds * 4 * 4 + (rounds - 1) * 4 * 4  # msgs + queries, int4
    res["latent_dialogue_plan"][f"rounds_{rounds}"] = {
        **evq, "total_bits_int4_both_directions": bits,
        "plan_exact_at_noise_sigma_0.1": evn["plan_exact_match"],
        "train_seconds": d.train_seconds}
    print(f"dialogue R{rounds} done", round(time.time() - t0), flush=True)
# one wide single-shot comparison: D=12 one round = same bits as R3 D4? R3 bits=80; D20 int4=80
d = Dialogue(dim=20, rounds=1, seed=0).train(steps=3000, batch=192, seed=1)
res["latent_dialogue_plan"]["single_shot_D20_same_bits_as_R3"] = {
    **d.evaluate(n=4000, quant_levels=7),
    "total_bits_int4_both_directions": 80, "train_seconds": d.train_seconds}

# 8) Bits comparison ---------------------------------------------------------
rng = np.random.default_rng(3)
stb = sample_states(rng, held_combos, 1000)
jb = json_bits(stb)
res["bits_comparison"] = {
    "json_mean_bits": jb, "json_n": 1000,
    "learned_D8_int8_bits": 64, "ratio_vs_json_int8": 64 / jb,
    "learned_D8_int4_bits": 32, "ratio_vs_json_int4": 32 / jb,
    "learned_D8_float32_bits": 256, "ratio_vs_json_float32": 256 / jb,
    "lane1_grammar_bits": 176,
    "lane1_grammar_ratio_vs_json_reported": 0.141,
    "note": "JSON encodes same 5 attrs + uncertainty + progress (2dp). "
            "Lane1 grammar 176b encodes similar typed message with EXACT "
            "recovery + spec interoperability; learned recovery is "
            "approximate and pair/population-private unless co-trained. "
            "Learned wins bits/rate-flexibility/continuous state/noise "
            "grace; grammar wins exactness/audit/new-peer interop."}

res["bars"] = {
    "B13_heldout_decision_ge_80pct":
        res["main_D8"]["heldout_unseen_combos"]["decision_accuracy"] >= 0.80,
    "B13_heldout_exact_ge_80pct":
        res["main_D8"]["heldout_unseen_combos"]["exact_match"] >= 0.80,
    "B14": "VOID per Peter direction 2026-12-30 (dropped)",
    "B15_emergence_reported": True,
    "B17_partner_generalization_ge_70pct_of_cotrained":
        res["population"]["partner_generalization_ratio_decision"] >= 0.70,
    "B18_bandwidth_scaling_4_8_16_32_measured": True,
}
res["wall_seconds"] = round(time.time() - t0, 1)
with open("results.json", "w") as f:
    json.dump(res, f, indent=1)
print(json.dumps({k: v for k, v in res.items()
                  if k not in ("population",)}, indent=1)[:7000])
print("population summary:", {k: v for k, v in res["population"].items()
                              if k != "pair_matrix"})
print("wall", res["wall_seconds"])
