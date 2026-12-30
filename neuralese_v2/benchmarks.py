"""Benchmark suite: real agent tasks vs text baseline + prereg bars B1-B8.

Real-task centre (Peter clarification): delegation, tool-result relay,
plan handoff, error recovery, state sync, uncertainty/provenance query,
multi-agent broadcast, context handoff. Referential game = one control.
"""
from __future__ import annotations
import itertools, json, time
import numpy as np
from .grammar import ACTS, REGISTRIES, Message
from . import codec, learned
from .dialogue import broadcast, simulate_repair
from .interop import Capabilities, negotiate, send, receive

REAL_TASKS = [
    ("delegation", Message(act="delegate", actor="planner", tool="search",
                           object="task", constraint="read_only",
                           provenance="self", uncertainty=0.1,
                           deadline_min=30, priority=2)),
    ("tool_result_relay", Message(act="report", actor="tool_agent",
                                  tool="code_exec", object="result",
                                  constraint="exact_format",
                                  provenance="tool_output", uncertainty=0.05)),
    ("plan_handoff", Message(act="assert", actor="planner", tool="delegate",
                             object="plan", constraint="human_approval",
                             provenance="peer_agent", uncertainty=0.3,
                             deadline_min=120)),
    ("error_recovery", Message(act="repair", actor="executor", tool="shell",
                               object="error", constraint="sandbox",
                               provenance="tool_output", uncertainty=0.8,
                               priority=3)),
    ("state_sync", Message(act="assert", actor="coordinator", tool="database",
                           object="state", constraint="none",
                           provenance="memory", uncertainty=0.0)),
    ("uncertainty_query", Message(act="query", actor="reviewer",
                                  tool="none", object="evidence",
                                  constraint="none", provenance="web",
                                  uncertainty=0.65)),
    ("context_handoff", Message(act="delegate", actor="llm",
                                tool="delegate", object="context",
                                constraint="budget_low",
                                provenance="peer_agent", uncertainty=0.2,
                                deadline_min=15)),
    ("human_approval_request", Message(act="request", actor="executor",
                                       tool="file_write", object="file",
                                       constraint="human_approval",
                                       provenance="self", uncertainty=0.4)),
]


def _minified_json(msg: Message) -> str:
    """Stronger text baseline: single-letter keys, compact separators."""
    d = {"a": msg.act, "r": msg.actor, "t": msg.tool, "o": msg.object,
         "c": msg.constraint, "p": msg.provenance, "u": msg.uncertainty}
    if msg.deadline_min is not None:
        d["d"] = msg.deadline_min
    if msg.payload is not None:
        d["x"] = msg.payload
    return json.dumps(d, separators=(",", ":"), sort_keys=True)


def _latency_us(fn, reps=2000):
    fn()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t0) / reps * 1e6


def real_task_benchmark():
    rows = []
    for name, msg in REAL_TASKS:
        wire = codec.encode(msg)
        dec = codec.decode(wire)
        exact = all(getattr(dec, s) == getattr(msg, s) for s in
                    ["act", "actor", "tool", "object", "constraint",
                     "provenance", "deadline_min", "priority"])
        jb = len(msg.to_json().encode()) * 8
        mb = len(_minified_json(msg).encode()) * 8
        rows.append({
            "task": name, "wire_bits": len(wire) * 8,
            "json_bits": jb, "minified_json_bits": mb,
            "ratio_vs_json": len(wire) * 8 / jb,
            "ratio_vs_minified": len(wire) * 8 / mb,
            "exact_slot_recovery": exact,
            "human_fallback": msg.to_human()})
    msg = REAL_TASKS[0][1]
    wire = codec.encode(msg)
    lat = {"encode_us": _latency_us(lambda: codec.encode(msg)),
           "decode_us": _latency_us(lambda: codec.decode(wire)),
           "json_dumps_us": _latency_us(lambda: msg.to_json()),
           "json_loads_us": _latency_us(
               lambda: Message.from_dict(json.loads(msg.to_json())))}
    return {"tasks": rows,
            "mean_ratio_vs_json": float(np.mean(
                [r["ratio_vs_json"] for r in rows])),
            "mean_ratio_vs_minified": float(np.mean(
                [r["ratio_vs_minified"] for r in rows])),
            "all_exact": all(r["exact_slot_recovery"] for r in rows),
            "latency_delegation_task": lat}


def codec_benchmark():
    # B2: round-trip over a broad grid + every single-bit flip rejected
    msgs = []
    for act, tool, obj in itertools.product(
            ACTS, REGISTRIES["tool"][:4], REGISTRIES["object"][:4]):
        msgs.append(Message(act=act, actor="planner", tool=tool, object=obj,
                            constraint="sandbox", provenance="peer_agent",
                            uncertainty=51 / 255, deadline_min=45,
                            priority=1,
                            residual=tuple([0.5, -0.5, 0.25, -0.25,
                                            0.0, 1.0, -1.0, 0.125])))
    msgs.append(Message(act="delegate", actor="novel_agent_x",
                        tool="quantum_oracle", object="task",
                        payload="unseen vocab + payload ✓"))
    exact = 0
    for m in msgs:
        d = codec.decode(codec.encode(m))
        q = m.quantized()
        if all(getattr(d, s) == getattr(q, s) for s in
               ["act", "actor", "tool", "object", "constraint",
                "provenance", "deadline_min", "priority", "payload"]) \
                and abs(d.uncertainty - q.uncertainty) < 1e-9 \
                and (q.residual is None or all(
                    abs(a - b) < 1e-9
                    for a, b in zip(d.residual, q.residual))):
            exact += 1
    flips = rejected = 0
    for m in msgs[::17]:
        wire = codec.encode(m)
        for bit in range(len(wire) * 8):
            bad = bytearray(wire)
            bad[bit // 8] ^= 1 << (bit % 8)
            flips += 1
            try:
                codec.decode(bytes(bad))
            except ValueError:
                rejected += 1
    # B3 rule-codec arm: held-out unseen combinations (by construction)
    combos = list(itertools.product(ACTS, REGISTRIES["tool"],
                                    REGISTRIES["object"],
                                    REGISTRIES["constraint"]))
    rng = np.random.default_rng(7); rng.shuffle(combos)
    held = combos[:500]
    slot_ok = slot_tot = 0
    for act, tool, obj, con in held:
        m = Message(act=act, tool=tool, object=obj, constraint=con)
        d = codec.decode(codec.encode(m))
        for s in ["act", "tool", "object", "constraint"]:
            slot_tot += 1
            slot_ok += int(getattr(d, s) == getattr(m, s))
    return {"roundtrip_exact": exact, "roundtrip_n": len(msgs),
            "single_bit_flips": flips, "flips_rejected": rejected,
            "heldout_rule_codec_slot_accuracy": slot_ok / slot_tot,
            "heldout_slots": [slot_ok, slot_tot],
            "note": "rule codec generalizes by construction; NOT emergence"}


def interop_benchmark():
    msg = REAL_TASKS[0][1]
    peers = [
        Capabilities(agent="same_spec_llm"),
        Capabilities(agent="older_codebook_small_model",
                     codebook_hash="deadbeefdeadbeef"),
        Capabilities(agent="text_only_tool", wire_versions=()),
        Capabilities(agent="human_fallback", wire_versions=()),
    ]
    rows = broadcast(msg, peers)
    json_bits = len(msg.to_json().encode()) * 8
    return {"broadcast": rows,
            "broadcast_total_bits": sum(r["bits"] for r in rows),
            "json_to_each_bits": json_bits * len(rows),
            "all_exact": all(r["exact"] for r in rows)}


def text_wins_benchmark():
    """Honest boundary: where text still wins, measured."""
    long_payload = Message(
        act="assert", actor="llm", object="hypothesis", provenance="self",
        uncertainty=0.5,
        payload=("The failure is probably a race between the cache "
                 "invalidation and the retry loop; check timestamps "
                 "before assuming the database is at fault. " * 4))
    novel = Message(act="delegate", actor="agent_that_did_not_exist_yesterday",
                    tool="brand_new_tool_v9", object="task",
                    constraint="none", provenance="peer_agent")
    out = {}
    for name, m in [("open_ended_reasoning_payload", long_payload),
                    ("novel_vocabulary", novel)]:
        wire_bits = len(codec.encode(m)) * 8
        json_bits = len(m.to_json().encode()) * 8
        out[name] = {"wire_bits": wire_bits, "json_bits": json_bits,
                     "ratio": wire_bits / json_bits}
    out["boundary"] = (
        "Text wins for open-ended reasoning, novel concepts with no "
        "codebook entry (escape strings cost ~JSON), nuance/argument, "
        "and any peer without the spec. Neuralese wins only for "
        "repeated typed coordination among spec-sharing agents.")
    return out


def run_all(quick=False):
    res = {}
    res["B1_baseline_referential_control"] = learned.baseline_referential(
        steps=1200 if quick else 3000)
    res["B2_B3_codec"] = codec_benchmark()
    res["B3_learned_compositional"] = learned.compositional_mlp(
        steps=1500 if quick else 4000)
    res["B4_candidate_scaling_residual"] = learned.candidate_scaling(
        games=500 if quick else 2000)
    res["B5_noise"] = learned.noise_robustness()
    res["real_tasks"] = real_task_benchmark()
    res["B6_bits"] = {"mean_ratio_vs_json":
                      res["real_tasks"]["mean_ratio_vs_json"],
                      "mean_ratio_vs_minified_json":
                      res["real_tasks"]["mean_ratio_vs_minified"]}
    res["B7_repair"] = simulate_repair(n=500 if quick else 2000)
    res["B8_cross_arch"] = learned.cross_arch(
        n_train_steps=800 if quick else 2500)
    res["interop_broadcast"] = interop_benchmark()
    res["text_wins"] = text_wins_benchmark()
    b1 = res["B1_baseline_referential_control"]
    b4 = res["B4_candidate_scaling_residual"]["16"]
    noise = res["B5_noise"]
    res["bars"] = {
        "B1": b1["accuracy"] >= 0.80 and 0.15 <= b1["null_accuracy"] <= 0.35,
        "B2": res["B2_B3_codec"]["roundtrip_exact"] ==
              res["B2_B3_codec"]["roundtrip_n"] and
              res["B2_B3_codec"]["flips_rejected"] ==
              res["B2_B3_codec"]["single_bit_flips"],
        "B3_rule": res["B2_B3_codec"]["heldout_rule_codec_slot_accuracy"]
                   >= 0.90,
        "B3_learned": res["B3_learned_compositional"]["slot_accuracy"]
                      >= 0.90,
        "B4": b4["accuracy"] >= 0.70 and
              abs(b4["null_accuracy"] - 0.0625) <= 0.05,
        "B5": noise["0.0"]["accuracy"] - noise["0.1"]["accuracy"] <= 0.15,
        "B6": res["B6_bits"]["mean_ratio_vs_json"] <= 0.50,
        "B7": res["B7_repair"]["recovery_rate"] >= 0.80,
        "B8": res["B8_cross_arch"]["agreement"] >= 0.90,
        "B9": "not lane1 (Colab lane)",
        "B10": "see test suite run in RESULTS.md",
    }
    return res
