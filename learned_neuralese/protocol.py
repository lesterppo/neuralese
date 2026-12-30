"""Lane 1B: LEARNED neuralese, capability-first (Peter direction
2026-12-30: "Set free the AI with neuralese. No need any safety
guardrail at this stage." Translator-fidelity / monitorability /
steganography requirements DROPPED (prereg B14 void). Opacity is not
failure; we report what emerges. Success = task success / bits /
compositional + partner generalization / transfer.)

Origin: Andreas, Dragan & Klein, "Translating Neuralese", ACL 2017
(arXiv:1704.06960): neuralese = real-valued message vectors from an
automatically induced protocol, NOT a predefined convention. Here the
message is a continuous vector with UNLABELLED dimensions; no attribute
is assigned to any dimension/slot/codebook. Typed attributes are the
sender's private task state and the receiver's required action (eval
scaffolding), and in the final training phase even that supervision is
withdrawn (decision-only loss). Lane 1 grammar codec = comparison /
fallback only; nothing here uses it.

General agent tasks: delegation, tool-result relay, state sync, plan
handoff, error/repair. Sender sees family/tool/object/constraint/
priority + uncertainty/progress; receiver sees ONLY the vector and must
act (proceed / escalate / repair-retry / defer, a deterministic task
rule over the true state -- the rule is the task, not the format).

Extensions measured: bandwidth scaling 4/8/16/32D on a harder expanded
state; population training with held-out partner pairs + turnover
(new agent onboards to a frozen population); multi-round latent
dialogue (receiver emits latent queries, sender replies) on plan
sequences; scaffolding withdrawal; iterative transfer to sequences.
Numpy only, manual backprop, Adam. Bits claimed only under quantization
(raw float32 = D*32 bits, stated where relevant).
"""
from __future__ import annotations

import itertools
import json
import time

import numpy as np

FAMILIES = ["delegation", "tool_result_relay", "state_sync",
            "plan_handoff", "error_repair"]
TOOLS = ["none", "search", "code_exec", "file_read", "file_write",
         "http_get", "shell", "database"]
OBJECTS = ["task", "plan", "result", "error", "state", "context",
           "file", "evidence"]
CONSTRAINTS = ["none", "read_only", "no_network", "budget_low",
               "deadline_hard", "human_approval"]
PRIORITIES = [0, 1, 2, 3]
ATTRS = [("family", FAMILIES), ("tool", TOOLS), ("object", OBJECTS),
         ("constraint", CONSTRAINTS), ("priority", PRIORITIES)]
ATTR_SIZES = [len(v) for _, v in ATTRS]
DECISIONS = ["proceed", "escalate_human", "repair_retry", "defer"]

# Expanded harder state for bandwidth scaling (B18): ~20.5 bits of
# categorical state + 2 continuous, so small channels saturate.
EXP_ATTRS = [("family", FAMILIES),
             ("tool", TOOLS + ["email", "calendar", "browser", "delegate"]),
             ("object", OBJECTS + ["query", "hypothesis", "schedule",
                                   "message"]),
             ("constraint", CONSTRAINTS + ["exact_format", "sandbox"]),
             ("actor", ["planner", "executor", "reviewer", "tool_agent",
                        "human", "llm", "small_model", "coordinator"]),
             ("provenance", ["none", "self", "tool_output", "peer_agent",
                             "human", "memory", "web", "sensor"]),
             ("priority", PRIORITIES)]
EXP_SIZES = [len(v) for _, v in EXP_ATTRS]


def decision_rule(attrs, uncertainty, expanded=False):
    fam = attrs[:, 0]
    con = attrs[:, 3]
    pri = attrs[:, -1]
    d = np.zeros(len(attrs), dtype=int)
    d[(pri == 0) & (uncertainty > 0.5)] = 3
    d[fam == FAMILIES.index("error_repair")] = 2
    d[(con == CONSTRAINTS.index("human_approval")) |
      (uncertainty > 0.8)] = 1
    return d


def all_combos(sizes=ATTR_SIZES):
    return np.array(list(itertools.product(*[range(k) for k in sizes])),
                    dtype=int)


def split_combos(seed=0, train_frac=0.6, sizes=ATTR_SIZES):
    combos = all_combos(sizes)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(combos))
    cut = int(train_frac * len(combos))
    return combos[idx[:cut]], combos[idx[cut:]]


def sample_states(rng, combos, n):
    attrs = combos[rng.integers(0, len(combos), n)]
    cont = rng.random((n, 2)).astype(np.float32)
    return {"attrs": attrs, "cont": cont,
            "decision": decision_rule(attrs, cont[:, 0])}


def sample_expanded(rng, n):
    """Expanded state sampled iid (combo space 1.47M; held-out = fresh
    sample, unseen-combination rate ~100% at these n)."""
    attrs = np.stack([rng.integers(0, k, n) for k in EXP_SIZES], 1)
    cont = rng.random((n, 2)).astype(np.float32)
    return {"attrs": attrs, "cont": cont,
            "decision": decision_rule(attrs, cont[:, 0], expanded=True)}


def sender_input(states, sizes=ATTR_SIZES):
    n = len(states["attrs"])
    parts = []
    for j, k in enumerate(sizes):
        oh = np.zeros((n, k), np.float32)
        oh[np.arange(n), states["attrs"][:, j]] = 1.0
        parts.append(oh)
    parts.append(states["cont"])
    return np.concatenate(parts, 1)


# --- MLP with manual backprop (cache-explicit for unrolled dialogue) ----
class MLP:
    def __init__(self, sizes, rng, out_act=None):
        self.W = [(rng.standard_normal((a, b)) * np.sqrt(2.0 / a)
                   ).astype(np.float32) for a, b in zip(sizes, sizes[1:])]
        self.b = [np.zeros(b, np.float32) for b in sizes[1:]]
        self.out_act = out_act

    def params(self):
        return [p for pair in zip(self.W, self.b) for p in pair]

    def forward(self, x):
        acts = [x]
        h = x
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            h = h @ W + b
            last = i == len(self.W) - 1
            if last and self.out_act == "tanh":
                h = np.tanh(h)
            elif not last:
                h = np.maximum(h, 0)
            acts.append(h)
        self._acts = acts
        return h

    def backward(self, dout, acts=None):
        acts = acts if acts is not None else self._acts
        grads_W = [None] * len(self.W)
        grads_b = [None] * len(self.b)
        dh = dout
        for i in reversed(range(len(self.W))):
            last = i == len(self.W) - 1
            if last and self.out_act == "tanh":
                dh = dh * (1 - acts[-1] ** 2)
            elif not last:
                dh = dh * (acts[i + 1] > 0)
            grads_W[i] = acts[i].T @ dh
            grads_b[i] = dh.sum(0)
            dh = dh @ self.W[i].T
        return [g for pair in zip(grads_W, grads_b) for g in pair], dh


class Adam:
    def __init__(self, params, lr=3e-3):
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0
        self.lr = lr

    def step(self, params, grads):
        self.t += 1
        for i in range(len(params)):
            self.m[i] = 0.9 * self.m[i] + 0.1 * grads[i]
            self.v[i] = 0.999 * self.v[i] + 0.001 * grads[i] ** 2
            params[i] -= self.lr * (self.m[i] / (1 - 0.9 ** self.t)) / (
                np.sqrt(self.v[i] / (1 - 0.999 ** self.t)) + 1e-8)


def _ce_grad(logits, y):
    p = np.exp(logits - logits.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    dl = p.copy()
    dl[np.arange(len(y)), y] -= 1
    return dl / len(y)


class Protocol:
    """One agent: sender net + receiver net. Message dims unlabelled."""

    def __init__(self, dim=8, seed=0, hidden=96, sizes=ATTR_SIZES):
        rng = np.random.default_rng(seed)
        self.dim, self.sizes = dim, sizes
        self.sender = MLP([sum(sizes) + 2, hidden, hidden, dim], rng,
                          out_act="tanh")
        self.trunk = MLP([dim, hidden, hidden], rng)
        head_sizes = list(sizes) + [len(DECISIONS)]
        self.heads = [(rng.standard_normal((hidden, k)) *
                       np.sqrt(2.0 / hidden)).astype(np.float32)
                      for k in head_sizes]
        self.head_b = [np.zeros(k, np.float32) for k in head_sizes]
        self.cont_head = (rng.standard_normal((hidden, 2)) *
                          np.sqrt(2.0 / hidden)).astype(np.float32)
        self.cont_b = np.zeros(2, np.float32)
        self.s_opt = Adam(self.sender_params())
        self.r_opt = Adam(self.receiver_params())

    def sender_params(self):
        return self.sender.params()

    def receiver_params(self):
        return (self.trunk.params() + self.heads + self.head_b +
                [self.cont_head, self.cont_b])

    def message(self, states):
        return self.sender.forward(sender_input(states, self.sizes))

    def receive(self, z):
        h = self.trunk.forward(z)
        logits = [h @ W + b for W, b in zip(self.heads, self.head_b)]
        cont = 1 / (1 + np.exp(-(h @ self.cont_head + self.cont_b)))
        return logits, cont

    def train_step(self, sender_agent, states, noise=0.03,
                   decision_only=False, update_sender=True,
                   update_receiver=True):
        """One end-to-end step: sender_agent sends, self receives.
        decision_only=True withdraws attribute/continuous supervision
        (text scaffolding off; only task-action loss remains)."""
        batch = len(states["attrs"])
        z = sender_agent.message(states)
        sender_acts = sender_agent.sender._acts
        if not hasattr(self, "_noise_rng"):
            self._noise_rng = np.random.default_rng(12345)
        z_in = z + self._noise_rng.standard_normal(z.shape).astype(
            np.float32) * noise if noise else z
        logits, cont = self.receive(z_in)
        trunk_acts = self.trunk._acts
        h = trunk_acts[-1]
        targets = [states["attrs"][:, j]
                   for j in range(len(self.sizes))] + [states["decision"]]
        dh = np.zeros_like(h)
        g_heads = [np.zeros_like(W) for W in self.heads]
        g_head_b = [np.zeros_like(b) for b in self.head_b]
        active = [len(targets) - 1] if decision_only else range(len(targets))
        for j in active:
            dl = _ce_grad(logits[j], targets[j])
            g_heads[j] = h.T @ dl
            g_head_b[j] = dl.sum(0)
            dh += dl @ self.heads[j].T
        g_cont = np.zeros_like(self.cont_head)
        g_cont_b = np.zeros_like(self.cont_b)
        if not decision_only:
            dcont = 4.0 * (cont - states["cont"]) / batch
            draw = dcont * cont * (1 - cont)
            g_cont = h.T @ draw
            g_cont_b = draw.sum(0)
            dh += draw @ self.cont_head.T
        g_trunk, dz = self.trunk.backward(dh, trunk_acts)
        if update_receiver:
            self.r_opt.step(self.receiver_params(),
                            g_trunk + g_heads + g_head_b + [g_cont, g_cont_b])
        if update_sender:
            g_sender, _ = sender_agent.sender.backward(dz, sender_acts)
            sender_agent.s_opt.step(sender_agent.sender_params(), g_sender)

    def train(self, train_combos, steps=6000, batch=256, seed=1,
              noise=0.03, expanded=False, decision_only=False):
        rng = np.random.default_rng(seed)
        t0 = time.time()
        for _ in range(steps):
            st = (sample_expanded(rng, batch) if expanded
                  else sample_states(rng, train_combos, batch))
            self.train_step(self, st, noise=noise,
                            decision_only=decision_only)
        self.train_seconds = round(time.time() - t0, 1)
        self.train_steps = steps
        return self


def quantize(z, levels):
    return np.round(np.clip(z, -1, 1) * levels) / levels


def evaluate(sender_agent, receiver_agent, combos=None, n=4000, seed=99,
             channel="clean", sigma=0.1, expanded=False, attr_names=None):
    rng = np.random.default_rng(seed)
    st = (sample_expanded(rng, n) if expanded
          else sample_states(rng, combos, n))
    z = sender_agent.message(st)
    if channel == "null":
        z = np.zeros_like(z)
    elif channel == "shuffle":
        z = z[rng.permutation(n)]
    elif channel == "noise":
        z = z + rng.standard_normal(z.shape).astype(np.float32) * sigma
    elif channel in ("int8", "int4", "ternary"):
        z = quantize(z, {"int8": 127, "int4": 7, "ternary": 1}[channel])
    logits, cont = receiver_agent.receive(z)
    na = len(sender_agent.sizes)
    pred_attrs = np.stack([logits[j].argmax(1) for j in range(na)], 1)
    pred_dec = logits[na].argmax(1)
    names = attr_names or [a[0] for a in ATTRS]
    out = {
        "n": n,
        "attr_accuracy": {names[j]: float((pred_attrs[:, j] ==
                                           st["attrs"][:, j]).mean())
                          for j in range(na)},
        "exact_match": float((pred_attrs == st["attrs"]).all(1).mean()),
        "exact_correct": int((pred_attrs == st["attrs"]).all(1).sum()),
        "decision_accuracy": float((pred_dec == st["decision"]).mean()),
        "decision_correct": int((pred_dec == st["decision"]).sum()),
        "uncertainty_mae": float(np.abs(cont[:, 0] - st["cont"][:, 0]).mean()),
        "progress_mae": float(np.abs(cont[:, 1] - st["cont"][:, 1]).mean()),
        "per_family_decision": {},
    }
    for fi, fam in enumerate(FAMILIES):
        m = st["attrs"][:, 0] == fi
        if m.any():
            out["per_family_decision"][fam] = {
                "accuracy": float((pred_dec[m] == st["decision"][m]).mean()),
                "correct": int((pred_dec[m] == st["decision"][m]).sum()),
                "n": int(m.sum())}
    p = np.exp(logits[na] - logits[na].max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    wrong = pred_dec != st["decision"]
    out["decision_wrong"] = int(wrong.sum())
    out["confident_wrong_frac_of_wrong"] = (
        float((p.max(1)[wrong] > 0.9).mean()) if wrong.any() else 0.0)
    return out


def json_bits(states, attrs=ATTRS):
    total = 0
    for i in range(len(states["attrs"])):
        d = {}
        for j, (name, vocab) in enumerate(attrs):
            d[name] = (int(states["attrs"][i, j]) if name == "priority"
                       else vocab[states["attrs"][i, j]])
        d["uncertainty"] = round(float(states["cont"][i, 0]), 2)
        d["progress"] = round(float(states["cont"][i, 1]), 2)
        total += 8 * len(json.dumps(d, separators=(",", ":"),
                                     sort_keys=True).encode())
    return total / len(states["attrs"])


# --- Emergence post-hoc (report what emerges; no constraint) -------------
def _spearman(a, b):
    def rank(x):
        order = np.argsort(x)
        r = np.empty(len(x), float)
        r[order] = np.arange(len(x))
        return r
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


def topographic_similarity(proto, combos, n=800, seed=11, pairs=30000):
    rng = np.random.default_rng(seed)
    st = sample_states(rng, combos, n)
    z = proto.message(st)
    i, j = rng.integers(0, n, pairs), rng.integers(0, n, pairs)
    keep = i != j
    i, j = i[keep], j[keep]
    meaning = ((st["attrs"][i] != st["attrs"][j]).sum(1) +
               np.abs(st["cont"][i] - st["cont"][j]).sum(1))
    msg = np.linalg.norm(z[i] - z[j], axis=1)
    return {"spearman_rho": _spearman(meaning, msg), "pairs": int(len(i))}


def disentanglement(proto, combos, n=4000, seed=12):
    rng = np.random.default_rng(seed)
    st = sample_states(rng, combos, n)
    z = proto.message(st)
    eta = np.zeros((proto.dim, 5))
    for d in range(proto.dim):
        total = z[:, d].var()
        for a in range(5):
            between = sum((st["attrs"][:, a] == v).mean() *
                          (z[st["attrs"][:, a] == v, d].mean() -
                           z[:, d].mean()) ** 2
                          for v in range(ATTR_SIZES[a])
                          if (st["attrs"][:, a] == v).any())
            eta[d, a] = between / total if total > 0 else 0.0
    half = n // 2
    X = np.concatenate([z, np.ones((n, 1), np.float32)], 1)
    lin_acc = {}
    for a in range(5):
        Y = np.eye(ATTR_SIZES[a])[st["attrs"][:half, a]]
        Wa = np.linalg.solve(X[:half].T @ X[:half] +
                             np.eye(X.shape[1]), X[:half].T @ Y)
        lin_acc[ATTRS[a][0]] = float(
            ((X[half:] @ Wa).argmax(1) == st["attrs"][half:, a]).mean())
    return {
        "eta2_per_dim_x_attr": {
            f"dim{d}": {ATTRS[a][0]: round(float(eta[d, a]), 3)
                        for a in range(5)} for d in range(proto.dim)},
        "best_dim_eta2_per_attr": {ATTRS[a][0]: round(float(eta[:, a].max()), 3)
                                   for a in range(5)},
        "mean_best_dim_eta2": round(float(eta.max(0).mean()), 3),
        "linear_probe_accuracy": lin_acc, "n": n,
        "note": "eta2~1 one attr/dim = disentangled axis; spread = "
                "distributed/holistic code. Post-hoc only."}
