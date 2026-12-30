"""Population training, partner generalization, turnover onboarding,
and multi-round latent dialogue. Capability-first; no monitorability
constraint anywhere in training."""
from __future__ import annotations

import time

import numpy as np

from .protocol import (ATTR_SIZES, MLP, Adam, Protocol, _ce_grad,
                       evaluate, quantize, sample_states, sender_input)


def train_population(n_agents=6, dim=8, steps=16000, batch=96, seed=20,
                     train_combos=None, heldout_pairs=((0, 1), (2, 3),
                                                        (4, 5))):
    """Random ordered pairs train together, EXCEPT held-out pairs which
    never interact during training (each member trains with others).
    Partner generalization = held-out-pair accuracy vs trained-pair."""
    agents = [Protocol(dim=dim, seed=100 + i) for i in range(n_agents)]
    rng = np.random.default_rng(seed)
    allowed = [(i, j) for i in range(n_agents) for j in range(n_agents)
               if i != j and (i, j) not in heldout_pairs
               and (j, i) not in heldout_pairs]
    t0 = time.time()
    for _ in range(steps):
        i, j = allowed[rng.integers(0, len(allowed))]
        st = sample_states(rng, train_combos, batch)
        agents[j].train_step(agents[i], st)
    return agents, {"train_seconds": round(time.time() - t0, 1),
                    "steps": steps, "batch": batch,
                    "allowed_pairs": len(allowed)}


def pair_matrix(agents, combos, n=2000, seed=99):
    m = {}
    for i, a in enumerate(agents):
        for j, b in enumerate(agents):
            if i != j:
                ev = evaluate(a, b, combos, n=n, seed=seed)
                m[f"{i}->{j}"] = {"decision_accuracy":
                                  ev["decision_accuracy"],
                                  "exact_match": ev["exact_match"]}
    return m


def onboard_newcomer(agents, train_combos, held_combos, dim=8,
                     steps=5000, batch=96, seed=30):
    """Turnover: fresh agent joins a FROZEN population. It trains as
    sender to frozen receivers and receiver from frozen senders
    (alternating). Population params never update. Measures how fast /
    how well a newcomer acquires the population's emergent protocol."""
    new = Protocol(dim=dim, seed=999)
    rng = np.random.default_rng(seed)
    checkpoints = {}
    t0 = time.time()
    for step in range(1, steps + 1):
        partner = agents[rng.integers(0, len(agents))]
        st = sample_states(rng, train_combos, batch)
        if step % 2:
            # newcomer sends -> frozen receiver (update sender only)
            partner.train_step(new, st, update_receiver=False)
        else:
            # frozen sender -> newcomer receives (update receiver only)
            new.train_step(partner, st, update_sender=False)
        if step in (500, 1000, 2000, 3000, 5000):
            ev_send = np.mean([evaluate(new, a, held_combos, n=1000,
                                        seed=7)["decision_accuracy"]
                               for a in agents])
            ev_recv = np.mean([evaluate(a, new, held_combos, n=1000,
                                        seed=7)["decision_accuracy"]
                               for a in agents])
            checkpoints[str(step)] = {
                "newcomer_sends_decision_acc": float(ev_send),
                "newcomer_receives_decision_acc": float(ev_recv)}
    return new, {"checkpoints": checkpoints,
                 "train_seconds": round(time.time() - t0, 1),
                 "steps": steps}


# --- Multi-round latent dialogue on plan sequences ------------------------
# State: ordered plan of L steps, each (tool 8, object 8): 24 bits of
# categorical state at L=4, plus family/priority/uncertainty. One small
# message cannot carry it exactly under quantization/noise; rounds of
# latent query/reply can. Receiver query is itself an unlabelled vector.
SEQ_L = 4


def sample_plans(rng, n, L=SEQ_L):
    steps = np.stack([rng.integers(0, 8, (n, L)),
                      rng.integers(0, 8, (n, L))], 2)  # tool, object
    fam = rng.integers(0, 5, n)
    pri = rng.integers(0, 4, n)
    cont = rng.random((n, 2)).astype(np.float32)
    return {"steps": steps, "fam": fam, "pri": pri, "cont": cont}


def plan_input(plans):
    n, L = plans["fam"].shape[0], plans["steps"].shape[1]
    parts = []
    for s in range(L):
        for k in range(2):
            oh = np.zeros((n, 8), np.float32)
            oh[np.arange(n), plans["steps"][:, s, k]] = 1
            parts.append(oh)
    for vals, k in [(plans["fam"], 5), (plans["pri"], 4)]:
        oh = np.zeros((n, k), np.float32)
        oh[np.arange(n), vals] = 1
        parts.append(oh)
    parts.append(plans["cont"])
    return np.concatenate(parts, 1)


class Dialogue:
    """Sender <-> receiver latent dialogue, R rounds.
    Round r: sender emits z_r from (state, query_{r-1}); receiver trunk
    reads z_r, emits latent query q_r (except after last round) and,
    at the end, decodes the full plan. All vectors unlabelled."""

    def __init__(self, dim=4, rounds=2, seed=0, hidden=96, L=SEQ_L):
        rng = np.random.default_rng(seed)
        self.dim, self.rounds, self.L = dim, rounds, L
        state_dim = L * 16 + 5 + 4 + 2
        self.sender = MLP([state_dim + dim, hidden, hidden, dim], rng,
                          out_act="tanh")
        # recurrent latent working memory: trunk reads [z_r, h_{r-1}]
        self.hidden = hidden
        self.trunk = MLP([dim + hidden, hidden, hidden], rng)
        self.query = MLP([hidden, dim], rng, out_act="tanh")
        head_sizes = [8, 8] * L + [5, 4]
        self.heads = [(rng.standard_normal((hidden, k)) *
                       np.sqrt(2.0 / hidden)).astype(np.float32)
                      for k in head_sizes]
        self.head_b = [np.zeros(k, np.float32) for k in head_sizes]
        self.opt = Adam(self.params())

    def params(self):
        return (self.sender.params() + self.trunk.params() +
                self.query.params() + self.heads + self.head_b)

    def forward(self, plans, quant_levels=None, noise=0.0, rng=None):
        x = plan_input(plans)
        n = len(x)
        q = np.zeros((n, self.dim), np.float32)
        cache = []
        h = np.zeros((n, self.hidden), np.float32)
        for r in range(self.rounds):
            z = self.sender.forward(np.concatenate([x, q], 1))
            s_acts = self.sender._acts
            z_in = z
            if quant_levels:
                z_in = quantize(z, quant_levels)
            if noise:
                z_in = z_in + rng.standard_normal(z.shape).astype(
                    np.float32) * noise
            h = self.trunk.forward(np.concatenate([z_in, h], 1))
            t_acts = self.trunk._acts
            q_acts = None
            if r < self.rounds - 1:
                q = self.query.forward(h)
                q_acts = self.query._acts
                if quant_levels:
                    q = quantize(q, quant_levels)
            cache.append((s_acts, t_acts, q_acts))
        logits = [h @ W + b for W, b in zip(self.heads, self.head_b)]
        return logits, h, cache

    def train(self, steps=6000, batch=256, seed=1, noise=0.03,
              quant_levels=7):
        """quant_levels=7 trains through int4 quantization with a
        straight-through gradient, so int4 bit counts are honest."""
        rng = np.random.default_rng(seed)
        t0 = time.time()
        for _ in range(steps):
            plans = sample_plans(rng, batch, self.L)
            logits, h, cache = self.forward(plans, noise=noise, rng=rng,
                                            quant_levels=quant_levels)
            targets = []
            for s in range(self.L):
                targets += [plans["steps"][:, s, 0], plans["steps"][:, s, 1]]
            targets += [plans["fam"], plans["pri"]]
            dh = np.zeros_like(h)
            g_heads, g_head_b = [], []
            for lg, y, W in zip(logits, targets, self.heads):
                dl = _ce_grad(lg, y)
                g_heads.append(h.T @ dl)
                g_head_b.append(dl.sum(0))
                dh += dl @ W.T
            # backprop through rounds in reverse, accumulating grads
            g_sender = [np.zeros_like(p) for p in self.sender.params()]
            g_trunk = [np.zeros_like(p) for p in self.trunk.params()]
            g_query = [np.zeros_like(p) for p in self.query.params()]
            dq_next = None
            dh_next = np.zeros_like(h)  # grad wrt h_r from round r+1
            for r in reversed(range(self.rounds)):
                s_acts, t_acts, q_acts = cache[r]
                dh_r = dh_next + (dh if r == self.rounds - 1 else 0)
                if dq_next is not None:
                    gq, dh_q = self.query.backward(dq_next, q_acts)
                    g_query = [a + b for a, b in zip(g_query, gq)]
                    dh_r = dh_r + dh_q
                gt, d_trunk_in = self.trunk.backward(dh_r, t_acts)
                g_trunk = [a + b for a, b in zip(g_trunk, gt)]
                dz, dh_next = d_trunk_in[:, :self.dim], d_trunk_in[:, self.dim:]
                gs, d_in = self.sender.backward(dz, s_acts)
                g_sender = [a + b for a, b in zip(g_sender, gs)]
                dq_next = d_in[:, -self.dim:] if r > 0 else None
            self.opt.step(self.params(),
                          g_sender + g_trunk + g_query + g_heads + g_head_b)
        self.train_seconds = round(time.time() - t0, 1)
        return self

    def evaluate(self, n=4000, seed=99, quant_levels=None, noise=0.0):
        rng = np.random.default_rng(seed)
        plans = sample_plans(rng, n, self.L)
        logits, _, _ = self.forward(plans, quant_levels=quant_levels,
                                    noise=noise, rng=rng)
        preds = [lg.argmax(1) for lg in logits]
        step_ok = np.ones(n, bool)
        per_step = []
        for s in range(self.L):
            ok = ((preds[2 * s] == plans["steps"][:, s, 0]) &
                  (preds[2 * s + 1] == plans["steps"][:, s, 1]))
            per_step.append(float(ok.mean()))
            step_ok &= ok
        exact = step_ok & (preds[-2] == plans["fam"]) & \
            (preds[-1] == plans["pri"])
        return {"n": n, "plan_exact_match": float(exact.mean()),
                "plan_exact_correct": int(exact.sum()),
                "all_steps_correct": float(step_ok.mean()),
                "per_step_accuracy": per_step,
                "family_accuracy": float((preds[-2] == plans["fam"]).mean())}
