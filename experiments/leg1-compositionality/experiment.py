"""Leg 1 compositionality: unified numpy framework.
Both lane tasks x both lane setups (swap) + one-factor ablations.
Faithful to lane code where a setup parameter is not the varied factor:
 Lane1B setup L: sender [in,96,96,D] ReLU He, receiver trunk [D,96,96]
   (ReLU then linear), per-attr CE heads + decision CE + cont MSE
   (when task provides them), Adam lr3e-3, channel noise sigma0.03
   unclipped, single self-pair, 4000 steps x batch192 = 768k episodes.
 Gemini setup G: sender [in+D,64,D] tanh Xavier(1/fan) with zero
   prev-z feedback input, receiver [D,64] tanh, per-attr CE only,
   Adam lr5e-3 with grad clip 5, noise sigma0.02 clipped to [-1,1],
   population 4 senders x 4 receivers, 12 trained pairs round-robin,
   1800 steps x batch64 = 115.2k episodes.
Tasks:
 A (Lane1B): sizes 5x8x8x6x4=7680, random 60/40 combo split seed0,
   sender input one-hots + uncertainty/progress U[0,1]^2 (targets),
   decision rule from protocol.py.
 B (Gemini): sizes 6x4x4=96, structured holdout (a+b)%4==3 (72/24),
   sender input one-hots + 4 nuisance N(0,0.15) context (not targets).
Metrics per run: seen/unseen exact (clean + int8 unseen), per-factor
unseen acc, decision acc (head if present, else derived from decoded
attrs; B derived rule: d=(family==5)+2*(a==b)), null/shuffle unseen
exact, topographic Spearman (Hamming vs Euclid, unseen), per-factor
linear probe acc + mean best-dim eta2 (unseen, first sender).
Eval denominators: total 2400 episodes per condition (single pair
2400; population 12 pairs x 200), fresh cont/ctx, eval seed fixed.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import itertools, json, math, sys, time
import numpy as np
from multiprocessing import Pool

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "results")
os.makedirs(OUT, exist_ok=True)

# ---------------- tasks ----------------
def make_task(name, split=None, cont_mode=None, sizes=None):
    if name == "A":
        sizes = sizes or [5, 8, 8, 6, 4]
        split = split or "random60"
        cont_mode = cont_mode or "target2"
    else:
        sizes = sizes or [6, 4, 4]
        split = split or "structured"
        cont_mode = cont_mode or "nuisance4"
    combos = np.array(list(itertools.product(*[range(k) for k in sizes])), dtype=int)
    if split == "random60":
        rng = np.random.default_rng(0); idx = rng.permutation(len(combos))
        cut = int(0.6 * len(combos)); tr, he = combos[idx[:cut]], combos[idx[cut:]]
    elif split == "random75":
        rng = np.random.default_rng(123); idx = rng.permutation(len(combos))
        cut = int(0.75 * len(combos)); tr, he = combos[idx[:cut]], combos[idx[cut:]]
    elif split == "structured":  # (attr1+attr2)%4==3 held out (Gemini rule; A: tool/object)
        m = np.array([(c[1] + c[2]) % 4 == 3 for c in combos])
        tr, he = combos[~m], combos[m]
    else:
        raise ValueError(split)
    return dict(name=name, sizes=sizes, split=split, cont_mode=cont_mode,
                train=tr, unseen=he)

def sample(task, rng, combos, n):
    attrs = combos[rng.integers(0, len(combos), n)]
    if task["cont_mode"] == "target2":
        cont = rng.random((n, 2)).astype(np.float32)
    elif task["cont_mode"] == "nuisance4":
        cont = rng.normal(0, 0.15, (n, 4)).astype(np.float32)
    else:
        cont = np.zeros((n, 0), np.float32)
    return attrs, cont

def sender_input(task, attrs, cont):
    n = len(attrs); parts = []
    for j, k in enumerate(task["sizes"]):
        oh = np.zeros((n, k), np.float32); oh[np.arange(n), attrs[:, j]] = 1.0
        parts.append(oh)
    if cont.shape[1]:
        parts.append(cont)
    return np.concatenate(parts, 1)

def decision_A(attrs, unc):
    d = np.zeros(len(attrs), dtype=int)
    d[(attrs[:, -1] == 0) & (unc > 0.5)] = 3
    d[attrs[:, 0] == 4] = 2
    d[(attrs[:, 3] == 5) | (unc > 0.8)] = 1
    return d

def decision_derived(task, attrs, cont):
    if task["name"] == "A":
        unc = cont[:, 0] if cont.shape[1] >= 1 else np.zeros(len(attrs))
        return decision_A(attrs, unc)
    return (attrs[:, 0] == 5).astype(int) + 2 * (attrs[:, 1] == attrs[:, 2]).astype(int)

# ---------------- nets ----------------
class MLP:
    def __init__(self, sizes, rng, act, init, out_act=None, last_act=None):
        scale = (lambda a: math.sqrt(2.0 / a)) if init == "he" else (lambda a: math.sqrt(1.0 / a))
        self.W = [(rng.standard_normal((a, b)) * scale(a)).astype(np.float32)
                  for a, b in zip(sizes, sizes[1:])]
        self.b = [np.zeros(b, np.float32) for b in sizes[1:]]
        self.act, self.out_act, self.last_act = act, out_act, last_act
    def params(self):
        return [p for pair in zip(self.W, self.b) for p in pair]
    def _f(self, h, kind):
        if kind == "tanh": return np.tanh(h)
        if kind == "relu": return np.maximum(h, 0)
        return h
    def _kind(self, i):
        last = i == len(self.W) - 1
        if last and self.out_act: return self.out_act
        if last and self.last_act is not None: return self.last_act
        if last: return "linear"
        return self.act
    def forward(self, x):
        acts = [x]; h = x
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            h = self._f(h @ W + b, self._kind(i)); acts.append(h)
        self._acts = acts
        return h
    def backward(self, dout, acts):
        gW = [None] * len(self.W); gb = [None] * len(self.b); dh = dout
        for i in reversed(range(len(self.W))):
            kind = self._kind(i)
            if kind == "tanh": dh = dh * (1 - acts[i + 1] ** 2)
            elif kind == "relu": dh = dh * (acts[i + 1] > 0)
            gW[i] = acts[i].T @ dh; gb[i] = dh.sum(0); dh = dh @ self.W[i].T
        return [g for pair in zip(gW, gb) for g in pair], dh

class Adam:
    def __init__(self, params, lr, clip=None):
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0; self.lr = lr; self.clip = clip
    def step(self, params, grads):
        self.t += 1
        for i in range(len(params)):
            g = np.clip(grads[i], -self.clip, self.clip) if self.clip else grads[i]
            self.m[i] = 0.9 * self.m[i] + 0.1 * g
            self.v[i] = 0.999 * self.v[i] + 0.001 * g ** 2
            params[i] -= self.lr * (self.m[i] / (1 - 0.9 ** self.t)) / (
                np.sqrt(self.v[i] / (1 - 0.999 ** self.t)) + 1e-8)

def ce_grad(logits, y):
    p = np.exp(logits - logits.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    dl = p.copy(); dl[np.arange(len(y)), y] -= 1
    return dl / len(y)

class Agent:
    """Sender+receiver pair of nets (population uses separate lists)."""
    def __init__(self, task, cfg, rng):
        dim = cfg["dim"]; self.dim = dim
        in_dim = sum(task["sizes"]) + (2 if task["cont_mode"] == "target2"
                                       else 4 if task["cont_mode"] == "nuisance4" else 0)
        self.feedback = cfg["feedback_input"]
        s_in = in_dim + (dim if self.feedback else 0)
        self.sender = MLP([s_in] + cfg["sender_hidden"] + [dim], rng,
                          cfg["act"], cfg["init"], out_act="tanh")
        self.trunk = MLP([dim] + cfg["trunk_hidden"], rng, cfg["act"], cfg["init"],
                         last_act=cfg["trunk_last_act"])
        h = cfg["trunk_hidden"][-1]
        scale = math.sqrt(2.0 / h) if cfg["init"] == "he" else math.sqrt(1.0 / h)
        self.head_sizes = list(task["sizes"])
        self.use_decision = cfg["objective"] == "full" and task["name"] == "A"
        self.use_cont = cfg["objective"] == "full" and task["cont_mode"] == "target2"
        if self.use_decision: self.head_sizes = self.head_sizes + [4]
        self.heads = [(rng.standard_normal((h, k)) * scale).astype(np.float32)
                      for k in self.head_sizes]
        self.head_b = [np.zeros(k, np.float32) for k in self.head_sizes]
        self.cont_head = (rng.standard_normal((h, 2)) * scale).astype(np.float32) if self.use_cont else None
        self.cont_b = np.zeros(2, np.float32) if self.use_cont else None
        self.s_opt = Adam(self.sender.params(), cfg["lr"], cfg["grad_clip"])
        self.r_opt = Adam(self.receiver_params(), cfg["lr"], cfg["grad_clip"])
    def receiver_params(self):
        p = self.trunk.params() + self.heads + self.head_b
        if self.use_cont: p = p + [self.cont_head, self.cont_b]
        return p
    def message(self, task, attrs, cont):
        x = sender_input(task, attrs, cont)
        if self.feedback:
            x = np.concatenate([x, np.zeros((len(x), self.dim), np.float32)], 1)
        return self.sender.forward(x)
    def receive(self, z):
        h = self.trunk.forward(z)
        logits = [h @ W + b for W, b in zip(self.heads, self.head_b)]
        cont = 1 / (1 + np.exp(-(h @ self.cont_head + self.cont_b))) if self.use_cont else None
        return logits, cont, h

SETUP_L = dict(dim=8, sender_hidden=[96, 96], trunk_hidden=[96, 96], act="relu",
               init="he", trunk_last_act="linear", feedback_input=False,
               objective="full", lr=3e-3, noise=0.03, clip_z=False,
               grad_clip=None, population="single", steps=4000, batch=192)
SETUP_G = dict(dim=8, sender_hidden=[64], trunk_hidden=[64], act="tanh",
               init="xavier", trunk_last_act="tanh", feedback_input=True,
               objective="attrs", lr=5e-3, noise=0.02, clip_z=True,
               grad_clip=5.0, population="pop4x4", steps=1800, batch=64)
ARCH_L = dict(sender_hidden=[96, 96], trunk_hidden=[96, 96], act="relu",
              init="he", trunk_last_act="linear")
ARCH_G = dict(sender_hidden=[64], trunk_hidden=[64], act="tanh",
              init="xavier", trunk_last_act="tanh")

def train(task, cfg, seed, checkpoints=()):
    rng = np.random.default_rng(1000 + seed)
    noise_rng = np.random.default_rng(12345 + seed)
    if cfg["population"] == "pop4x4":
        senders = [Agent(task, cfg, rng) for _ in range(4)]
        receivers = [Agent(task, cfg, rng) for _ in range(4)]
        pairs = [(i, j) for i in range(4) for j in range(4) if i + j != 3]
    else:
        a = Agent(task, cfg, rng); senders = receivers = [a]; pairs = [(0, 0)]
    ckpt = {}
    for step in range(1, cfg["steps"] + 1):
        si, rj = pairs[(step - 1) % len(pairs)] if cfg["population"] == "pop4x4" else (0, 0)
        S, R = senders[si], receivers[rj]
        attrs, cont = sample(task, rng, task["train"], cfg["batch"])
        z = S.message(task, attrs, cont); s_acts = S.sender._acts
        z_in = z + noise_rng.standard_normal(z.shape).astype(np.float32) * cfg["noise"] if cfg["noise"] else z
        if cfg["clip_z"]: z_in = np.clip(z_in, -1, 1)
        logits, cont_pred, h = R.receive(z_in); t_acts = R.trunk._acts
        targets = [attrs[:, j] for j in range(len(task["sizes"]))]
        if R.use_decision: targets.append(decision_A(attrs, cont[:, 0]))
        dh = np.zeros_like(h); g_heads = []; g_hb = []
        for j, y in enumerate(targets):
            dl = ce_grad(logits[j], y)
            g_heads.append(h.T @ dl); g_hb.append(dl.sum(0)); dh += dl @ R.heads[j].T
        g_cont = g_cont_b = None
        if R.use_cont:
            dcont = 4.0 * (cont_pred - cont) / len(attrs)
            draw = dcont * cont_pred * (1 - cont_pred)
            g_cont = h.T @ draw; g_cont_b = draw.sum(0); dh += draw @ R.cont_head.T
        g_trunk, dz = R.trunk.backward(dh, t_acts)
        r_grads = g_trunk + g_heads + g_hb + ([g_cont, g_cont_b] if R.use_cont else [])
        R.r_opt.step(R.receiver_params(), r_grads)
        g_sender, _ = S.sender.backward(dz, s_acts)
        S.s_opt.step(S.sender.params(), g_sender)
        if step in checkpoints:
            ev = evaluate(task, [senders[0]], [receivers[0] if cfg["population"] != "pop4x4" else receivers[1]],
                          [(0, 0)], n_total=1000, seed=777)
            ckpt[str(step)] = {"unseen_exact": ev["unseen"]["exact"],
                               "seen_exact": ev["seen"]["exact"], "n": 1000}
    return senders, receivers, pairs, ckpt

def _eval_condition(task, senders, receivers, pairs, combos, n_total, seed, channel="clean"):
    rng = np.random.default_rng(seed)
    n_per = n_total // len(pairs)
    tot = dict(exact=0, dec=0, dec_head=0, n=0)
    per_factor = np.zeros(len(task["sizes"]), dtype=int)
    for si, rj in pairs:
        S, R = senders[si], receivers[rj]
        attrs, cont = sample(task, rng, combos, n_per)
        z = S.message(task, attrs, cont)
        if channel == "null": z = np.zeros_like(z)
        elif channel == "shuffle": z = z[rng.permutation(n_per)]
        elif channel == "int8": z = np.round(np.clip(z, -1, 1) * 127) / 127
        logits, _, _ = R.receive(z)
        na = len(task["sizes"])
        pred = np.stack([logits[j].argmax(1) for j in range(na)], 1)
        tot["exact"] += int((pred == attrs).all(1).sum())
        per_factor += (pred == attrs).sum(0)
        tot["dec"] += int((decision_derived(task, pred, cont) ==
                            decision_derived(task, attrs, cont)).sum())
        if R.use_decision:
            tot["dec_head"] += int((logits[na].argmax(1) ==
                                     decision_A(attrs, cont[:, 0])).sum())
        tot["n"] += n_per
    out = {"exact_correct": tot["exact"], "n": tot["n"],
           "exact": tot["exact"] / tot["n"],
           "decision_derived_correct": tot["dec"],
           "decision_derived": tot["dec"] / tot["n"],
           "per_factor_acc": [float(x / tot["n"]) for x in per_factor]}
    if receivers[0].use_decision:
        out["decision_head_correct"] = tot["dec_head"]
        out["decision_head"] = tot["dec_head"] / tot["n"]
    return out

def evaluate(task, senders, receivers, pairs, n_total=2400, seed=99):
    return {
        "seen": _eval_condition(task, senders, receivers, pairs, task["train"], n_total, seed),
        "unseen": _eval_condition(task, senders, receivers, pairs, task["unseen"], n_total, seed + 1),
        "unseen_int8": _eval_condition(task, senders, receivers, pairs, task["unseen"], n_total, seed + 1, "int8"),
        "unseen_null": _eval_condition(task, senders, receivers, pairs, task["unseen"], n_total, seed + 1, "null"),
        "unseen_shuffle": _eval_condition(task, senders, receivers, pairs, task["unseen"], n_total, seed + 1, "shuffle"),
    }

def diagnostics(task, sender):
    rng = np.random.default_rng(4242)
    attrs, cont = sample(task, rng, task["unseen"], 4000)
    z = sender.message(task, attrs, cont)
    # linear probes (ridge, half/half) + eta2
    half = 2000
    X = np.concatenate([z, np.ones((len(z), 1), np.float32)], 1)
    probes = []
    for j, k in enumerate(task["sizes"]):
        Y = np.eye(k)[attrs[:half, j]]
        W = np.linalg.solve(X[:half].T @ X[:half] + np.eye(X.shape[1]), X[:half].T @ Y)
        probes.append(float(((X[half:] @ W).argmax(1) == attrs[half:, j]).mean()))
    eta_best = []
    for j, k in enumerate(task["sizes"]):
        best = 0.0
        for d in range(z.shape[1]):
            tot = z[:, d].var()
            if tot <= 0: continue
            between = sum((attrs[:, j] == v).mean() *
                          (z[attrs[:, j] == v, d].mean() - z[:, d].mean()) ** 2
                          for v in range(k))
            best = max(best, between / tot)
        eta_best.append(float(best))
    # topographic similarity Spearman
    a2, c2 = sample(task, rng, task["unseen"], 800)
    z2 = sender.message(task, a2, c2)
    i, j = rng.integers(0, 800, 20000), rng.integers(0, 800, 20000)
    keep = i != j; i, j = i[keep], j[keep]
    meaning = (a2[i] != a2[j]).sum(1).astype(float)
    msg = np.linalg.norm(z2[i] - z2[j], axis=1)
    def rank(x):
        o = np.argsort(x); r = np.empty(len(x), float); r[o] = np.arange(len(x)); return r
    rho = float(np.corrcoef(rank(meaning), rank(msg))[0, 1])
    return {"probe_acc_per_factor": probes, "probe_acc_mean": float(np.mean(probes)),
            "eta2_best_dim_per_factor": eta_best, "eta2_best_mean": float(np.mean(eta_best)),
            "topo_spearman": rho, "topo_pairs": int(len(i)), "probe_n_test": 2000}

# ---------------- cells ----------------
def cell(name, task_name, setup, task_kw=None, cfg_kw=None, checkpoints=()):
    cfg = dict(SETUP_L if setup == "L" else SETUP_G)
    if cfg_kw: cfg.update(cfg_kw)
    return dict(name=name, task=task_name, setup=setup, task_kw=task_kw or {},
                cfg=cfg, checkpoints=list(checkpoints))

CELLS = [
    cell("A_L", "A", "L", checkpoints=[300, 600, 1200, 2400, 4000]),
    cell("B_G", "B", "G", checkpoints=[225, 450, 900, 1800]),
    cell("B_L", "B", "L"),
    cell("A_G", "A", "G"),
    # one-factor from B_G toward L / removals
    cell("B_G_budget768k", "B", "G", cfg_kw=dict(steps=12000),
         checkpoints=[1800, 3600, 7200, 12000]),
    cell("B_G_archL", "B", "G", cfg_kw=dict(ARCH_L)),
    cell("B_G_single", "B", "G", cfg_kw=dict(population="single")),
    cell("B_G_no_nuisance", "B", "G", task_kw=dict(cont_mode="none")),
    cell("B_G_cont_target", "B", "G", task_kw=dict(cont_mode="target2"),
         cfg_kw=dict(objective="full")),
    cell("B_G_random_split", "B", "G", task_kw=dict(split="random75")),
    cell("B_G_lr_noise_L", "B", "G", cfg_kw=dict(lr=3e-3, noise=0.03,
         clip_z=False, grad_clip=None, feedback_input=False)),
    cell("B_G_dim3", "B", "G", cfg_kw=dict(dim=3)),
    cell("B_G_dim16", "B", "G", cfg_kw=dict(dim=16)),
    cell("B_G_bigspace_6x8x8", "B", "G", task_kw=dict(sizes=[6, 8, 8])),
    cell("B_G_hugespace_6x16x16", "B", "G", task_kw=dict(sizes=[6, 16, 16])),
    # one-factor from A_L toward G / removals
    cell("A_L_budget115k", "A", "L", cfg_kw=dict(steps=600)),
    cell("A_L_archG", "A", "L", cfg_kw=dict(ARCH_G)),
    cell("A_L_attrs_only", "A", "L", cfg_kw=dict(objective="attrs")),
    cell("A_L_no_cont", "A", "L", task_kw=dict(cont_mode="none"),
         cfg_kw=dict(objective="attrs")),
    cell("A_L_structured_pair", "A", "L", task_kw=dict(split="structured")),
    cell("A_L_random75", "A", "L", task_kw=dict(split="random75")),
    cell("A_L_pop4x4", "A", "L", cfg_kw=dict(population="pop4x4", steps=12000, batch=64)),
    cell("A_L_dim4", "A", "L", cfg_kw=dict(dim=4)),
    cell("A_L_dim16", "A", "L", cfg_kw=dict(dim=16)),
    cell("A_G_fullobj", "A", "G", cfg_kw=dict(objective="full")),
]

def run_one(args):
    c, seed = args
    path = os.path.join(OUT, f"{c['name']}_seed{seed}.json")
    if os.path.exists(path):
        return f"skip {c['name']} seed{seed}"
    t0 = time.time()
    task = make_task(c["task"], **c["task_kw"])
    senders, receivers, pairs, ckpt = train(task, c["cfg"], seed, c["checkpoints"])
    ev = evaluate(task, senders, receivers, pairs)
    diag = diagnostics(task, senders[0])
    res = dict(cell=c["name"], task=c["task"], setup=c["setup"], seed=seed,
               task_kw=c["task_kw"], cfg={k: v for k, v in c["cfg"].items()},
               sizes=task["sizes"], split=task["split"], cont_mode=task["cont_mode"],
               train_combos=int(len(task["train"])), unseen_combos=int(len(task["unseen"])),
               episodes=int(c["cfg"]["steps"] * c["cfg"]["batch"]),
               eval=ev, diagnostics=diag, checkpoints=ckpt,
               wall_s=round(time.time() - t0, 1))
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
    return (f"{c['name']} seed{seed}: unseen {ev['unseen']['exact']:.3f} "
            f"seen {ev['seen']['exact']:.3f} probe {diag['probe_acc_mean']:.3f} "
            f"topo {diag['topo_spearman']:.3f} ({res['wall_s']}s)")

if __name__ == "__main__":
    seeds = [0, 1, 2]
    names = sys.argv[1:] or None
    jobs = [(c, s) for c in CELLS if names is None or c["name"] in names for s in seeds]
    print(f"{len(jobs)} jobs", flush=True)
    with Pool(4) as pool:
        for msg in pool.imap_unordered(run_one, jobs):
            print(msg, flush=True)
    print("DONE", flush=True)
