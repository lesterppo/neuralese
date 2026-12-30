"""Learned components (numpy only, manual backprop + Adam). MEASURED parts.

1. baseline_referential: numpy reimplementation of the v1 referential
   game (control/diagnostic only). Why not torch: torch CPU wheel is
   ~200MB+ with deps and this VM is RAM-tight; the game is small enough
   for exact manual backprop. Deviations from referential_game.py,
   stated plainly: sender is an MLP over char-trigram hash features
   (128D) instead of a CNN over raw text; receiver keeps the original
   char-bigram hash candidate embeddings (64D); training is direct
   cross-entropy through the continuous 8D channel instead of
   actor-critic REINFORCE (the channel is differentiable, so REINFORCE
   is unnecessary). Same task, same 24 function templates, same
   4 candidates, same null-channel control. This reproduces the
   phenomenon, not the exact original optimizer/architecture.
   Caveat inherited from v1: only 24 templates, so the game is
   effectively 24-way identification; 8D is far above the ~5 bits
   needed. Accuracy here does NOT show open-ended language emergence.

2. compositional_mlp: slot embeddings summed into a 32D continuous
   vector, MLP multi-head decoder trained on a subset of slot
   combinations, tested on held-out unseen combinations. Embeddings
   are fixed random; the decoder is learned. This is the learned
   compositional-generalization measurement (vs the rule codec, which
   generalizes by construction and proves nothing about learning).

3. Residual codebook: 64 concept vectors in 16D (constructed random
   unit vectors). Noise robustness = nearest-neighbour decode under
   Gaussian noise. Cross-arch = nearest-centroid (linear) vs trained
   MLP classifier decoding the same codebook; agreement measured.
   Candidate scaling = residual-only and discrete-token decode at
   4/8/16/32 candidates with shuffle/null controls.
"""
from __future__ import annotations
import itertools, time, zlib
import numpy as np

TEMPLATES = ["merge_dicts", "filter_positive", "flatten", "group_by",
             "normalize", "tokenize", "camel_case", "snake_case",
             "truncate", "read_json", "write_csv", "list_ext",
             "safe_remove", "cache_get", "binsearch", "merge_sorted",
             "topk", "dedupe", "chunk", "freq_count", "shuffle_list",
             "pick_random", "zip_with", "first_match"]


def _text_of(name, variant):
    return [f'def {name}(a, b):\n    """{name}"""\n    return a',
            f"def {name}(a):\n    #{name}\n    return a",
            f"def {name}(b, a):\n    return b"][variant]


def _hash_emb(text, dim, n):
    v = np.zeros(dim, dtype=np.float32)
    for i in range(len(text) - n + 1):
        v[zlib.crc32(text[i:i + n].encode()) % dim] += 1
    return v / (np.linalg.norm(v) + 1e-8)


def _adam(params, grads, m, v, step, lr=3e-3):
    for i in range(len(params)):
        m[i] = 0.9 * m[i] + 0.1 * grads[i]
        v[i] = 0.999 * v[i] + 0.001 * grads[i] ** 2
        params[i] -= lr * (m[i] / (1 - 0.9 ** step)) / \
            (np.sqrt(v[i] / (1 - 0.999 ** step)) + 1e-8)


def baseline_referential(steps=3000, seed=0, eval_games=1984):
    rng = np.random.default_rng(seed)
    S = np.stack([_hash_emb(_text_of(t, v), 128, 3)
                  for t in TEMPLATES for v in range(3)])
    R = np.stack([_hash_emb(_text_of(t, v), 64, 2)
                  for t in TEMPLATES for v in range(3)])

    def init(*s):
        return (rng.standard_normal(s) * np.sqrt(2 / s[0])).astype(np.float32)
    W1, b1, W2, b2 = init(128, 128), np.zeros(128, np.float32), \
        init(128, 8), np.zeros(8, np.float32)
    W3, b3, W4, b4 = init(72, 128), np.zeros(128, np.float32), \
        init(128, 1), np.zeros(1, np.float32)
    params = [W1, b1, W2, b2, W3, b3, W4, b4]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t0 = time.time()
    for step in range(1, steps + 1):
        B, N = 64, 4
        tidx = rng.integers(0, 72, B)
        cand = np.stack([rng.choice(72, N, replace=False) for _ in range(B)])
        pos = rng.integers(0, N, B)
        for i in range(B):
            cand[i, pos[i]] = tidx[i]
        x = S[tidx]
        h1 = np.maximum(x @ W1 + b1, 0)
        zraw = h1 @ W2 + b2
        znorm = np.linalg.norm(zraw, axis=1, keepdims=True) + 1e-8
        z = zraw / znorm * np.sqrt(8)
        inp = np.concatenate([R[cand], np.repeat(z[:, None, :], N, 1)],
                             2).reshape(B * N, 72)
        h3 = np.maximum(inp @ W3 + b3, 0)
        logits = (h3 @ W4 + b4).reshape(B, N)
        p = np.exp(logits - logits.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        dlog = p.copy(); dlog[np.arange(B), pos] -= 1; dlog /= B
        gW4 = h3.T @ dlog.reshape(-1, 1)
        gb4 = np.array([dlog.sum()], dtype=np.float32)
        dh3 = (dlog.reshape(-1, 1) @ W4.T) * (h3 > 0)
        gW3, gb3 = inp.T @ dh3, dh3.sum(0)
        dz = (dh3 @ W3.T)[:, 64:].reshape(B, N, 8).sum(1)
        zn = z / np.sqrt(8)
        dz = (dz - np.sum(dz * zn, 1, keepdims=True) * zn) / znorm * np.sqrt(8)
        gW2, gb2 = h1.T @ dz, dz.sum(0)
        dh1 = (dz @ W2.T) * (h1 > 0)
        _adam(params, [x.T @ dh1, dh1.sum(0), gW2, gb2, gW3, gb3, gW4, gb4],
              m, v, step)

    def evaluate(null=False, seed=1):
        r = np.random.default_rng(seed); correct = 0
        batches = eval_games // 64
        for _ in range(batches):
            B, N = 64, 4
            tidx = r.integers(0, 72, B)
            cand = np.stack([r.choice(72, N, replace=False)
                             for _ in range(B)])
            pos = r.integers(0, N, B)
            for i in range(B):
                cand[i, pos[i]] = tidx[i]
            h1 = np.maximum(S[tidx] @ W1 + b1, 0)
            z = h1 @ W2 + b2
            z = z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-8) \
                * np.sqrt(8)
            if null:
                z = r.standard_normal((B, 8)).astype(np.float32) * 0.5
            inp = np.concatenate([R[cand], np.repeat(z[:, None, :], N, 1)],
                                 2).reshape(B * N, 72)
            logits = (np.maximum(inp @ W3 + b3, 0) @ W4 + b4).reshape(B, N)
            correct += int((logits.argmax(1) == pos).sum())
        return correct, batches * 64

    c, n = evaluate(); cn, _ = evaluate(null=True)
    return {"accuracy": c / n, "correct": c, "n": n,
            "null_accuracy": cn / n, "null_correct": cn,
            "chance": 0.25, "latent_dim": 8, "candidates": 4,
            "train_steps": steps, "train_seconds": round(time.time() - t0, 1),
            "note": "numpy MLP reimplementation; see module docstring"}


def compositional_mlp(steps=4000, seed=2):
    sizes = (6, 8, 8, 6)  # act, tool, object, constraint
    combos = list(itertools.product(*[range(k) for k in sizes]))
    r = np.random.default_rng(seed); r.shuffle(combos)
    train, test = combos[:1600], combos[1600:2100]
    D = 32
    embs = [r.standard_normal((k, D)).astype(np.float32) * 0.7
            for k in sizes]

    def feats(cs):
        return np.stack([sum(embs[j][c[j]] for j in range(4))
                         for c in cs]).astype(np.float32)
    Xtr, Xte, Ytr, Yte = feats(train), feats(test), \
        np.array(train), np.array(test)
    H = 128

    def init(*s):
        return (r.standard_normal(s) * np.sqrt(2 / s[0])).astype(np.float32)
    A1, ab1 = init(D, H), np.zeros(H, np.float32)
    heads = [(init(H, k), np.zeros(k, np.float32)) for k in sizes]
    params = [A1, ab1] + [x for h in heads for x in h]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    for step in range(1, steps + 1):
        idx = r.integers(0, len(train), 128)
        x, y = Xtr[idx], Ytr[idx]
        h = np.maximum(x @ A1 + ab1, 0)
        dh = np.zeros_like(h); grads = [None] * len(params)
        for j, (Wh, bh) in enumerate(heads):
            lg = h @ Wh + bh
            p = np.exp(lg - lg.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
            dl = p.copy(); dl[np.arange(len(idx)), y[:, j]] -= 1
            dl /= len(idx)
            grads[2 + 2 * j] = h.T @ dl; grads[3 + 2 * j] = dl.sum(0)
            dh += dl @ Wh.T
        dh *= (h > 0); grads[0] = x.T @ dh; grads[1] = dh.sum(0)
        _adam(params, grads, m, v, step)
    h = np.maximum(Xte @ A1 + ab1, 0)
    preds = np.stack([(h @ Wh + bh).argmax(1) for Wh, bh in heads], 1)
    return {"slot_accuracy": float((preds == Yte).mean()),
            "exact_match": float((preds == Yte).all(1).mean()),
            "slots_correct": int((preds == Yte).sum()),
            "slots_total": int(Yte.size), "test_combos": len(test),
            "train_combos": len(train),
            "note": "learned MLP decoder, fixed random slot embeddings, "
                    "held-out unseen combinations"}


def residual_codebook(n_concepts=64, dim=16, seed=3):
    r = np.random.default_rng(seed)
    C = r.standard_normal((n_concepts, dim)).astype(np.float32)
    C /= np.linalg.norm(C, axis=1, keepdims=True)
    return C


def noise_robustness(sigmas=(0.0, 0.05, 0.1, 0.2, 0.3), n=4000, seed=4):
    C = residual_codebook()
    r = np.random.default_rng(seed)
    targets = r.integers(0, len(C), n)
    out = {}
    for s in sigmas:
        noisy = C[targets] + r.standard_normal((n, C.shape[1])) \
            .astype(np.float32) * s
        pred = (noisy @ C.T).argmax(1)
        out[str(s)] = {"accuracy": float((pred == targets).mean()),
                       "correct": int((pred == targets).sum()), "n": n}
    return out


def candidate_scaling(ns=(4, 8, 16, 32), games=2000, seed=5):
    """Residual-only NN decode + null (shuffled residual) per N.
    Discrete-token decode is exact by construction and reported in
    benchmarks, not here, to avoid dressing a lookup as learning."""
    C = residual_codebook()
    r = np.random.default_rng(seed)
    out = {}
    for N in ns:
        correct = null_correct = 0
        for _ in range(games):
            cand = r.choice(len(C), N, replace=False)
            pos = int(r.integers(0, N))
            target = cand[pos]
            z = C[target] + r.standard_normal(C.shape[1]).astype(np.float32) * 0.1
            if cand[int((C[cand] @ z).argmax())] == target:
                correct += 1
            z_null = r.standard_normal(C.shape[1]).astype(np.float32)
            if cand[int((C[cand] @ z_null).argmax())] == target:
                null_correct += 1
        out[str(N)] = {"accuracy": correct / games, "correct": correct,
                       "null_accuracy": null_correct / games,
                       "null_correct": null_correct, "n": games,
                       "chance": 1 / N, "noise_sigma": 0.1}
    return out


def cross_arch(n_train_steps=2500, n_test=4000, seed=6):
    """Same codebook, two decoders: linear nearest-centroid vs MLP."""
    C = residual_codebook()
    r = np.random.default_rng(seed)
    D, K, H = C.shape[1], len(C), 128

    def init(*s):
        return (r.standard_normal(s) * np.sqrt(2 / s[0])).astype(np.float32)
    W1, b1, W2, b2 = init(D, H), np.zeros(H, np.float32), \
        init(H, K), np.zeros(K, np.float32)
    params = [W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    for step in range(1, n_train_steps + 1):
        y = r.integers(0, K, 128)
        x = C[y] + r.standard_normal((128, D)).astype(np.float32) * 0.1
        h = np.maximum(x @ W1 + b1, 0)
        lg = h @ W2 + b2
        p = np.exp(lg - lg.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        dl = p.copy(); dl[np.arange(128), y] -= 1; dl /= 128
        dh = (dl @ W2.T) * (h > 0)
        _adam(params, [x.T @ dh, dh.sum(0), h.T @ dl, dl.sum(0)], m, v, step)
    y = r.integers(0, K, n_test)
    x = C[y] + r.standard_normal((n_test, D)).astype(np.float32) * 0.1
    pred_linear = (x @ C.T).argmax(1)
    pred_mlp = (np.maximum(x @ W1 + b1, 0) @ W2 + b2).argmax(1)
    return {"agreement": float((pred_linear == pred_mlp).mean()),
            "agree": int((pred_linear == pred_mlp).sum()), "n": n_test,
            "linear_accuracy": float((pred_linear == y).mean()),
            "mlp_accuracy": float((pred_mlp == y).mean()),
            "noise_sigma": 0.1,
            "archs": ["nearest-centroid (linear)", "numpy MLP 16-128-64"]}
