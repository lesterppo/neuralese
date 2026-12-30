"""Leg 1 independent replication experiment (pure NumPy, hand backprop, Adam).

Spec:
- Combos: (family=6, slot_a=4, slot_b=4) = 96 combos in lexicographic order.
- Sender input (26-dim): one-hot family(6) + one-hot a(4) + one-hot b(4)
  + 4 nuisance context features N(0, 0.15) + 8 zeros (feedback slot).
- Sender MLP: 26 -> 64 (tanh) -> 8 (tanh) message z.
- Receiver MLP: 8 -> 64 (tanh) -> 3 linear heads (6, 4, 4).
- Loss: sum of per-factor cross-entropies (mean over batch).
- Init: N(0, 1) * sqrt(1 / fan_in), biases zero.
- Adam: lr=5e-3, beta1=0.9, beta2=0.999, eps=1e-8; grads clipped elementwise to [-5, 5].
- Training channel: z + N(0, 0.02), clipped to [-1, 1].
- Population: 4 senders x 4 receivers (separate nets).
  Trained pairs: all (i, j) with i + j != 3 (12 pairs), round-robin 1 pair/step.
- Training: 1800 steps x batch 64, uniform combo sampling with replacement,
  fresh nuisance context per episode.
- Split conditions:
    S (structured): train = (a + b) % 4 != 3 (72), unseen = (a + b) % 4 == 3 (24).
    R (random): perm = np.random.default_rng(123).permutation(96);
                train = perm[:72], unseen = perm[72:].
- Seeds: 0, 1, 2 for each condition.
- Evaluation: 12 trained pairs x 200 episodes = 2400 episodes per metric,
  fresh nuisance context. Clean float z for seen & unseen exact + per-factor unseen;
  also unseen exact with int8-quantized z, null (z=0), and shuffle (z permuted in batch).
"""

from __future__ import annotations

import json
import pathlib
import numpy as np


N_FAMILY = 6
N_A = 4
N_B = 4
N_NUISANCE = 4
N_FEEDBACK = 8
MSG_DIM = 8
INPUT_DIM = N_FAMILY + N_A + N_B + N_NUISANCE + N_FEEDBACK  # 26
HIDDEN_DIM = 64

POP_SIZE = 4
N_STEPS = 1800
BATCH_SIZE = 64
LR = 5e-3
BETA1 = 0.9
BETA2 = 0.999
ADAM_EPS = 1e-8
GRAD_CLIP = 5.0
NUISANCE_STD = 0.15
CHANNEL_NOISE_STD = 0.02

EVAL_EPISODES_PER_PAIR = 200
SEEDS = (0, 1, 2)
RANDOM_SPLIT_SEED = 123


def build_all_combos() -> np.ndarray:
    """All 96 (family, a, b) combos in lexicographic order."""
    combos = [
        (f, a, b)
        for f in range(N_FAMILY)
        for a in range(N_A)
        for b in range(N_B)
    ]
    return np.array(combos, dtype=np.int64)


def get_split(condition: str) -> tuple[np.ndarray, np.ndarray]:
    all_combos = build_all_combos()
    if condition == "S":
        mask = (all_combos[:, 1] + all_combos[:, 2]) % 4 != 3
        train_combos = all_combos[mask]
        unseen_combos = all_combos[~mask]
    elif condition == "R":
        idx = np.random.default_rng(RANDOM_SPLIT_SEED).permutation(len(all_combos))
        train_combos = all_combos[idx[:72]]
        unseen_combos = all_combos[idx[72:]]
    else:
        raise ValueError(f"Unknown condition: {condition}")
    assert len(train_combos) == 72 and len(unseen_combos) == 24
    return train_combos, unseen_combos


def get_trained_pairs() -> list[tuple[int, int]]:
    pairs = [
        (i, j)
        for i in range(POP_SIZE)
        for j in range(POP_SIZE)
        if i + j != 3
    ]
    assert len(pairs) == 12
    return pairs


def make_inputs(combos: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Encode a batch of (family, a, b) combos into 26-dim sender inputs."""
    bsz = combos.shape[0]
    x = np.zeros((bsz, INPUT_DIM), dtype=np.float64)
    idx = np.arange(bsz)
    x[idx, combos[:, 0]] = 1.0
    x[idx, N_FAMILY + combos[:, 1]] = 1.0
    x[idx, N_FAMILY + N_A + combos[:, 2]] = 1.0
    x[:, 14:18] = rng.normal(0.0, NUISANCE_STD, size=(bsz, N_NUISANCE))
    # Feedback slot x[:, 18:26] remains zeros.
    return x


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def cross_entropy_and_grad(
    logits: np.ndarray, targets: np.ndarray
) -> tuple[float, np.ndarray]:
    bsz = logits.shape[0]
    probs = softmax(logits)
    idx = np.arange(bsz)
    loss = float(-np.mean(np.log(probs[idx, targets] + 1e-12)))
    grad = probs.copy()
    grad[idx, targets] -= 1.0
    grad /= bsz
    return loss, grad


class AdamState:
    def __init__(self, params: dict[str, np.ndarray], lr: float = LR) -> None:
        self.lr = lr
        self.beta1 = BETA1
        self.beta2 = BETA2
        self.eps = ADAM_EPS
        self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(
        self, params: dict[str, np.ndarray], grads: dict[str, np.ndarray]
    ) -> None:
        self.t += 1
        bc1 = 1.0 - self.beta1 ** self.t
        bc2 = 1.0 - self.beta2 ** self.t
        for k in params:
            g = np.clip(grads[k], -GRAD_CLIP, GRAD_CLIP)
            self.m[k] = self.beta1 * self.m[k] + (1.0 - self.beta1) * g
            self.v[k] = self.beta2 * self.v[k] + (1.0 - self.beta2) * (g * g)
            m_hat = self.m[k] / bc1
            v_hat = self.v[k] / bc2
            params[k] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


class Sender:
    def __init__(self, rng: np.random.Generator) -> None:
        self.params = {
            "W1": rng.normal(0.0, np.sqrt(1.0 / INPUT_DIM), (INPUT_DIM, HIDDEN_DIM)),
            "b1": np.zeros(HIDDEN_DIM, dtype=np.float64),
            "W2": rng.normal(0.0, np.sqrt(1.0 / HIDDEN_DIM), (HIDDEN_DIM, MSG_DIM)),
            "b2": np.zeros(MSG_DIM, dtype=np.float64),
        }
        self.opt = AdamState(self.params)

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        h = np.tanh(x @ self.params["W1"] + self.params["b1"])
        z = np.tanh(h @ self.params["W2"] + self.params["b2"])
        return z, (x, h, z)

    def backward(
        self, dz: np.ndarray, cache: tuple[np.ndarray, np.ndarray, np.ndarray]
    ) -> dict[str, np.ndarray]:
        x, h, z = cache
        dpre_z = dz * (1.0 - z * z)
        dW2 = h.T @ dpre_z
        db2 = np.sum(dpre_z, axis=0)
        dh = dpre_z @ self.params["W2"].T
        dpre_h = dh * (1.0 - h * h)
        dW1 = x.T @ dpre_h
        db1 = np.sum(dpre_h, axis=0)
        return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}

    def update(self, grads: dict[str, np.ndarray]) -> None:
        self.opt.step(self.params, grads)


class Receiver:
    def __init__(self, rng: np.random.Generator) -> None:
        self.params = {
            "W1": rng.normal(0.0, np.sqrt(1.0 / MSG_DIM), (MSG_DIM, HIDDEN_DIM)),
            "b1": np.zeros(HIDDEN_DIM, dtype=np.float64),
            "Wf": rng.normal(0.0, np.sqrt(1.0 / HIDDEN_DIM), (HIDDEN_DIM, N_FAMILY)),
            "bf": np.zeros(N_FAMILY, dtype=np.float64),
            "Wa": rng.normal(0.0, np.sqrt(1.0 / HIDDEN_DIM), (HIDDEN_DIM, N_A)),
            "ba": np.zeros(N_A, dtype=np.float64),
            "Wb": rng.normal(0.0, np.sqrt(1.0 / HIDDEN_DIM), (HIDDEN_DIM, N_B)),
            "bb": np.zeros(N_B, dtype=np.float64),
        }
        self.opt = AdamState(self.params)

    def forward(
        self, z: np.ndarray
    ) -> tuple[
        tuple[np.ndarray, np.ndarray, np.ndarray],
        tuple[np.ndarray, np.ndarray],
    ]:
        h = np.tanh(z @ self.params["W1"] + self.params["b1"])
        lf = h @ self.params["Wf"] + self.params["bf"]
        la = h @ self.params["Wa"] + self.params["ba"]
        lb = h @ self.params["Wb"] + self.params["bb"]
        return (lf, la, lb), (z, h)

    def backward(
        self,
        dlf: np.ndarray,
        dla: np.ndarray,
        dlb: np.ndarray,
        cache: tuple[np.ndarray, np.ndarray],
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        z, h = cache
        dWf = h.T @ dlf
        dbf = np.sum(dlf, axis=0)
        dWa = h.T @ dla
        dba = np.sum(dla, axis=0)
        dWb = h.T @ dlb
        dbb = np.sum(dlb, axis=0)
        dh = dlf @ self.params["Wf"].T + dla @ self.params["Wa"].T + dlb @ self.params["Wb"].T
        dpre_h = dh * (1.0 - h * h)
        dW1 = z.T @ dpre_h
        db1 = np.sum(dpre_h, axis=0)
        dz = dpre_h @ self.params["W1"].T
        grads = {
            "W1": dW1,
            "b1": db1,
            "Wf": dWf,
            "bf": dbf,
            "Wa": dWa,
            "ba": dba,
            "Wb": dWb,
            "bb": dbb,
        }
        return dz, grads

    def update(self, grads: dict[str, np.ndarray]) -> None:
        self.opt.step(self.params, grads)


def evaluate_population(
    senders: list[Sender],
    receivers: list[Receiver],
    pairs: list[tuple[int, int]],
    combos: np.ndarray,
    rng: np.random.Generator,
    mode: str = "clean",
) -> dict[str, dict[str, int]]:
    """Evaluate across all trained pairs x 200 episodes = 2400 episodes."""
    total = len(pairs) * EVAL_EPISODES_PER_PAIR
    exact_correct = 0
    family_correct = 0
    a_correct = 0
    b_correct = 0

    for i, j in pairs:
        sample_idx = rng.integers(0, len(combos), size=EVAL_EPISODES_PER_PAIR)
        batch_combos = combos[sample_idx]
        x = make_inputs(batch_combos, rng)
        z, _ = senders[i].forward(x)

        if mode == "clean":
            z_in = z
        elif mode == "int8":
            z_in = np.round(np.clip(z, -1.0, 1.0) * 127.0) / 127.0
        elif mode == "null":
            z_in = np.zeros_like(z)
        elif mode == "shuffle":
            perm = rng.permutation(EVAL_EPISODES_PER_PAIR)
            z_in = z[perm]
        else:
            raise ValueError(f"Unknown eval mode: {mode}")

        (lf, la, lb), _ = receivers[j].forward(z_in)
        pf = np.argmax(lf, axis=1)
        pa = np.argmax(la, axis=1)
        pb = np.argmax(lb, axis=1)

        cf = pf == batch_combos[:, 0]
        ca = pa == batch_combos[:, 1]
        cb = pb == batch_combos[:, 2]

        family_correct += int(np.sum(cf))
        a_correct += int(np.sum(ca))
        b_correct += int(np.sum(cb))
        exact_correct += int(np.sum(cf & ca & cb))

    return {
        "exact": {"correct": exact_correct, "total": total},
        "family": {"correct": family_correct, "total": total},
        "slot_a": {"correct": a_correct, "total": total},
        "slot_b": {"correct": b_correct, "total": total},
    }


def run_one(condition: str, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    train_combos, unseen_combos = get_split(condition)
    pairs = get_trained_pairs()

    senders = [Sender(rng) for _ in range(POP_SIZE)]
    receivers = [Receiver(rng) for _ in range(POP_SIZE)]

    for step in range(N_STEPS):
        si, rj = pairs[step % len(pairs)]
        sample_idx = rng.integers(0, len(train_combos), size=BATCH_SIZE)
        batch_combos = train_combos[sample_idx]
        x = make_inputs(batch_combos, rng)

        z, s_cache = senders[si].forward(x)
        noise = rng.normal(0.0, CHANNEL_NOISE_STD, size=z.shape)
        z_noisy = z + noise
        z_chan = np.clip(z_noisy, -1.0, 1.0)

        (lf, la, lb), r_cache = receivers[rj].forward(z_chan)
        _, dlf = cross_entropy_and_grad(lf, batch_combos[:, 0])
        _, dla = cross_entropy_and_grad(la, batch_combos[:, 1])
        _, dlb = cross_entropy_and_grad(lb, batch_combos[:, 2])

        dz_chan, r_grads = receivers[rj].backward(dlf, dla, dlb, r_cache)
        dz = dz_chan * ((z_noisy >= -1.0) & (z_noisy <= 1.0))
        s_grads = senders[si].backward(dz, s_cache)

        senders[si].update(s_grads)
        receivers[rj].update(r_grads)

    # Evaluate using the run's RNG stream (fresh nuisance context & sampling).
    seen_clean = evaluate_population(
        senders, receivers, pairs, train_combos, rng, mode="clean"
    )
    unseen_clean = evaluate_population(
        senders, receivers, pairs, unseen_combos, rng, mode="clean"
    )
    unseen_int8 = evaluate_population(
        senders, receivers, pairs, unseen_combos, rng, mode="int8"
    )
    unseen_null = evaluate_population(
        senders, receivers, pairs, unseen_combos, rng, mode="null"
    )
    unseen_shuffle = evaluate_population(
        senders, receivers, pairs, unseen_combos, rng, mode="shuffle"
    )

    return {
        "condition": condition,
        "seed": seed,
        "seen_exact": seen_clean["exact"],
        "unseen_exact": unseen_clean["exact"],
        "unseen_int8_exact": unseen_int8["exact"],
        "unseen_null_exact": unseen_null["exact"],
        "unseen_shuffle_exact": unseen_shuffle["exact"],
        "unseen_per_factor": {
            "family": unseen_clean["family"],
            "slot_a": unseen_clean["slot_a"],
            "slot_b": unseen_clean["slot_b"],
        },
        "rates": {
            "seen_exact": seen_clean["exact"]["correct"] / seen_clean["exact"]["total"],
            "unseen_exact": unseen_clean["exact"]["correct"] / unseen_clean["exact"]["total"],
            "unseen_int8_exact": unseen_int8["exact"]["correct"] / unseen_int8["exact"]["total"],
            "unseen_null_exact": unseen_null["exact"]["correct"] / unseen_null["exact"]["total"],
            "unseen_shuffle_exact": unseen_shuffle["exact"]["correct"] / unseen_shuffle["exact"]["total"],
            "unseen_family": unseen_clean["family"]["correct"] / unseen_clean["family"]["total"],
            "unseen_slot_a": unseen_clean["slot_a"]["correct"] / unseen_clean["slot_a"]["total"],
            "unseen_slot_b": unseen_clean["slot_b"]["correct"] / unseen_clean["slot_b"]["total"],
        },
    }


def main() -> None:
    runs = []
    summaries = {}

    for condition in ("S", "R"):
        cond_runs = []
        for seed in SEEDS:
            res = run_one(condition, seed)
            cond_runs.append(res)
            runs.append(res)
            r = res["rates"]
            print(
                f"cond={condition} seed={seed} | "
                f"seen={res['seen_exact']['correct']}/{res['seen_exact']['total']} ({r['seen_exact']:.4f}) | "
                f"unseen={res['unseen_exact']['correct']}/{res['unseen_exact']['total']} ({r['unseen_exact']:.4f}) | "
                f"int8={res['unseen_int8_exact']['correct']}/{res['unseen_int8_exact']['total']} ({r['unseen_int8_exact']:.4f}) | "
                f"null={res['unseen_null_exact']['correct']}/{res['unseen_null_exact']['total']} ({r['unseen_null_exact']:.4f}) | "
                f"shuf={res['unseen_shuffle_exact']['correct']}/{res['unseen_shuffle_exact']['total']} ({r['unseen_shuffle_exact']:.4f}) | "
                f"fam={res['unseen_per_factor']['family']['correct']}/2400 "
                f"a={res['unseen_per_factor']['slot_a']['correct']}/2400 "
                f"b={res['unseen_per_factor']['slot_b']['correct']}/2400"
            )

        def mean_rate(key: str) -> float:
            return float(np.mean([x["rates"][key] for x in cond_runs]))

        def sum_counts(top_key: str) -> dict[str, int]:
            return {
                "correct": int(sum(x[top_key]["correct"] for x in cond_runs)),
                "total": int(sum(x[top_key]["total"] for x in cond_runs)),
            }

        summaries[condition] = {
            "seen_exact_mean": mean_rate("seen_exact"),
            "unseen_exact_mean": mean_rate("unseen_exact"),
            "unseen_int8_exact_mean": mean_rate("unseen_int8_exact"),
            "unseen_null_exact_mean": mean_rate("unseen_null_exact"),
            "unseen_shuffle_exact_mean": mean_rate("unseen_shuffle_exact"),
            "unseen_family_mean": mean_rate("unseen_family"),
            "unseen_slot_a_mean": mean_rate("unseen_slot_a"),
            "unseen_slot_b_mean": mean_rate("unseen_slot_b"),
            "pooled": {
                "seen_exact": sum_counts("seen_exact"),
                "unseen_exact": sum_counts("unseen_exact"),
                "unseen_int8_exact": sum_counts("unseen_int8_exact"),
                "unseen_null_exact": sum_counts("unseen_null_exact"),
                "unseen_shuffle_exact": sum_counts("unseen_shuffle_exact"),
                "unseen_family": {
                    "correct": int(sum(x["unseen_per_factor"]["family"]["correct"] for x in cond_runs)),
                    "total": int(sum(x["unseen_per_factor"]["family"]["total"] for x in cond_runs)),
                },
                "unseen_slot_a": {
                    "correct": int(sum(x["unseen_per_factor"]["slot_a"]["correct"] for x in cond_runs)),
                    "total": int(sum(x["unseen_per_factor"]["slot_a"]["total"] for x in cond_runs)),
                },
                "unseen_slot_b": {
                    "correct": int(sum(x["unseen_per_factor"]["slot_b"]["correct"] for x in cond_runs)),
                    "total": int(sum(x["unseen_per_factor"]["slot_b"]["total"] for x in cond_runs)),
                },
            },
        }

    output = {
        "spec": {
            "combos": {"family": N_FAMILY, "slot_a": N_A, "slot_b": N_B, "total": 96},
            "input_dim": INPUT_DIM,
            "hidden_dim": HIDDEN_DIM,
            "msg_dim": MSG_DIM,
            "population": {"senders": POP_SIZE, "receivers": POP_SIZE, "trained_pairs": 12},
            "steps": N_STEPS,
            "batch_size": BATCH_SIZE,
            "adam_lr": LR,
            "grad_clip": GRAD_CLIP,
            "nuisance_std": NUISANCE_STD,
            "channel_noise_std": CHANNEL_NOISE_STD,
            "eval_episodes_per_pair": EVAL_EPISODES_PER_PAIR,
            "eval_total_per_metric": 12 * EVAL_EPISODES_PER_PAIR,
            "random_split_seed": RANDOM_SPLIT_SEED,
            "seeds": list(SEEDS),
            "conditions": ["S", "R"],
        },
        "runs": runs,
        "summary": summaries,
    }

    out_path = pathlib.Path(__file__).resolve().parent / "results.json"
    out_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
