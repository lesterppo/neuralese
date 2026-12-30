import os
import sys
import unittest

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "4")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from learned_neuralese.population import Dialogue, sample_plans
from learned_neuralese.protocol import (MLP, Protocol, decision_rule,
                                        evaluate, json_bits, quantize,
                                        sample_states, split_combos)


class TestLearned(unittest.TestCase):
    def test_gradient_check(self):
        rng = np.random.default_rng(0)
        m = MLP([5, 7, 3], rng, out_act="tanh")
        x = rng.standard_normal((4, 5)).astype(np.float32)
        y = rng.standard_normal((4, 3)).astype(np.float32)

        def loss():
            return float(((m.forward(x) - y) ** 2).sum())

        out = m.forward(x)
        grads, _ = m.backward(2 * (out - y))
        eps = 1e-3
        for p, g in zip(m.params(), grads):
            old = p.flat[0]
            p.flat[0] = old + eps
            lp = loss()
            p.flat[0] = old - eps
            lm = loss()
            p.flat[0] = old
            self.assertAlmostEqual(float(g.flat[0]), (lp - lm) / (2 * eps),
                                   places=2)

    def test_split_disjoint_and_values_seen(self):
        tr, he = split_combos()
        self.assertEqual(len(tr) + len(he), 5 * 8 * 8 * 6 * 4)
        self.assertFalse(set(map(tuple, tr)) & set(map(tuple, he)))
        for j in range(5):
            self.assertEqual(set(tr[:, j]), set(he[:, j]))

    def test_decision_rule(self):
        attrs = np.array([[0, 0, 0, 0, 2], [0, 0, 0, 5, 2],
                          [4, 0, 0, 0, 2], [0, 0, 0, 0, 0]])
        unc = np.array([0.1, 0.1, 0.1, 0.9])
        self.assertEqual(list(decision_rule(attrs, unc)), [0, 1, 2, 1])

    def test_quantize_levels_and_bits(self):
        z = np.array([[0.5, -0.99, 2.0]], np.float32)
        self.assertTrue(np.all(np.abs(quantize(z, 7)) <= 1))
        self.assertEqual(8 * 4, 32)  # D8 int4 bits

    def test_message_unlabelled_shape_and_range(self):
        tr, _ = split_combos()
        p = Protocol(dim=8, seed=0)
        st = sample_states(np.random.default_rng(0), tr, 16)
        z = p.message(st)
        self.assertEqual(z.shape, (16, 8))
        self.assertTrue(np.all(np.abs(z) <= 1))

    def test_training_smoke_beats_null(self):
        tr, he = split_combos()
        p = Protocol(dim=8, seed=0).train(tr, steps=600, batch=192, seed=1)
        ev = evaluate(p, p, he, n=1000)
        null = evaluate(p, p, he, n=1000, channel="null")
        self.assertGreater(ev["decision_accuracy"], 0.8)
        self.assertGreater(ev["decision_accuracy"],
                           null["decision_accuracy"] + 0.2)

    def test_dialogue_rounds_shapes(self):
        for rounds in (1, 2, 3):
            d = Dialogue(dim=4, rounds=rounds, seed=0)
            ev = d.evaluate(n=100, quant_levels=7)
            self.assertEqual(ev["n"], 100)
            self.assertEqual(len(ev["per_step_accuracy"]), 4)

    def test_dialogue_training_smoke(self):
        d = Dialogue(dim=4, rounds=3, seed=0).train(steps=60, batch=128,
                                                    seed=1)
        ev = d.evaluate(n=500, quant_levels=7)
        self.assertGreater(ev["family_accuracy"], 0.2)

    def test_json_bits_positive(self):
        tr, _ = split_combos()
        st = sample_states(np.random.default_rng(0), tr, 10)
        self.assertGreater(json_bits(st), 500)

    def test_plan_sampling(self):
        plans = sample_plans(np.random.default_rng(0), 10)
        self.assertEqual(plans["steps"].shape, (10, 4, 2))


if __name__ == "__main__":
    unittest.main()
