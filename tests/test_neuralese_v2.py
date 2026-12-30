import itertools, json, subprocess, sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neuralese_v2 import (Message, encode, decode, decode_any,
                          Capabilities, negotiate, send, receive, broadcast)
from neuralese_v2.grammar import ACTS, REGISTRIES
from neuralese_v2.dialogue import simulate_repair, should_repair
from neuralese_v2 import learned
from neuralese_v2.benchmarks import REAL_TASKS, real_task_benchmark, \
    text_wins_benchmark

SLOTS = ["act", "actor", "tool", "object", "constraint", "provenance",
         "deadline_min", "priority", "payload"]


class TestGrammarCodec(unittest.TestCase):
    def test_all_acts_roundtrip(self):
        for act in ACTS:
            m = Message(act=act, uncertainty=51 / 255, deadline_min=45)
            d = decode(encode(m))
            for s in SLOTS:
                self.assertEqual(getattr(d, s), getattr(m, s), (act, s))

    def test_full_grid_roundtrip(self):
        n = 0
        for act, tool, obj in itertools.product(
                ACTS, REGISTRIES["tool"], REGISTRIES["object"]):
            m = Message(act=act, tool=tool, object=obj)
            d = decode(encode(m))
            self.assertEqual((d.act, d.tool, d.object), (act, tool, obj))
            n += 1
        self.assertEqual(n, 6 * 12 * 12)

    def test_unknown_vocab_escape_exact(self):
        m = Message(act="delegate", actor="novel_agent", tool="new_tool",
                    payload="héllo ✓")
        d = decode(encode(m))
        self.assertEqual(d.actor, "novel_agent")
        self.assertEqual(d.payload, "héllo ✓")

    def test_residual_quantized_roundtrip(self):
        m = Message(act="assert", residual=(0.5, -0.5, 0.25, -0.25,
                                            0.0, 1.0, -1.0, 0.125))
        d = decode(encode(m))
        for a, b in zip(d.residual, m.quantized().residual):
            self.assertAlmostEqual(a, b, places=9)

    def test_no_residual_mode(self):
        m = Message(act="query")
        self.assertIsNone(decode(encode(m, include_residual=False)).residual)

    def test_single_bit_flips_all_rejected(self):
        wire = encode(REAL_TASKS[0][1])
        for bit in range(len(wire) * 8):
            bad = bytearray(wire); bad[bit // 8] ^= 1 << (bit % 8)
            with self.assertRaises(ValueError):
                decode(bytes(bad))

    def test_bad_magic_and_truncation(self):
        with self.assertRaises(ValueError):
            decode(b"XX" + encode(Message(act="query"))[2:])
        with self.assertRaises(ValueError):
            decode(encode(Message(act="query"))[:6])

    def test_validation(self):
        self.assertTrue(Message(act="bogus").validate())
        self.assertTrue(Message(act="query", uncertainty=2).validate())
        self.assertTrue(Message(act="query", residual=(0.1,)).validate())
        self.assertFalse(Message(act="query").validate())

    def test_human_and_json_fallback(self):
        m = REAL_TASKS[0][1]
        self.assertIn("DELEGATE", m.to_human())
        self.assertEqual(decode_any(m.to_json().encode()).act, "delegate")


class TestInterop(unittest.TestCase):
    def test_native(self):
        p = negotiate(Capabilities(), Capabilities(agent="peer"))
        self.assertEqual(p.mode, "native")

    def test_codebook_mismatch_string_table_exact(self):
        peer = Capabilities(agent="old", codebook_hash="deadbeefdeadbeef")
        p = negotiate(Capabilities(), peer)
        self.assertEqual(p.mode, "string_table")
        m = REAL_TASKS[0][1]
        d = receive(send(m, p))
        for s in SLOTS:
            self.assertEqual(getattr(d, s), getattr(m, s))

    def test_text_only_peer(self):
        peer = Capabilities(agent="text", wire_versions=())
        p = negotiate(Capabilities(), peer)
        self.assertEqual(p.mode, "text")
        m = REAL_TASKS[1][1]
        self.assertEqual(receive(send(m, p)).act, m.act)

    def test_no_common_no_fallback_raises(self):
        a = Capabilities(wire_versions=(1,), text_fallback=False)
        b = Capabilities(wire_versions=(99,), text_fallback=False)
        with self.assertRaises(ValueError):
            negotiate(a, b)

    def test_broadcast_heterogeneous(self):
        peers = [Capabilities(agent="llm"),
                 Capabilities(agent="small", codebook_hash="x"),
                 Capabilities(agent="tool", wire_versions=())]
        rows = broadcast(REAL_TASKS[0][1], peers)
        self.assertEqual([r["mode"] for r in rows],
                         ["native", "string_table", "text"])
        self.assertTrue(all(r["exact"] for r in rows))
        self.assertLess(rows[0]["bits"], rows[2]["bits"])


class TestDialogueBenchmarks(unittest.TestCase):
    def test_repair_trigger(self):
        self.assertTrue(should_repair(None, True))
        self.assertTrue(should_repair(Message(act="query",
                                              uncertainty=0.9), False))
        self.assertFalse(should_repair(Message(act="query",
                                               uncertainty=0.1), False))

    def test_repair_simulation_recovers(self):
        r = simulate_repair(n=500, corrupt_p=0.3, seed=0)
        self.assertGreater(r["initially_wrong"], 50)
        self.assertGreaterEqual(r["recovery_rate"], 0.80)

    def test_real_tasks_exact_and_smaller(self):
        r = real_task_benchmark()
        self.assertTrue(r["all_exact"])
        self.assertLessEqual(r["mean_ratio_vs_json"], 0.50)
        self.assertLess(r["mean_ratio_vs_minified"], 0.50)

    def test_text_wins_boundary_measured(self):
        r = text_wins_benchmark()
        # open-ended payload: wire is NOT dramatically smaller than JSON
        self.assertGreater(r["open_ended_reasoning_payload"]["ratio"], 0.5)


class TestLearned(unittest.TestCase):
    def test_candidate_scaling_and_null(self):
        r = learned.candidate_scaling(games=500)
        self.assertGreaterEqual(r["16"]["accuracy"], 0.70)
        self.assertLessEqual(abs(r["16"]["null_accuracy"] - 1 / 16), 0.05)

    def test_noise_sigma_point1(self):
        r = learned.noise_robustness(n=2000)
        self.assertLessEqual(r["0.0"]["accuracy"] - r["0.1"]["accuracy"],
                             0.15)

    def test_cross_arch_agreement(self):
        r = learned.cross_arch(n_train_steps=800, n_test=2000)
        self.assertGreaterEqual(r["agreement"], 0.90)


class TestCLI(unittest.TestCase):
    def run_cli(self, *args, inp=None):
        root = Path(__file__).resolve().parents[1]
        return subprocess.run([sys.executable, "-m", "neuralese_v2", *args],
                              input=inp, capture_output=True, text=True,
                              cwd=root, timeout=60)

    def test_encode_decode_cli(self):
        r = self.run_cli("encode", inp='{"act":"delegate","tool":"search",'
                                       '"object":"task","deadline_min":30}')
        self.assertEqual(r.returncode, 0, r.stderr)
        hexs = json.loads(r.stdout)["hex"]
        r2 = self.run_cli("decode", "--hex", hexs)
        self.assertEqual(json.loads(r2.stdout)["message"]["act"],
                         "delegate")

    def test_validate_cli_rejects(self):
        r = self.run_cli("validate", "--json", '{"act":"bogus"}')
        self.assertEqual(r.returncode, 1)
        self.assertFalse(json.loads(r.stdout)["valid"])

    def test_negotiate_cli(self):
        r = self.run_cli("negotiate", "--peer",
                         '{"agent":"t","wire_versions":[]}')
        self.assertEqual(json.loads(r.stdout)["profile"]["mode"], "text")


if __name__ == "__main__":
    unittest.main()
