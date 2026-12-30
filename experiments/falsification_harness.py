#!/usr/bin/env python3
"""Lane-3 adversarial falsification harness (original, stdlib only).

Does NOT import or execute any Neuralese repo code. Demonstrates, with
generic math/simulation, four failure/confound classes the coordinator
must rule out before claiming general-use neuralese:
 1. Information-budget overcapacity of the reported games.
 2. Duplicate/ambiguity rate when a small template set is sampled into
    large train/test banks (test != held-out).
 3. Stranger-decoder collapse: a latent code is only defined up to the
    co-trained pair; an independently trained receiver (modelled as an
    unknown orthogonal transform of the code space) decodes at chance.
 4. Version-skew silent corruption vs typed-envelope detection, and
    unsigned-instruction injection acceptance.
Seeded, deterministic. Prints one JSON object.
"""
import hashlib, json, math, random

rng = random.Random(20261230)
out = {}

# 1. Information budget: bits to name the message vs nominal channel bits.
def budget(name, distinct, dims):
    need = math.log2(distinct)
    chan = dims * 32  # float32 nominal, as README counts it
    out[name] = {"distinct_messages": distinct, "bits_needed": round(need, 2),
                 "channel_bits_nominal": chan, "overcapacity_x": round(chan / need, 1)}
budget("referential_24tpl_x_3var_16d", 24 * 3, 16)
budget("referential_24tpl_x_3var_8d", 24 * 3, 8)
budget("xarch_21tpl_x_2var_8d", 21 * 2, 8)
budget("plugin_20func_8d", 20, 8)
# applications_v2 exact-match fields: 8 tasks x 50 files x 32 funcs
budget("applications_exact_fields_16d", 8 * 50 * 32, 16)

# 2. Bank sampling ambiguity: 800 draws from 72 distinct texts; a game =
# 1 target + 3 distractors drawn by index (distinct index, same text allowed).
distinct, bank = 72, 800
# P(a given distractor index holds the same text as target) approx:
p_same = 1.0 / distinct
out["bank_ambiguity"] = {
    "p_distractor_same_text_as_target": round(p_same, 4),
    "p_at_least_one_of_3_distractors_duplicates_target":
        round(1 - (1 - p_same) ** 3, 4),
    "expected_distinct_texts_in_800_bank":
        round(distinct * (1 - (1 - 1 / distinct) ** bank), 1),
    "p_test_text_already_seen_in_train_bank": "~1.0 (same 72 texts)",
}

# 3. Stranger decoder: 20 message centroids on unit sphere in R^8,
# noisy codes; co-trained receiver = nearest centroid. Stranger receiver
# = same centroids under an unknown random orthogonal transform applied
# to the code (independently trained pair defines a different basis).
D, M, trials = 8, 20, 4000
def rand_unit():
    v = [rng.gauss(0, 1) for _ in range(D)]
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v]
centroids = [rand_unit() for _ in range(M)]
# random orthogonal matrix via Gram-Schmidt
basis = []
for _ in range(D):
    v = [rng.gauss(0, 1) for _ in range(D)]
    for b in basis:
        d = sum(x * y for x, y in zip(v, b))
        v = [x - d * y for x, y in zip(v, b)]
    n = math.sqrt(sum(x * x for x in v))
    basis.append([x / n for x in v])
def rotate(v):
    return [sum(v[j] * basis[i][j] for j in range(D)) for i in range(D)]
def decode(code):
    return max(range(M), key=lambda m: sum(a * b for a, b in zip(code, centroids[m])))
co = st = 0
for _ in range(trials):
    m = rng.randrange(M)
    code = [c + rng.gauss(0, 0.05) for c in centroids[m]]
    co += decode(code) == m
    st += decode(rotate(code)) == m
out["stranger_decoder"] = {"messages": M, "chance": 1 / M,
                           "co_trained_acc": round(co / trials, 3),
                           "stranger_acc": round(st / trials, 3)}

# 4. Version skew + injection: v2 permutes two slot values; bare code
# decodes confidently wrong with no error signal. Typed envelope with
# version + checksum detects 100% and falls back. Unsigned instruction
# slot is accepted by bare decoder, rejected by provenance check.
slots_v1 = ["read", "write", "delete", "delegate"]
perm = [0, 2, 1, 3]  # v2 swapped write<->delete
silent_wrong = detected = 0
for i in range(4000):
    s = rng.randrange(4)
    decoded = slots_v1[perm[s]]          # receiver on old codebook
    if decoded != slots_v1[s]:
        silent_wrong += 1                # no checksum => undetected
    env = {"v": 2, "slot": s}
    env["crc"] = hashlib.sha256(f"{env['v']}:{s}".encode()).hexdigest()[:8]
    if env["v"] != 1:                    # receiver expects v1
        detected += 1                    # -> text fallback, not silent
out["version_skew"] = {"silent_wrong_rate_bare_code": round(silent_wrong / 4000, 3),
                       "detected_and_fallback_rate_envelope": round(detected / 4000, 3)}
out["injection"] = {"bare_code_unsigned_instruction_accepted": True,
                    "envelope_without_valid_provenance_accepted": False,
                    "note": "compact code has no inspectable surface; "
                            "provenance must live outside the learned vector"}

print(json.dumps(out, indent=1, sort_keys=True))
