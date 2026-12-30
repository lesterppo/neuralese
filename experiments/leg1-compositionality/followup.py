"""Exploratory follow-ups (post-grid, labelled as such in report):
1) extra seeds 3,4 for decisive/high-variance cells (same run_one).
2) mechanism: for B_G / B_G_random_split / A_G retrained seeds 0-2,
   - linear probe trained on SEEN combos -> tested unseen (per-factor + exact)
   - fresh receiver (same arch) trained on seen combos, frozen sender0
     -> unseen exact. Distinguishes sender-code vs receiver-decoder holism.
"""
import json, os, sys
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import experiment as E

EXTRA = ["B_G", "B_G_random_split", "A_L_structured_pair", "B_L", "A_G",
         "B_G_dim16", "B_G_single", "A_L_random75"]

def mechanism(args):
    name, seed = args
    c = [x for x in E.CELLS if x["name"] == name][0]
    task = E.make_task(c["task"], **c["task_kw"])
    cfg = c["cfg"]
    senders, receivers, pairs, _ = E.train(task, cfg, seed)
    S = senders[0]
    rng = np.random.default_rng(31337)
    # probe seen -> unseen
    a_tr, c_tr = E.sample(task, rng, task["train"], 4000)
    a_te, c_te = E.sample(task, rng, task["unseen"], 2400)
    z_tr, z_te = S.message(task, a_tr, c_tr), S.message(task, a_te, c_te)
    Xtr = np.concatenate([z_tr, np.ones((len(z_tr), 1), np.float32)], 1)
    Xte = np.concatenate([z_te, np.ones((len(z_te), 1), np.float32)], 1)
    preds, probe_acc = [], []
    for j, k in enumerate(task["sizes"]):
        Y = np.eye(k)[a_tr[:, j]]
        W = np.linalg.solve(Xtr.T @ Xtr + np.eye(Xtr.shape[1]), Xtr.T @ Y)
        p = (Xte @ W).argmax(1); preds.append(p)
        probe_acc.append(float((p == a_te[:, j]).mean()))
    probe_exact = float((np.stack(preds, 1) == a_te).all(1).mean())
    # fresh receiver, frozen sender, train combos only, G-style budget
    rng2 = np.random.default_rng(777 + seed)
    fresh = E.Agent(task, cfg, rng2)
    steps = 1800 if name.startswith("B") else 4000
    batch = 64 if name.startswith("B") else 192
    for step in range(steps):
        attrs, cont = E.sample(task, rng2, task["train"], batch)
        z = S.message(task, attrs, cont)
        logits, cont_pred, h = fresh.receive(z); t_acts = fresh.trunk._acts
        targets = [attrs[:, j] for j in range(len(task["sizes"]))]
        if fresh.use_decision:
            targets.append(E.decision_A(attrs, cont[:, 0]))
        dh = np.zeros_like(h); g_heads = []; g_hb = []
        for j, y in enumerate(targets):
            dl = E.ce_grad(logits[j], y)
            g_heads.append(h.T @ dl); g_hb.append(dl.sum(0)); dh += dl @ fresh.heads[j].T
        g_cont = g_cont_b = None
        if fresh.use_cont:
            dcont = 4.0 * (cont_pred - cont) / len(attrs)
            draw = dcont * cont_pred * (1 - cont_pred)
            g_cont = h.T @ draw; g_cont_b = draw.sum(0); dh += draw @ fresh.cont_head.T
        g_trunk, _ = fresh.trunk.backward(dh, t_acts)
        fresh.r_opt.step(fresh.receiver_params(),
                         g_trunk + g_heads + g_hb + ([g_cont, g_cont_b] if fresh.use_cont else []))
    ev_fresh = E.evaluate(task, [S], [fresh], [(0, 0)])
    ev_orig = E.evaluate(task, senders, receivers, pairs)
    return dict(cell=name, seed=seed, probe_seen_to_unseen_per_factor=probe_acc,
                probe_seen_to_unseen_exact=probe_exact, probe_n_train=4000, probe_n_test=2400,
                fresh_receiver_unseen_exact=ev_fresh["unseen"]["exact"],
                fresh_receiver_seen_exact=ev_fresh["seen"]["exact"],
                fresh_receiver_n=ev_fresh["unseen"]["n"],
                orig_unseen_exact=ev_orig["unseen"]["exact"])

if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "extra":
        jobs = [(c, s) for c in E.CELLS if c["name"] in EXTRA for s in (3, 4)]
        with Pool(4) as pool:
            for msg in pool.imap_unordered(E.run_one, jobs):
                print(msg, flush=True)
    else:
        jobs = [(n, s) for n in ("B_G", "B_G_random_split", "A_G") for s in (0, 1, 2)]
        with Pool(3) as pool:
            out = pool.map(mechanism, jobs)
        for r in out:
            print(r, flush=True)
        json.dump(out, open(os.path.join(E.BASE, "mechanism.json"), "w"), indent=1)
    print("DONE")
