import glob, json, os, statistics as st
import csv
BASE = os.path.dirname(os.path.abspath(__file__))
rows = []
for p in sorted(glob.glob(os.path.join(BASE, "results", "*.json"))):
    r = json.load(open(p)); ev = r["eval"]; d = r["diagnostics"]
    rows.append(dict(cell=r["cell"], seed=r["seed"], sizes="x".join(map(str, r["sizes"])),
        split=r["split"], cont=r["cont_mode"], episodes=r["episodes"],
        train_combos=r["train_combos"], unseen_combos=r["unseen_combos"],
        seen_exact=ev["seen"]["exact"], seen_n=ev["seen"]["n"],
        unseen_exact=ev["unseen"]["exact"], unseen_correct=ev["unseen"]["exact_correct"],
        unseen_n=ev["unseen"]["n"], unseen_int8=ev["unseen_int8"]["exact"],
        unseen_decision_derived=ev["unseen"]["decision_derived"],
        unseen_decision_head=ev["unseen"].get("decision_head"),
        null_exact=ev["unseen_null"]["exact"], shuffle_exact=ev["unseen_shuffle"]["exact"],
        per_factor_unseen=";".join(f"{x:.3f}" for x in ev["unseen"]["per_factor_acc"]),
        probe_mean=d["probe_acc_mean"],
        probe_per_factor=";".join(f"{x:.3f}" for x in d["probe_acc_per_factor"]),
        eta2_best_mean=d["eta2_best_mean"], topo=d["topo_spearman"],
        wall_s=r["wall_s"]))
rows.sort(key=lambda x: (x["cell"], x["seed"]))
with open(os.path.join(BASE, "results.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
cells = {}
for r in rows: cells.setdefault(r["cell"], []).append(r)
summary = {}
print(f"{'cell':28s} {'seen':>14s} {'unseen exact':>22s} {'dec':>6s} {'probe':>6s} {'eta2':>5s} {'topo':>6s} {'null/shuf':>12s}")
for name in sorted(cells):
    rs = cells[name]
    def m(k): return st.mean(r[k] for r in rs)
    def sd(k): return st.pstdev([r[k] for r in rs]) if len(rs) > 1 else 0.0
    summary[name] = dict(seeds=len(rs),
        seen_exact_mean=m("seen_exact"), unseen_exact_mean=m("unseen_exact"),
        unseen_exact_sd=sd("unseen_exact"),
        unseen_exact_per_seed=[r["unseen_exact"] for r in rs],
        unseen_correct_total=sum(r["unseen_correct"] for r in rs),
        unseen_n_total=sum(r["unseen_n"] for r in rs),
        decision_derived_mean=m("unseen_decision_derived"),
        probe_mean=m("probe_mean"), eta2_best_mean=m("eta2_best_mean"),
        topo_mean=m("topo"), null_mean=m("null_exact"), shuffle_mean=m("shuffle_exact"))
    print(f"{name:28s} {m('seen_exact')*100:6.1f}%/{rs[0]['seen_n']:<6d} "
          f"{m('unseen_exact')*100:6.2f}%±{sd('unseen_exact')*100:4.1f} "
          f"({sum(r['unseen_correct'] for r in rs)}/{sum(r['unseen_n'] for r in rs)}) "
          f"{m('unseen_decision_derived')*100:5.1f}% {m('probe_mean')*100:5.1f}% "
          f"{m('eta2_best_mean'):.2f} {m('topo'):.3f} "
          f"{m('null_exact')*100:.2f}/{m('shuffle_exact')*100:.2f}%")
json.dump(dict(cells=summary, rows=rows), open(os.path.join(BASE, "summary.json"), "w"), indent=1)
# checkpoints
for p in sorted(glob.glob(os.path.join(BASE, "results", "*.json"))):
    r = json.load(open(p))
    if r["checkpoints"]:
        print(r["cell"], "seed", r["seed"], "ckpt unseen/seen:",
              {k: (round(v["unseen_exact"], 3), round(v["seen_exact"], 3))
               for k, v in r["checkpoints"].items()})
