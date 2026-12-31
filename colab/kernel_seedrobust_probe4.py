#!/usr/bin/env python3
"""Neuralese Scale3 on Kaggle Kaggle (Peter order 2026-12-31).
Recipe/prereg UNCHANGED from driver_scale3.py (U1-U5+S3); only paths adapted
(/content -> /kaggle/working, adapter from private dataset input).
Device+internet gate before any download."""
import os, subprocess, sys, urllib.request
# FIX v2 (OOM repush, recipe/bars unchanged): allocator fragmentation guard
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
print("FILES /kaggle/input:", flush=True)
for root, dirs, files in os.walk("/kaggle/input"):
    for f in files: print(os.path.join(root, f), flush=True)
try:
    import torch
    print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
          [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], flush=True)
    assert torch.cuda.is_available() and torch.cuda.device_count() >= 1, "NO GPU - abort before downloads"
except Exception as e:
    print("DEVICE GATE FAIL", repr(e), flush=True); raise SystemExit(2)
try:
    print("internet HF:", urllib.request.urlopen("https://huggingface.co", timeout=20).status, flush=True)
except Exception as e:
    print("INTERNET GATE FAIL", repr(e), flush=True); raise SystemExit(3)
try:
    import transformers; print("transformers", transformers.__version__, flush=True)
except Exception:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "transformers"])
    import transformers; print("transformers installed", transformers.__version__, flush=True)
import json, math, os, random, time, traceback, gc
random.seed(20261230)
import torch as _t; _t.manual_seed(20261230)
OUT = "/kaggle/working/results_seedrobust_probe4.json"
CFG = {}; R = {"phases": {}, "started": time.time(), "lane": "scale3",
 "config": {"legA": {"seed": 777, "steps": 2400, "bs": 64, "lr": 8e-4, "warmup": 100, "floor_frac": 0.1, "prefix_weights": [1,1,2,3,9]},
  "legB": {"seed": 20261231, "steps_cap": 1200, "bs": 64, "lr_peak": 1.5e-4, "warmup": 50, "floor_frac": 0.1, "prefix_weights": [1,1,2,3,9],
   "field_token_weights": {"kind": 1.0, "action": 3.0, "level": 1.0, "scope": 1.5, "channel": 4.0, "eos": 1.0},
   "val_n": 256, "val_seed": 12345, "ckpt_every": 200, "plateau_ckpts": 3},
  "test_n": 512, "test_seed": 99, "armA_baseline": {"exact_n": 187, "n": 512, "exact": 0.3652, "field_acc": [0.998,0.615,0.916,0.785,0.838]}}}
def bank(p, d):
    R["phases"][p] = d; R["elapsed_s"] = round(time.time() - R["started"], 1)
    json.dump(R, open(OUT, "w"), indent=1)
    print(f"BANK {p}: {json.dumps(d)[:700]}", flush=True)
import torch, torch.nn as nn, torch.nn.functional as F
assert torch.cuda.is_available()
cap = torch.cuda.get_device_capability(0)
bank("gpu", {"name": torch.cuda.get_device_name(0), "cc": f"{cap[0]}.{cap[1]}",
  "vram_gib": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2),
  "torch": torch.__version__})
dev = "cuda"
KINDS = ["delegation", "toolresult", "planhandoff", "errorrepair"]
A = {"delegation": "search summarize code test deploy review fetch write plan audit translate extract monitor notify archive merge split".split(),
"toolresult": "ok error partial timeout empty stale cached truncated rate_limited auth_failed not_found conflict queued running done cancelled degraded".split(),
"planhandoff": "research design implement test review deploy monitor rollback document handoff escalate pause resume verify merge cleanup report".split(),
"errorrepair": "timeout auth quota parse network disk memory syntax logic missing duplicate stale overflow underflow conflict unknown transient".split()}
B = {"delegation": "low normal high urgent critical background interactive batch".split(), "toolresult": "zero one few some many all none unknown".split(),
"planhandoff": "start early middle late final blocked waiting ready".split(), "errorrepair": "retry skip abort escalate patch rollback wait ignore".split()}
C = {"delegation": "repo web docs data model infra user team".split(), "toolresult": "api file db queue cache model web local".split(),
"planhandoff": "agent human tool service repo data user system".split(), "errorrepair": "once twice thrice never now later manual auto".split()}
D = "alpha beta gamma delta".split()
def held(m): k, a, b, c, d = m; return (a*7 + b*3 + c*5 + d + k*11) % 5 == 0
def sample(rng, want):
    while True:
        m = (rng.randrange(4), rng.randrange(16), rng.randrange(8), rng.randrange(8), rng.randrange(4))
        if held(m) == want: return m
def fields(m): k, a, b, c, d = m; return [KINDS[k], A[KINDS[k]][a], B[KINDS[k]][b], C[KINDS[k]][c], D[d]]
TEMPLATES = [
 "Please handle this: {kind} task, action {a}, priority {b}, scope {c}, channel {d}.",
 "Agent note [{kind}] do {a}; level={b}; area={c}; route via {d}.",
 "Handoff memo: this is a {kind} item about {a} ({b}) covering {c}, tagged {d}.",
 "FYI team - {d} channel carries a {b} {kind} request: {a} over {c}."]
def sender_text(m, tpl):
    f = fields(m); return TEMPLATES[tpl].format(kind=f[0], a=f[1], b=f[2], c=f[3], d=f[4])

from transformers import AutoModelForCausalLM, AutoTokenizer
S_ID = "Qwen/Qwen3-0.6B"
s_tok = AutoTokenizer.from_pretrained(S_ID)
sender = AutoModelForCausalLM.from_pretrained(S_ID, torch_dtype=torch.float16).to(dev).eval()
for p in sender.parameters(): p.requires_grad_(False)
SH = sender.config.hidden_size; s_emb = sender.get_input_embeddings()
ZDIM, NQ, KSOFT = 64, 8, 16
PREFIXES = [4, 8, 16, 32, 64]; PWEIGHTS = [1, 1, 2, 3, 9]  # original Arm A weights (Scale3)
FIELD_W = [1.0, 3.0, 1.0, 1.5, 4.0]; EOS_W = 1.0  # kind/action/level/scope/channel, fixed pre-training
_scache = {}
def s_ids(m, tpl):
    key = (m, tpl)
    if key not in _scache: _scache[key] = s_tok(sender_text(m, tpl), add_special_tokens=False)["input_ids"]
    return _scache[key]

class Adapter(nn.Module):
    def __init__(self, rh, r_norm):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(NQ, SH) * CFG.get("query_scale", 0.02))
        self.proj = nn.Sequential(nn.Linear(SH, 512), nn.GELU(), nn.Linear(512, ZDIM // NQ))
        self.trans = nn.Sequential(nn.Linear(ZDIM, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(),
                                   nn.Linear(512, KSOFT * rh))
        if CFG.get("init_small"):
            with torch.no_grad():
                for m in list(self.proj) + list(self.trans):
                    if isinstance(m, nn.Linear):
                        m.weight.mul_(0.5)
                        if m.bias is not None: m.bias.mul_(0.5)
        self.log_scale = nn.Parameter(torch.tensor(math.log(r_norm * CFG.get("soft_scale", 1.0))))
        self.rh = rh
    def encode(self, msgs, tpl_fn):
        enc = [s_ids(m, tpl_fn(i)) for i, m in enumerate(msgs)]
        Bn = len(msgs); L = max(len(e) for e in enc)
        ids = torch.zeros(Bn, L, dtype=torch.long); mask = torch.zeros(Bn, L + NQ, dtype=torch.long)
        for i, e in enumerate(enc):
            ids[i, L - len(e):] = torch.tensor(e); mask[i, L - len(e):] = 1
        ids, mask = ids.to(dev), mask.to(dev)
        with torch.no_grad(): temb = s_emb(ids)
        q = self.queries.unsqueeze(0).expand(Bn, NQ, SH)
        inp = torch.cat([temb, q.to(temb.dtype)], 1)
        out = sender(inputs_embeds=inp, attention_mask=mask, output_hidden_states=True)
        h = torch.nan_to_num(out.hidden_states[-1][:, -NQ:, :].float(), nan=0.0, posinf=30.0, neginf=-30.0).clamp(-30, 30)
        zz = self.proj(h)
        return (zz if CFG.get("no_tanh") else torch.tanh(zz)).view(Bn, ZDIM)
    def soft(self, z):
        y = self.trans(z).view(-1, KSOFT, self.rh).float()
        return (F.normalize(y, dim=-1) * torch.exp(self.log_scale.clamp(-2.0, 1.0))).to(torch.float32 if CFG.get('fp32') else torch.float16)

def mask_prefix(z, p):
    if p >= ZDIM: return z
    m = torch.zeros(ZDIM, device=dev); m[:p] = 1.0
    return z * m

class Receiver:
    def __init__(self, rid):
        self.id = rid; self.tok = AutoTokenizer.from_pretrained(rid)
        self.model = AutoModelForCausalLM.from_pretrained(rid, torch_dtype=torch.float16).to(dev).eval()
        for p in self.model.parameters(): p.requires_grad_(False)
        self.rh = self.model.config.hidden_size; self.emb = self.model.get_input_embeddings()
        with torch.no_grad(): self.norm = self.emb.weight.float().norm(dim=-1).mean().item()
        self.prompt = self.tok("Decode the agent message. Reply with: kind action level scope channel.\nMessage:",
                               add_special_tokens=False)["input_ids"]
        self._acache = {}
    def answers(self, msgs):
        out = []
        for m in msgs:
            if m not in self._acache:
                eos = [self.tok.eos_token_id] if self.tok.eos_token_id is not None else []
                self._acache[m] = self.tok(" " + " ".join(fields(m)), add_special_tokens=False)["input_ids"] + eos
            out.append(self._acache[m])
        return out
    def answer_weights(self, msgs):
        """Per-token weights via prefix tokenization spans: tokens of
        " f0", " f0 f1", ... partition the answer; span j gets FIELD_W[j], EOS gets EOS_W."""
        out = []
        for m in msgs:
            f = fields(m); ans = self.answers([m])[0]
            bounds = []
            for j in range(5):
                bounds.append(len(self.tok(" " + " ".join(f[:j+1]), add_special_tokens=False)["input_ids"]))
            w = []
            for pos in range(len(ans)):
                if pos == len(ans) - 1 and self.tok.eos_token_id is not None and ans[pos] == self.tok.eos_token_id:
                    w.append(EOS_W); continue
                j = next((j for j in range(5) if pos < bounds[j]), 4)
                w.append(FIELD_W[j])
            out.append(w)
        return out
    def span_check(self, msgs):
        rows = []
        for m in msgs:
            f = fields(m); ans = self.answers([m])[0]; w = self.answer_weights([m])[0]
            bounds = [len(self.tok(" " + " ".join(f[:j+1]), add_special_tokens=False)["input_ids"]) for j in range(5)]
            spans = []
            prev = 0
            for j in range(5):
                spans.append({"field": f[j], "weight": FIELD_W[j],
                              "tokens": self.tok.convert_ids_to_tokens(ans[prev:bounds[j]])})
                prev = bounds[j]
            rows.append({"want": " ".join(f), "answer_tokens": self.tok.convert_ids_to_tokens(ans),
                         "weights": w, "spans": spans,
                         "partition_ok": bounds[-1] == len(ans) - 1 and all(bounds[j] > (bounds[j-1] if j else 0) for j in range(5))})
        return rows
    def loss(self, soft, msgs, weighted=False):
        ans = self.answers(msgs); Bn = len(msgs); P = len(self.prompt)
        L = max(len(a) for a in ans)
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else (self.tok.eos_token_id or 0)
        ids = torch.full((Bn, P + L), pad, dtype=torch.long)
        mask = torch.zeros(Bn, KSOFT + P + L, dtype=torch.long)
        tgt = torch.full((Bn, L), -100, dtype=torch.long)
        for i, a in enumerate(ans):
            ids[i, :P] = torch.tensor(self.prompt); ids[i, P:P+len(a)] = torch.tensor(a)
            mask[i, :KSOFT + P + len(a)] = 1; tgt[i, :len(a)] = torch.tensor(a)
        ids, mask, tgt = ids.to(dev), mask.to(dev), tgt.to(dev)
        with torch.no_grad(): temb = self.emb(ids)
        if CFG.get("fp32"):
            # FIX v2: only last L+1 logits needed (slice below = first L of
            # them); avoids full-seq FP32 logits. Math identical.
            try:
                out = self.model(inputs_embeds=torch.cat([soft, temb], 1),
                                 attention_mask=mask, logits_to_keep=L + 1)
                logits = out.logits[:, :L, :].float()
            except (TypeError, ValueError):
                out = self.model(inputs_embeds=torch.cat([soft, temb], 1), attention_mask=mask)
                logits = out.logits[:, KSOFT + P - 1:KSOFT + P - 1 + L, :].float()
            logits = torch.nan_to_num(logits, nan=0.0, posinf=30.0, neginf=-30.0)
            logits.clamp_(-30, 30)  # in-place on fresh tensor, same values
        else:
            out = self.model(inputs_embeds=torch.cat([soft, temb], 1), attention_mask=mask)
            logits = out.logits[:, KSOFT + P - 1:KSOFT + P - 1 + L, :].float()
            logits = torch.nan_to_num(logits, nan=0.0, posinf=30.0, neginf=-30.0).clamp(-30, 30)
        if not weighted:
            return F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=-100)
        aw = self.answer_weights(msgs)
        wgt = torch.zeros((Bn, L), dtype=torch.float32)
        for i, w in enumerate(aw): wgt[i, :len(w)] = torch.tensor(w)
        wgt = wgt.to(dev)
        per = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1),
                              ignore_index=-100, reduction="none").view(Bn, L)
        return (per * wgt).sum() / wgt.sum().clamp(min=1.0)
    @torch.no_grad()
    def eval_latent(self, ad, n=512, mode="z", seed=99, prefix=64):
        rng = random.Random(seed); msgs = [sample(rng, True) for _ in range(n)]
        exact = 0; field = [0]*5; per = {k: [0, 0] for k in KINDS}; samples = []
        for s in range(0, n, 32):
            batch = msgs[s:s+32]
            z = mask_prefix(ad.encode(batch, lambda i: 3), prefix)
            if mode == "null": z = torch.zeros_like(z)
            if mode == "shuffle": z = z[torch.randperm(len(batch), device=dev)]
            soft = ad.soft(z)
            gen = [[] for _ in batch]; done = [False] * len(batch)
            eos = self.tok.eos_token_id
            for _ in range(14):  # EOS-truncation fix: stop at first EOS (scale-leg eval bug)
                seqs = [self.prompt + gen[i] for i in range(len(batch))]
                L = max(len(x) for x in seqs)
                pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else (self.tok.eos_token_id or 0)
                ids = torch.full((len(batch), L), pad, dtype=torch.long)
                mask = torch.zeros(len(batch), KSOFT + L, dtype=torch.long)
                for i, x in enumerate(seqs): ids[i, :len(x)] = torch.tensor(x); mask[i, :KSOFT+len(x)] = 1
                ids, mask = ids.to(dev), mask.to(dev)
                with torch.no_grad(): temb = self.emb(ids)
                out = self.model(inputs_embeds=torch.cat([soft, temb], 1), attention_mask=mask)
                for i in range(len(batch)):
                    if done[i]:
                        gen[i].append(eos or 0); continue
                    t = int(out.logits[i, KSOFT + len(seqs[i]) - 1].argmax())
                    gen[i].append(t)
                    if t == eos: done[i] = True
                if all(done): break
            for i, m in enumerate(batch):
                toks = gen[i][:gen[i].index(eos)] if eos in gen[i] else gen[i]
                txt = self.tok.decode(toks, skip_special_tokens=True).strip().split("\n")[0].strip()
                want = " ".join(fields(m)); ok = txt == want; exact += ok
                per[KINDS[m[0]]][1] += 1; per[KINDS[m[0]]][0] += ok
                wf, gf = want.split(), txt.split()
                for j in range(5):
                    if j < len(gf) and gf[j] == wf[j]: field[j] += 1
                if len(samples) < 6: samples.append({"want": want, "got": txt})
        return {"n": n, "exact_n": exact, "exact": round(exact/n, 4),
                "field_acc": [round(f/n, 4) for f in field],
                "per_kind_exact": {k: round(v[0]/max(v[1],1), 4) for k, v in per.items()},
                "samples": samples}
    @torch.no_grad()
    def eval_text(self, n=256, seed=99):
        """Valid text baseline: few-shot extraction, no soft prefix, chat-free plain format."""
        rng = random.Random(seed); msgs = [sample(rng, True) for _ in range(n)]
        shot_rng = random.Random(4242); shots = [sample(shot_rng, False) for _ in range(4)]
        prefix = "Extract the five fields from each agent message. Reply with only: kind action level scope channel\n"
        for sm in shots:
            prefix += f"Message: {sender_text(sm, 3)}\nReply: {' '.join(fields(sm))}\n"
        exact = 0; field = [0]*5; samples = []
        for s in range(0, n, 16):
            batch = msgs[s:s+16]
            prompts = [prefix + f"Message: {sender_text(m, 3)}\nReply:" for m in batch]
            enc = self.tok(prompts, return_tensors="pt", padding=True, padding_side="left").to(dev)
            out = self.model.generate(**enc, max_new_tokens=14, do_sample=False,
                                      pad_token_id=self.tok.eos_token_id)
            for i, m in enumerate(batch):
                txt = self.tok.decode(out[i][enc["input_ids"].shape[1]:], skip_special_tokens=True)
                txt = txt.strip().split("\n")[0].strip()
                want = " ".join(fields(m)); ok = txt == want; exact += ok
                wf, gf = want.split(), txt.split()
                for j in range(5):
                    if j < len(gf) and gf[j] == wf[j]: field[j] += 1
                if len(samples) < 6: samples.append({"want": want, "got": txt})
        return {"n": n, "exact_n": exact, "exact": round(exact/n, 4),
                "field_acc": [round(f/n, 4) for f in field], "samples": samples,
                "format": "4-shot extraction, unseen phrasing tpl3, no soft prefix"}

# ===== seedrobust probe (prereg 2026-12-31) =====
VARIANTS = [
 ("soft_tenth", {"soft_scale": 0.1}),
 ("soft_thirtieth", {"soft_scale": 0.03}),
 ("fp32_baseline", {"fp32": True}),
 ("fp32_no_tanh", {"fp32": True, "no_tanh": True}),
]
def probe(name, cfg, seed, steps=300):
    global PWEIGHTS
    CFG.clear(); CFG.update(cfg)
    PWEIGHTS = cfg.get("pweights", [1,1,2,3,9])
    lr = cfg.get("lr", 8e-4); warmup = cfg.get("warmup", 100); clip = cfg.get("clip", 1.0)
    torch.manual_seed(seed); random.seed(seed)
    ad = Adapter(recv.rh, recv.norm).to(dev); ad.train()
    if "trans_lr_mult" in cfg:
        enc = [ad.queries] + list(ad.proj.parameters())
        dec = list(ad.trans.parameters()) + [ad.log_scale]
        opt = torch.optim.AdamW([{"params": enc, "lr": lr},
                                 {"params": dec, "lr": lr*cfg["trans_lr_mult"]}], weight_decay=0.0)
        base_lrs = [lr, lr*cfg["trans_lr_mult"]]
    else:
        opt = torch.optim.AdamW(ad.parameters(), lr=lr, weight_decay=0.0); base_lrs = [lr]
    def frac(step):  # first `steps` of 2400-step Arm A schedule
        if step < warmup: return (step+1)/warmup
        t = (step-warmup)/max(2400-warmup, 1)
        return 0.1 + 0.9*0.5*(1+math.cos(math.pi*t))
    rng = random.Random(seed+1); losses = []; diag = {}; t0 = time.time(); nonfinite = 0
    for step in range(steps):
        for g, bl in zip(opt.param_groups, base_lrs): g["lr"] = bl*frac(step)
        msgs = [sample(rng, False) for _ in range(64)]
        tpls = [rng.randrange(3) for _ in range(64)]
        pfx = rng.choices(PREFIXES, weights=PWEIGHTS)[0]
        z = mask_prefix(ad.encode(msgs, lambda i, t=tpls: t[i]), pfx)
        soft = ad.soft(z)
        loss = recv.loss(soft, msgs, weighted=False)
        if not torch.isfinite(loss):
            nonfinite += 1; opt.zero_grad(); losses.append(99.0); continue
        opt.zero_grad(); loss.backward()
        if step in (0, 10, 50, 100, 299):
            def gn(params):
                s = sum(float(p.grad.float().norm())**2 for p in params if p.grad is not None)
                return round(s**0.5, 5)
            diag[str(step)] = {"loss": round(loss.item(),4),
              "grad_queries": gn([ad.queries]), "grad_proj": gn(ad.proj.parameters()),
              "grad_trans": gn(ad.trans.parameters()), "grad_logscale": gn([ad.log_scale]),
              "z_std": round(float(z.std()),4), "z_absmean": round(float(z.abs().mean()),4),
              "z_sat_frac": round(float((z.abs()>0.95).float().mean()),4),
              "soft_norm": round(float(soft.float().norm(dim=-1).mean()),4),
              "log_scale": round(float(ad.log_scale),4)}
        gn_total = torch.nn.utils.clip_grad_norm_(ad.parameters(), clip)
        if torch.isfinite(gn_total): opt.step()
        losses.append(round(loss.item(),4))
    mean_tail = round(sum(losses[250:300])/50, 4)
    ad.eval(); ev = recv.eval_latent(ad, n=256)
    out = {"variant": name, "cfg": cfg, "seed": seed, "steps": steps,
           "loss_first10_mean": round(sum(losses[:10])/10,4),
           "loss_step99": losses[99], "loss_step199": losses[199],
           "mean_loss_250_300": mean_tail, "escape": mean_tail < 3.0,
           "eval256": {"exact_n": ev["exact_n"], "exact": ev["exact"], "field_acc": ev["field_acc"]},
           "diag": diag, "losses": losses, "nonfinite": nonfinite,
           "seconds": round(time.time()-t0,1)}
    bank(f"probe_{name}_s{seed}", {k: v for k, v in out.items() if k != "losses"})
    print("PROBE", name, seed, "mean_tail", mean_tail, "escape", out["escape"],
          "eval256", ev["exact_n"], flush=True)
    del ad; gc.collect(); torch.cuda.empty_cache()
    return out

try:
    t0 = time.time(); recv = Receiver("HuggingFaceTB/SmolLM2-360M-Instruct")
    bank("load", {"receiver": recv.id, "rh": recv.rh, "load_s": round(time.time()-t0,1)})
    cfgmap = dict(VARIANTS); allres = []
    for name in ("soft_tenth", "soft_thirtieth"):
        for s in (777, 999):
            allres.append(probe(name, cfgmap[name], s))
    # cast frozen models to FP32 for fp32 variants (after FP16 probes)
    # FIX v2 (v1 OOM 14.50/14.56GiB at fp32 logits): gradient checkpointing
    # on frozen sender+receiver (math identical, recompute activations),
    # cache clear, peak reset so final peak = FP32 phase. bs/steps unchanged.
    fp16_peak = round(torch.cuda.max_memory_allocated()/2**30, 2)
    gc.collect(); torch.cuda.empty_cache()
    sender.float(); recv.model.float()
    for m in (sender, recv.model):
        m.config.use_cache = False
        m.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    bank("cast_fp32", {"sender_dtype": str(next(sender.parameters()).dtype),
                       "recv_dtype": str(next(recv.model.parameters()).dtype),
                       "fp16_peak_gib": fp16_peak,
                       "grad_checkpointing": True,
                       "vram_alloc_gib": round(torch.cuda.memory_allocated()/2**30,2)})
    for s in (777, 999):
        allres.append(probe("fp32_baseline", cfgmap["fp32_baseline"], s))
    fb = [r for r in allres if r["variant"] == "fp32_baseline"]
    if all(r["escape"] for r in fb):
        for s in (123, 20261230, 31337):
            allres.append(probe("fp32_baseline", cfgmap["fp32_baseline"], s))
    else:
        for s in (777, 999):
            allres.append(probe("fp32_no_tanh", cfgmap["fp32_no_tanh"], s))
        fn = [r for r in allres if r["variant"] == "fp32_no_tanh"]
        if all(r["escape"] for r in fn):
            for s in (123, 20261230, 31337):
                allres.append(probe("fp32_no_tanh", cfgmap["fp32_no_tanh"], s))
    scored = []
    for name, cfg in VARIANTS:
        rs = [r for r in allres if r["variant"] == name]
        if not rs: continue
        scored.append({"variant": name, "escapes": sum(r["escape"] for r in rs),
                       "n_seeds": len(rs),
                       "mean_tail_avg": round(sum(r["mean_loss_250_300"] for r in rs)/len(rs),4),
                       "cfg": cfg})
    scored.sort(key=lambda d: (-d["escapes"], d["mean_tail_avg"]))
    bank("winner4", {"scored": scored, "winner": scored[0]})
except Exception as e:
    bank("error", {"error": repr(e), "tb": traceback.format_exc()[-3000:]})
bank("final", {"vram_peak_gib": round(torch.cuda.max_memory_allocated()/2**30,2)})
print("ALL_DONE", flush=True)
