#!/usr/bin/env python3
"""Neuralese v2 SCALE3 (prereg amendment 2026-12-30 23:17 HKT, BEFORE training).
LEG A seed-2: EXACT Arm A recipe, only training seed 20261230 -> 777.
  Qwen3-0.6B frozen -> 64D tanh z -> 16 soft embeddings -> SmolLM2-360M-Instruct
  FP16 T4, 2400 steps bs64 lr 8e-4 cosine (100 warmup, floor 10%),
  prefix weights [1,1,2,3,9] over 4/8/16/32/64D, corrected-EOS eval only
  (truncate at first EOS, stop generation early), test seed 99 n=512,
  null/shuffle n=256, bandwidth 4/8/16/32/64D n=256.
LEG B continue: low-LR continue from banked Arm A adapter
  (/content/adapter_armA.pt, sha256 e78b6a60f1c0ac3a624277f2fa07c38e43db545ec25dd9d2f0d025e4354eb7cd;
  if missing/hash mismatch, regenerate Arm A seed-1 exact recipe in-session and state it).
  FIXED BEFORE TRAINING: peak lr 1.5e-4 cosine (50 warmup, floor 10%), bs64,
  cap 1200 steps, prefix weights original [1,1,2,3,9], data/init seed 20261231,
  field-token loss weights kind=1.0 action=3.0 level=1.0 scope=1.5 channel=4.0 EOS=1.0
  (channel highest: collapsed in scale2; action second: Arm A bottleneck .615).
  Token->field mapping via prefix tokenization spans, verified on samples in log/results.
  Checkpoint every 200 steps, selection on VALIDATION n=256 seed 12345
  (distinct from test seed 99; step-0 init included as candidate),
  stop after 3 checkpoints with no validation exact improvement, or cap.
  Final test n=512 seed 99 for selected AND final checkpoint;
  controls/bandwidth at selected. Bars U1-U5 + S3>=50% carried, not re-barred.
FP16 only, never BF16. Banks results_scale3.json after every phase/checkpoint."""
import json, math, os, random, time, traceback, gc
random.seed(20261230)
import torch as _t; _t.manual_seed(20261230)
OUT = "/content/results_scale3.json"; R = {"phases": {}, "started": time.time(), "lane": "scale3",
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
        self.queries = nn.Parameter(torch.randn(NQ, SH) * 0.02)
        self.proj = nn.Sequential(nn.Linear(SH, 512), nn.GELU(), nn.Linear(512, ZDIM // NQ))
        self.trans = nn.Sequential(nn.Linear(ZDIM, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(),
                                   nn.Linear(512, KSOFT * rh))
        self.log_scale = nn.Parameter(torch.tensor(math.log(r_norm)))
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
        inp = torch.cat([temb, q.to(torch.float16)], 1)
        out = sender(inputs_embeds=inp, attention_mask=mask, output_hidden_states=True)
        h = torch.nan_to_num(out.hidden_states[-1][:, -NQ:, :].float(), nan=0.0, posinf=30.0, neginf=-30.0).clamp(-30, 30)
        return torch.tanh(self.proj(h)).view(Bn, ZDIM)
    def soft(self, z):
        y = self.trans(z).view(-1, KSOFT, self.rh).float()
        return (F.normalize(y, dim=-1) * torch.exp(self.log_scale.clamp(-2.0, 1.0))).to(torch.float16)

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

def train(name, recv, steps, bs, lr, seed, warmup=100, init_path=None, weighted=False,
          ckpt_at=(), ckpt_every=None, val_seed=None, save_final=None, save_best=None, save_last=None):
    """Generic loop. If ckpt_every+val_seed: validation-selected best (init = step0 candidate),
    plateau stop after 3 ckpts with no val exact improvement. Else ckpt_at evals are diagnostic
    (test-seed n=256, as in original Arm A) and final adapter is the headline."""
    torch.manual_seed(seed); random.seed(seed)
    ad = Adapter(recv.rh, recv.norm).to(dev)
    if init_path:
        ad.load_state_dict(torch.load(init_path, map_location=dev))
        print(name, "init loaded from", init_path, flush=True)
    if save_last: torch.save(ad.state_dict(), save_last)
    if save_final: torch.save(ad.state_dict(), save_final)
    opt = torch.optim.AdamW(ad.parameters(), lr=lr, weight_decay=0.0)
    def lr_at(step):
        if step < warmup: return lr * (step + 1) / warmup
        t = (step - warmup) / max(steps - warmup, 1)
        return lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t)))
    rng = random.Random(seed + 1); hist = []; nonfinite = 0; t0 = time.time()
    ckpts = {}; best_exact_n = -1; best_step = None; stale = 0; stop_reason = "cap"; steps_done = 0
    if ckpt_every and val_seed is not None:
        ad.eval(); ev0 = recv.eval_latent(ad, n=256, seed=val_seed); ad.train()
        ckpts["0"] = ev0; best_exact_n = ev0["exact_n"]; best_step = 0
        if save_best: torch.save(ad.state_dict(), save_best)
        bank(f"{name}_ckpt_0_val", {"val256": ev0, "note": "init candidate for selection"})
        print(name, "ckpt 0 val exact256", ev0["exact_n"], flush=True)
    for step in range(steps):
        steps_done = step + 1
        for g in opt.param_groups: g["lr"] = lr_at(step)
        msgs = [sample(rng, False) for _ in range(bs)]
        tpls = [rng.randrange(3) for _ in range(bs)]
        pfx = rng.choices(PREFIXES, weights=PWEIGHTS)[0]
        z = mask_prefix(ad.encode(msgs, lambda i, t=tpls: t[i]), pfx)
        loss = recv.loss(ad.soft(z), msgs, weighted=weighted)
        if not torch.isfinite(loss):
            nonfinite += 1; opt.zero_grad(); continue
        opt.zero_grad(); loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(ad.parameters(), 1.0)
        if torch.isfinite(gn): opt.step()
        if step % 250 == 0 or step == steps - 1:
            hist.append({"step": step, "loss": round(loss.item(), 4)})
            print(name, hist[-1], f"{round(time.time()-t0)}s", flush=True)
        is_ckpt = (step + 1) in set(ckpt_at) or (ckpt_every and (step + 1) % ckpt_every == 0)
        if is_ckpt:
            ad.eval()
            if ckpt_every and val_seed is not None:
                ev = recv.eval_latent(ad, n=256, seed=val_seed)
                ckpts[str(step + 1)] = ev
                bank(f"{name}_ckpt_{step+1}_val", {"val256": ev, "loss_hist_tail": hist[-3:]})
                if save_last: torch.save(ad.state_dict(), save_last)
                if ev["exact_n"] > best_exact_n:
                    best_exact_n = ev["exact_n"]; best_step = step + 1; stale = 0
                    if save_best: torch.save(ad.state_dict(), save_best)
                else:
                    stale += 1
                print(name, "ckpt", step+1, "val exact256", ev["exact_n"], "best", best_exact_n, "@", best_step, "stale", stale, flush=True)
                ad.train()
                if stale >= 3:
                    stop_reason = "plateau_3_ckpts_no_val_improvement"; break
            else:
                ev = recv.eval_latent(ad, n=256)  # diagnostic, seed 99 as original Arm A ckpts
                ckpts[str(step + 1)] = ev
                bank(f"{name}_ckpt_{step+1}", {"eval256": ev, "loss_hist_tail": hist[-3:]})
                if save_final: torch.save(ad.state_dict(), save_final)
                print(name, "ckpt", step+1, "exact256", ev["exact_n"], flush=True)
                ad.train()
    secs = round(time.time() - t0, 1)
    if save_final: torch.save(ad.state_dict(), save_final)
    if save_last: torch.save(ad.state_dict(), save_last)
    bank(f"{name}_train", {"receiver": recv.id, "steps_cap": steps, "steps_done": steps_done, "bs": bs,
      "examples": steps_done*bs, "lr_peak": lr, "warmup": warmup, "seed": seed, "weighted_loss": weighted,
      "init_path": init_path, "seconds": secs, "nonfinite_skips": nonfinite, "stop_reason": stop_reason,
      "best_val_ckpt_step": best_step, "best_val_exact_n256": (best_exact_n if best_step is not None else None),
      "hist": hist,
      "ckpt_evals": {k: {"exact": v["exact"], "exact_n": v["exact_n"], "n": v["n"],
      "field_acc": v["field_acc"]} for k, v in ckpts.items()},
      "vram_peak_gib": round(torch.cuda.max_memory_allocated()/2**30, 2)})
    return ad, best_step, steps_done, stop_reason

def controls(recv, ad, tag):
    bank(f"{tag}_null", recv.eval_latent(ad, n=256, mode="null"))
    bank(f"{tag}_shuffle", recv.eval_latent(ad, n=256, mode="shuffle"))
    curve = {}
    for pfx in PREFIXES:
        r = recv.eval_latent(ad, n=256, prefix=pfx)
        curve[str(pfx)] = {"exact": r["exact"], "exact_n": r["exact_n"], "field_acc": r["field_acc"]}
    bank(f"{tag}_bandwidth", curve)
    return curve

results = {}
try:
    t0 = time.time(); recv = Receiver("HuggingFaceTB/SmolLM2-360M-Instruct")
    bank("load", {"receiver": recv.id, "rh": recv.rh, "load_s": round(time.time()-t0, 1),
                   "vram_gib": round(torch.cuda.max_memory_allocated()/2**30, 2)})
    # span-mapping verification on held-out samples (before any weighted training)
    vrng = random.Random(12345); vmsgs = [sample(vrng, True) for _ in range(4)]
    bank("span_check", {"rows": recv.span_check(vmsgs),
                        "field_weights": FIELD_W, "eos_weight": EOS_W})
    # ---- LEG A: exact Arm A recipe, seed 777 ----
    adA2, _, doneA, _ = train("legA_seed2", recv, steps=2400, bs=64, lr=8e-4, seed=777,
                              warmup=100, ckpt_at={750, 1500, 2250},
                              save_final="/content/adapter_scale3_seed2.pt")
    evA2 = recv.eval_latent(adA2, n=512); results["seed2"] = evA2
    bank("legA_seed2_eval512", dict(evA2, steps_done=doneA,
         delta_vs_armA_exact_pts=round(100*(evA2["exact"]-187/512), 2),
         field_delta_vs_armA=[round(a-b,4) for a,b in zip(evA2["field_acc"],[0.998,0.615,0.916,0.785,0.838])]))
    controls(recv, adA2, "legA_seed2")
    del adA2; gc.collect(); torch.cuda.empty_cache()
    # ---- LEG B: channel/action-weighted low-LR continue from banked Arm A ----
    import hashlib
    init_path = "/content/adapter_armA.pt"; expect = "e78b6a60f1c0ac3a624277f2fa07c38e43db545ec25dd9d2f0d025e4354eb7cd"
    sha = None
    if os.path.exists(init_path):
        sha = hashlib.sha256(open(init_path, "rb").read()).hexdigest()
    bank("legB_init_check", {"path": init_path, "exists": os.path.exists(init_path),
                             "sha256": sha, "expected_sha256": expect, "match": sha == expect})
    if sha != expect:
        bank("legB_init_regen", {"note": "banked Arm A adapter missing/hash mismatch; regenerating Arm A seed-1 exact recipe in-session"})
        adR, _, _, _ = train("legB_regen_armA", recv, steps=2400, bs=64, lr=8e-4, seed=20261230,
                             warmup=100, ckpt_at=set(), save_final="/content/adapter_armA_regen.pt")
        bank("legB_regen_eval512", recv.eval_latent(adR, n=512))
        del adR; gc.collect(); torch.cuda.empty_cache()
        init_path = "/content/adapter_armA_regen.pt"
    adB, best_step, doneB, stopB = train("legB_cont", recv, steps=1200, bs=64, lr=1.5e-4,
                              seed=20261231, warmup=50, init_path=init_path, weighted=True,
                              ckpt_every=200, val_seed=12345,
                              save_best="/content/adapter_scale3_cont_best.pt",
                              save_last="/content/adapter_scale3_cont_last.pt")
    # selected (best val) adapter
    adBest = Adapter(recv.rh, recv.norm).to(dev)
    adBest.load_state_dict(torch.load("/content/adapter_scale3_cont_best.pt", map_location=dev)); adBest.eval()
    evBest = recv.eval_latent(adBest, n=512); results["cont_best"] = evBest
    bank("legB_cont_best_eval512", dict(evBest, selected_ckpt_step=best_step, steps_done=doneB,
         stop_reason=stopB, selection="validation n=256 seed12345, init step0 candidate",
         delta_vs_armA_exact_pts=round(100*(evBest["exact"]-187/512), 2),
         field_delta_vs_armA=[round(a-b,4) for a,b in zip(evBest["field_acc"],[0.998,0.615,0.916,0.785,0.838])]))
    evLast = recv.eval_latent(adB, n=512); results["cont_last"] = evLast
    bank("legB_cont_last_eval512", dict(evLast, steps_done=doneB,
         same_ckpt_as_selected=(doneB == best_step),
         delta_vs_armA_exact_pts=round(100*(evLast["exact"]-187/512), 2),
         field_delta_vs_armA=[round(a-b,4) for a,b in zip(evLast["field_acc"],[0.998,0.615,0.916,0.785,0.838])]))
    controls(recv, adBest, "legB_cont_best")
    bank("text_baseline", recv.eval_text(n=256))
    del adB, adBest, recv; gc.collect(); torch.cuda.empty_cache()
except Exception as e:
    bank("error", {"error": repr(e), "tb": traceback.format_exc()[-2000:]})
bank("final", {"vram_peak_gib": round(torch.cuda.max_memory_allocated()/2**30, 2),
               "armA_baseline_exact": "187/512=0.3652",
               "seed2_exact": results.get("seed2", {}).get("exact"),
               "cont_best_exact": results.get("cont_best", {}).get("exact"),
               "cont_last_exact": results.get("cont_last", {}).get("exact")})
print("ALL_DONE", flush=True)
