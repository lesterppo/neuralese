#!/usr/bin/env python3
"""Neuralese valavg Leg A adapter averaging/ensembles on Kaggle (2026-12-31). Prereg amendment 2026-12-31; adapters from private dataset input. Device+internet gate before any download."""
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
OUT = "/kaggle/working/results_valavg_a.json"
CFG = {}; R = {"phases": {}, "started": time.time(), "lane": "valavg"}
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

def train_full(name, seed, steps=2400, cfg=None, init_path=None, weighted=False,
               val_select=False, save_path=None):
    global PWEIGHTS
    cfg = cfg or {}
    CFG.clear(); CFG.update(cfg)
    PWEIGHTS = cfg.get("pweights", [1,1,2,3,9])
    lr = cfg.get("lr", 8e-4); warmup = cfg.get("warmup", 100); clip = cfg.get("clip", 1.0)
    torch.manual_seed(seed); random.seed(seed)
    ad = Adapter(recv.rh, recv.norm).to(dev)
    if init_path:
        ad.load_state_dict(torch.load(init_path, map_location=dev)); print(name,"init",init_path,flush=True)
    if "trans_lr_mult" in cfg and not weighted:
        enc = [ad.queries] + list(ad.proj.parameters())
        dec = list(ad.trans.parameters()) + [ad.log_scale]
        opt = torch.optim.AdamW([{"params": enc, "lr": lr},
                                 {"params": dec, "lr": lr*cfg["trans_lr_mult"]}], weight_decay=0.0)
        base_lrs = [lr, lr*cfg["trans_lr_mult"]]
    else:
        opt = torch.optim.AdamW(ad.parameters(), lr=lr, weight_decay=0.0); base_lrs = [lr]
    def frac(step):
        if step < warmup: return (step+1)/warmup
        t = (step-warmup)/max(steps-warmup, 1)
        return 0.1 + 0.9*0.5*(1+math.cos(math.pi*t))
    rng = random.Random(seed+1); losses = []; t0 = time.time(); nonfinite = 0
    best_val = -1; best_step = None; stale = 0; stop = "cap"; done = 0
    if val_select:
        ad.eval(); ev0 = recv.eval_latent(ad, n=256, seed=12345); ad.train()
        best_val = ev0["exact_n"]; best_step = 0
        torch.save(ad.state_dict(), "/kaggle/working/adapter_sr_cont_best.pt")
        bank(name+"_ckpt0_val", ev0)
    for step in range(steps):
        done = step+1
        for g, bl in zip(opt.param_groups, base_lrs): g["lr"] = bl*frac(step)
        msgs = [sample(rng, False) for _ in range(64)]
        tpls = [rng.randrange(3) for _ in range(64)]
        pfx = rng.choices(PREFIXES, weights=PWEIGHTS)[0]
        z = mask_prefix(ad.encode(msgs, lambda i, t=tpls: t[i]), pfx)
        loss = recv.loss(ad.soft(z), msgs, weighted=weighted)
        if not torch.isfinite(loss):
            nonfinite += 1; opt.zero_grad(); losses.append(99.0); continue
        opt.zero_grad(); (loss*cfg.get('loss_scale',1.0)).backward()
        if cfg.get('grad_nan_zero'):
            for pp in ad.parameters():
                if pp.grad is not None: pp.grad.nan_to_num_()
        gn = torch.nn.utils.clip_grad_norm_(ad.parameters(), clip)
        if torch.isfinite(gn): opt.step()
        losses.append(round(loss.item(),4))
        if step % 250 == 0: print(name, step, losses[-1], round(time.time()-t0),"s",flush=True)
        if val_select and (step+1) % 200 == 0:
            ad.eval(); ev = recv.eval_latent(ad, n=256, seed=12345); ad.train()
            bank(f"{name}_ckpt{step+1}_val", ev)
            torch.save(ad.state_dict(), "/kaggle/working/adapter_sr_cont_last.pt")
            if ev["exact_n"] > best_val:
                best_val = ev["exact_n"]; best_step = step+1; stale = 0
                torch.save(ad.state_dict(), "/kaggle/working/adapter_sr_cont_best.pt")
            else: stale += 1
            print(name,"val ckpt",step+1,ev["exact_n"],"best",best_val,best_step,"stale",stale,flush=True)
            if stale >= 3: stop = "plateau"; break
    if save_path: torch.save(ad.state_dict(), save_path)
    info = {"seed": seed, "steps_done": done, "cfg": cfg, "weighted": weighted,
            "loss_first10_mean": round(sum(losses[:10])/10,4),
            "mean_loss_last50": round(sum(losses[-50:])/50,4),
            "losses_every250": losses[::250], "nonfinite": nonfinite,
            "seconds": round(time.time()-t0,1), "stop": stop,
            "best_val_step": best_step, "best_val_n256": best_val if val_select else None}
    bank(name+"_train", info)
    return ad, info

def load_ad(path):
    CFG.clear(); CFG.update(WINNER_CFG)
    ad = Adapter(recv.rh, recv.norm).to(dev)
    ad.load_state_dict(torch.load(path, map_location=dev)); ad.eval(); return ad


WINNER_NAME = "fp32_no_tanh"
WINNER_CFG = {"fp32": True, "no_tanh": True}

# ===== Leg A: adapter averaging + logit ensembles (eval only) =====
# Prereg amendment 2026-12-31 validation selection + adapter averaging.
# Selection (top3, best arm) on val seed12345 n256 ONLY; test seed99 n512 once/arm.
import hashlib, glob
SEEDS = [20261230, 777, 123, 999, 31337]
EXPECTED_SHA = {
 123: "8f158c892e594a4f2308c60f46c96605a8a647549be6dbca421d2ca9a6837635",
 20261230: "476993a059536d925000ae2f242c3b82cc1e9c56d54d1b8e3f0e2fccdf215088",
 777: "fb20ff9f8d045f676cc0b555cac3da949dd27c9c813d1bd0517957c9181123f0",
 31337: "f691a56e7295cc3fcc96e5c84120e0c3cb581e6389cafe5c79fe21b60883318b",
 999: "f1a25194cf1ef20c113a7909e99db8e358e5c9495478b2fdf5f67238b7597a5e"}
ORIG_TEST = {20261230: 126, 777: 82, 123: 262, 999: 120, 31337: 5}

def find_adapter(seed):
    hits = glob.glob(f"/kaggle/input/**/adapter_sr_s{seed}.pt", recursive=True)
    assert len(hits) == 1, (seed, hits)
    return hits[0]

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""): h.update(chunk)
    return h.hexdigest()

def adapter_from_sd(sd):
    CFG.clear(); CFG.update(WINNER_CFG)
    ad = Adapter(recv.rh, recv.norm).to(dev)
    ad.load_state_dict({k: v.to(dev) for k, v in sd.items()}); ad.eval(); return ad

def avg_sd(sds, mode):
    """Average state_dicts in FP32. mode: uniform|trimmed|sign_aware.
    sign_aware (TIES-style per prereg): per coordinate, if >=3/5 adapters
    agree in sign with the mean, average only the agreeing adapters;
    otherwise use the plain mean."""
    out = {}
    for k in sds[0]:
        stack = torch.stack([sd[k].float() for sd in sds])  # [n, ...] CPU FP32
        if mode == "uniform":
            out[k] = stack.mean(0)
        elif mode == "trimmed":
            srt, _ = torch.sort(stack, dim=0)
            out[k] = srt[1:-1].mean(0)  # drop per-coordinate min/max of 5
        elif mode == "sign_aware":
            mean = stack.mean(0)
            agree = (torch.sign(stack) == torch.sign(mean).unsqueeze(0))
            cnt = agree.sum(0)
            agree_mean = (stack * agree).sum(0) / cnt.clamp(min=1)
            out[k] = torch.where(cnt >= 3, agree_mean, mean)
        else:
            raise ValueError(mode)
    return out

@torch.no_grad()
def eval_ensemble(ads, n=512, seed=99, bs=16):
    """Greedy generation; next-token score = mean log-prob across adapters.
    Each adapter encodes the message and supplies its own soft prefix;
    receiver is shared. EOS-truncation identical to eval_latent."""
    rng = random.Random(seed); msgs = [sample(rng, True) for _ in range(n)]
    exact = 0; field = [0]*5; per = {k: [0, 0] for k in KINDS}; samples = []
    for s in range(0, n, bs):
        batch = msgs[s:s+bs]
        softs = []
        for ad in ads:
            z = mask_prefix(ad.encode(batch, lambda i: 3), 64)
            softs.append(ad.soft(z))
        gen = [[] for _ in batch]; done = [False] * len(batch)
        eos = recv.tok.eos_token_id
        for _ in range(14):
            seqs = [recv.prompt + gen[i] for i in range(len(batch))]
            L = max(len(x) for x in seqs)
            pad = recv.tok.pad_token_id if recv.tok.pad_token_id is not None else (eos or 0)
            ids = torch.full((len(batch), L), pad, dtype=torch.long)
            mask = torch.zeros(len(batch), KSOFT + L, dtype=torch.long)
            for i, x in enumerate(seqs): ids[i, :len(x)] = torch.tensor(x); mask[i, :KSOFT+len(x)] = 1
            ids, mask = ids.to(dev), mask.to(dev)
            with torch.no_grad(): temb = recv.emb(ids)
            mean_lp = None
            for soft in softs:
                out = recv.model(inputs_embeds=torch.cat([soft, temb], 1), attention_mask=mask)
                lp = F.log_softmax(out.logits[:, KSOFT + L - 1, :].float(), dim=-1)
                # rows whose seq is shorter than L: position differs; handled below
                mean_lp = lp if mean_lp is None else mean_lp + lp
            # NOTE: seqs can differ in length only after some rows hit EOS
            # (done rows keep appending eos), so unfinished rows all share
            # length = prompt+step. KSOFT+L-1 is correct for unfinished rows.
            mean_lp = mean_lp / len(softs)
            for i in range(len(batch)):
                if done[i]:
                    gen[i].append(eos or 0); continue
                t = int(mean_lp[i].argmax()); gen[i].append(t)
                if t == eos: done[i] = True
            if all(done): break
        for i, m in enumerate(batch):
            toks = gen[i][:gen[i].index(eos)] if eos in gen[i] else gen[i]
            txt = recv.tok.decode(toks, skip_special_tokens=True).strip().split("\n")[0].strip()
            want = " ".join(fields(m)); ok = txt == want; exact += ok
            per[KINDS[m[0]]][1] += 1; per[KINDS[m[0]]][0] += ok
            wf, gf = want.split(), txt.split()
            for j in range(5):
                if j < len(gf) and gf[j] == wf[j]: field[j] += 1
            if len(samples) < 6: samples.append({"want": want, "got": txt})
    return {"n": n, "exact_n": exact, "exact": round(exact/n, 4),
            "field_acc": [round(f/n, 4) for f in field],
            "per_kind_exact": {k: round(v[0]/max(v[1],1), 4) for k, v in per.items()},
            "samples": samples, "ensemble_bs": bs}

try:
    t0 = time.time(); recv = Receiver("HuggingFaceTB/SmolLM2-360M-Instruct")
    sender.float(); recv.model.float()
    for m in (sender, recv.model):
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        m.config.use_cache = False
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    sds = {}; meta = {}
    for s in SEEDS:
        p = find_adapter(s); h = sha256_file(p)
        assert h == EXPECTED_SHA[s], (s, h)
        sd = torch.load(p, map_location="cpu")
        sds[s] = {k: v.float() for k, v in sd.items()}
        meta[str(s)] = {"sha256": h, "bytes": os.path.getsize(p),
                        "orig_test_exact_n512": ORIG_TEST[s]}
    keys = list(sds[SEEDS[0]].keys())
    assert all(list(sds[s].keys()) == keys for s in SEEDS)
    bank("load", {"receiver": recv.id, "cfg": WINNER_CFG, "seeds": SEEDS,
                  "adapters": meta, "load_s": round(time.time()-t0, 1),
                  "state_dict": {k: {"shape": list(sds[SEEDS[0]][k].shape),
                                     "dtype_loaded": str(sds[SEEDS[0]][k].dtype)} for k in keys},
                  "val": {"n": 256, "seed": 12345}, "test": {"n": 512, "seed": 99}})
    # per-seed val
    val = {}
    for s in SEEDS:
        ad = adapter_from_sd(sds[s])
        ev = recv.eval_latent(ad, n=256, seed=12345)
        val[s] = ev["exact_n"]; bank(f"seed{s}_val256", ev)
        del ad; gc.collect(); torch.cuda.empty_cache()
    top3 = sorted(SEEDS, key=lambda s: (-val[s], s))[:3]
    bank("top3_by_val", {"top3": top3, "val_exact_n256": {str(s): val[s] for s in SEEDS},
                         "tie_break": "higher val exact, then smaller seed"})
    arm_sds = {
        "A0_median999": sds[999],
        "A1_uniform_all5": avg_sd([sds[s] for s in SEEDS], "uniform"),
        "A2_uniform_top3": avg_sd([sds[s] for s in top3], "uniform"),
        "A3_trimmed_all5": avg_sd([sds[s] for s in SEEDS], "trimmed"),
        "A4_signaware_all5": avg_sd([sds[s] for s in SEEDS], "sign_aware"),
    }
    arm_val = {}
    for name, sd in arm_sds.items():
        if name != "A0_median999":
            p = f"/kaggle/working/adapter_valavg_{name}.pt"
            torch.save(sd, p)
            bank(name + "_saved", {"file": os.path.basename(p), "bytes": os.path.getsize(p),
                                   "sha256": sha256_file(p)})
        ad = adapter_from_sd(sd)
        ev = recv.eval_latent(ad, n=256, seed=12345)
        arm_val[name] = ev["exact_n"]; bank(name + "_val256", ev)
        ev = recv.eval_latent(ad, n=512, seed=99)
        bank(name + "_test512", ev)
        del ad; gc.collect(); torch.cuda.empty_cache()
    # ensembles
    for name, members in [("A5_ensemble_all5", SEEDS), ("A6_ensemble_top3", top3)]:
        ads = [adapter_from_sd(sds[s]) for s in members]
        bank(name + "_members", {"members": members})
        bank(name + "_val256", eval_ensemble(ads, n=256, seed=12345))
        bank(name + "_test512", eval_ensemble(ads, n=512, seed=99))
        del ads; gc.collect(); torch.cuda.empty_cache()
    # controls on best single-adapter averaging arm (A1-A4) by val
    avg_arms = ["A1_uniform_all5", "A2_uniform_top3", "A3_trimmed_all5", "A4_signaware_all5"]
    best_arm = max(avg_arms, key=lambda a: arm_val[a])
    bank("best_avg_arm_by_val", {"arm": best_arm, "val_exact_n256": arm_val})
    ad = adapter_from_sd(arm_sds[best_arm])
    bank(best_arm + "_null256", recv.eval_latent(ad, n=256, mode="null"))
    bank(best_arm + "_shuffle256", recv.eval_latent(ad, n=256, mode="shuffle"))
    del ad
except Exception as e:
    bank("error", {"error": repr(e), "tb": traceback.format_exc()[-3000:]})
bank("final", {"vram_peak_gib": round(torch.cuda.max_memory_allocated()/2**30, 2)})
print("ALL_DONE", flush=True)
