#!/usr/bin/env python3
"""Neuralese ensemble distillation into single adapter (2027-01-01).
Prereg amendment 2027-01-01 (X1-X6). Phases: phase1 controls+teacher,
phase2 student A (init seed123), phase3 student B (init seed999), all.
Env: DISTILL_WORK (default /content/distill if /content else
/kaggle/working/distill), DISTILL_ADAPTER_DIR optional.
Device+internet gate before downloads."""
import os, subprocess, sys, urllib.request
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
PHASE = os.environ.get("DISTILL_PHASE") or (sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].endswith(".py") else "phase12")
WORK = os.environ.get("DISTILL_WORK") or ("/content/distill" if os.path.isdir("/content") else "/kaggle/working/distill")
os.makedirs(WORK, exist_ok=True)
print("PHASE", PHASE, "WORK", WORK, flush=True)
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
OUT = os.path.join(WORK, f"results_distill_{PHASE}.json")
CFG = {}; R = {"phases": {}, "started": time.time(), "lane": "distill", "phase": PHASE}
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
        torch.save(ad.state_dict(), os.path.join(WORK,"adapter_cont_best.pt"))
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
            torch.save(ad.state_dict(), os.path.join(WORK,"adapter_cont_last.pt"))
            if ev["exact_n"] > best_val:
                best_val = ev["exact_n"]; best_step = step+1; stale = 0
                torch.save(ad.state_dict(), os.path.join(WORK,"adapter_cont_best.pt"))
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


# ===== Distillation (prereg amendment 2027-01-01, bars X1-X6) =====
import hashlib, glob
SEEDS = [20261230, 777, 123, 999, 31337]
EXPECTED_SHA = {
 123: "8f158c892e594a4f2308c60f46c96605a8a647549be6dbca421d2ca9a6837635",
 20261230: "476993a059536d925000ae2f242c3b82cc1e9c56d54d1b8e3f0e2fccdf215088",
 777: "fb20ff9f8d045f676cc0b555cac3da949dd27c9c813d1bd0517957c9181123f0",
 31337: "f691a56e7295cc3fcc96e5c84120e0c3cb581e6389cafe5c79fe21b60883318b",
 999: "f1a25194cf1ef20c113a7909e99db8e358e5c9495478b2fdf5f67238b7597a5e"}
TOPK = 64
TEMP = 2.0
KD_W = 0.7

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""): h.update(chunk)
    return h.hexdigest()

def find_adapter(seed):
    cands = []
    adir = os.environ.get("DISTILL_ADAPTER_DIR")
    if adir: cands += glob.glob(os.path.join(adir, f"adapter_sr_s{seed}.pt"))
    cands += glob.glob(os.path.join(WORK, f"adapter_sr_s{seed}.pt"))
    cands += glob.glob(os.path.join(WORK, "adapters", f"adapter_sr_s{seed}.pt"))
    cands += glob.glob(f"/kaggle/input/**/adapter_sr_s{seed}.pt", recursive=True)
    cands += glob.glob(f"/content/**/adapter_sr_s{seed}.pt", recursive=True)
    assert len(cands) >= 1, (seed, cands)
    return cands[0]

def adapter_from_sd(sd):
    CFG.clear(); CFG.update(WINNER_CFG)
    ad = Adapter(recv.rh, recv.norm).to(dev)
    ad.load_state_dict({k: v.to(dev) for k, v in sd.items()}); ad.eval(); return ad

def logits_answer(soft, msgs):
    """Receiver logits at answer positions [B,L,V], tgt [B,L], ans lens."""
    ans = recv.answers(msgs); Bn = len(msgs); P = len(recv.prompt)
    L = max(len(a) for a in ans)
    pad = recv.tok.pad_token_id if recv.tok.pad_token_id is not None else (recv.tok.eos_token_id or 0)
    ids = torch.full((Bn, P + L), pad, dtype=torch.long)
    mask = torch.zeros(Bn, KSOFT + P + L, dtype=torch.long)
    tgt = torch.full((Bn, L), -100, dtype=torch.long)
    for i, a in enumerate(ans):
        ids[i, :P] = torch.tensor(recv.prompt); ids[i, P:P+len(a)] = torch.tensor(a)
        mask[i, :KSOFT + P + len(a)] = 1; tgt[i, :len(a)] = torch.tensor(a)
    ids, mask, tgt = ids.to(dev), mask.to(dev), tgt.to(dev)
    with torch.no_grad(): temb = recv.emb(ids)
    try:
        out = recv.model(inputs_embeds=torch.cat([soft, temb], 1),
                         attention_mask=mask, logits_to_keep=L + 1)
        logits = out.logits[:, :L, :].float()
    except (TypeError, ValueError):
        out = recv.model(inputs_embeds=torch.cat([soft, temb], 1), attention_mask=mask)
        logits = out.logits[:, KSOFT + P - 1:KSOFT + P - 1 + L, :].float()
    logits = torch.nan_to_num(logits, nan=0.0, posinf=30.0, neginf=-30.0).clamp(-30, 30)
    return logits, tgt, [len(a) for a in ans]

@torch.no_grad()
def eval_ensemble(ads, n=256, seed=99, bs=32, mode="z", prefix=64):
    rng = random.Random(seed); msgs = [sample(rng, True) for _ in range(n)]
    exact = 0; field = [0]*5; per = {k: [0, 0] for k in KINDS}; samples = []
    for s in range(0, n, bs):
        batch = msgs[s:s+bs]
        perm = torch.randperm(len(batch), device=dev)
        softs = []
        for ad in ads:
            z = mask_prefix(ad.encode(batch, lambda i: 3), prefix)
            if mode == "null": z = torch.zeros_like(z)
            if mode == "shuffle": z = z[perm]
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
                mean_lp = lp if mean_lp is None else mean_lp + lp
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
            "samples": samples, "mode": mode, "prefix": prefix}

def teacher_precompute(ads):
    combos = [(k, a, b, c, d) for k in range(4) for a in range(16)
              for b in range(8) for c in range(8) for d in range(4)]
    pool = [m for m in combos if not held(m)]
    rng = random.Random(777001); rng.shuffle(pool)
    full_n = len(pool)
    tpls_all = [i % 3 for i in range(full_n)]
    vals_list, idx_list, lens_list = [], [], []
    tok_correct = tok_total = seq_exact = 0
    t0 = time.time(); target_n = full_n; truncated = None
    bs = 64
    done_n = 0
    for s in range(0, full_n, bs):
        if done_n >= target_n: break
        batch = pool[s:s+bs]; tpls = tpls_all[s:s+bs]
        mean_lp = None; tgt_ref = None; lens_ref = None
        for ad in ads:
            with torch.no_grad():
                z = ad.encode(batch, lambda i, t=tpls: t[i])
                logits, tgt, lens = logits_answer(ad.soft(z), batch)
            lp = F.log_softmax(logits, dim=-1)
            mean_lp = lp if mean_lp is None else mean_lp + lp
            tgt_ref, lens_ref = tgt, lens
            del logits, lp
        mean_lp = mean_lp / len(ads)
        topv, topi = mean_lp.topk(TOPK, dim=-1)
        vals_list.append(topv.detach().cpu().half()); idx_list.append(topi.detach().cpu().int())
        lens_list.extend(lens_ref)
        pred = mean_lp.argmax(-1)
        m = tgt_ref != -100
        tok_correct += int(((pred == tgt_ref) & m).sum()); tok_total += int(m.sum())
        seq_exact += int((((pred == tgt_ref) | ~m).all(1)).sum())
        done_n += len(batch)
        del mean_lp, topv, topi, pred
        if s == 0 or (s // bs) % 20 == 0:
            el = time.time() - t0
            print(f"teacher {done_n}/{target_n} elapsed {el:.0f}s", flush=True)
        # adaptive truncation check after 8 batches
        if done_n == 8 * bs:
            el = time.time() - t0
            proj_full = el / done_n * full_n
            if proj_full > 40 * 60: target_n = 6144; truncated = f"proj {proj_full/60:.1f}min -> 6144"
            elif proj_full > 25 * 60: target_n = 8192; truncated = f"proj {proj_full/60:.1f}min -> 8192"
            bank("teacher_rate", {"elapsed_512_s": round(el, 1),
                                  "proj_full_min": round(proj_full/60, 1),
                                  "target_n": target_n, "truncated": truncated})
    pool = pool[:done_n]; tpls_all = tpls_all[:done_n]
    Lmax = max(v.shape[1] for v in vals_list)
    N = done_n
    vals = torch.zeros(N, Lmax, TOPK, dtype=torch.float16)
    idx = torch.zeros(N, Lmax, TOPK, dtype=torch.int32)
    pos = 0
    for v, ix in zip(vals_list, idx_list):
        b = v.shape[0]; vals[pos:pos+b, :v.shape[1]] = v; idx[pos:pos+b, :ix.shape[1]] = ix
        pos += b
    data = {"msgs": pool, "tpls": tpls_all, "topk_vals": vals, "topk_idx": idx,
            "ans_lens": lens_list,
            "meta": {"full_train_combos": full_n, "pool_n": N, "topk": TOPK,
                     "teacher_tok_acc": round(tok_correct/max(tok_total,1), 4),
                     "teacher_forced_seq_exact": round(seq_exact/N, 4),
                     "truncated": truncated, "seconds": round(time.time()-t0, 1)}}
    p = os.path.join(WORK, "teacher_pool.pt")
    torch.save(data, p)
    bank("teacher_pool", {**data["meta"], "file": os.path.basename(p),
                          "bytes": os.path.getsize(p), "sha256": sha256_file(p)})
    return data

def kd_train(name, init_path, pool, steps_cap=1000, lr_peak=3e-4, seed=20270101):
    CFG.clear(); CFG.update(WINNER_CFG)
    torch.manual_seed(seed); random.seed(seed)
    ad = Adapter(recv.rh, recv.norm).to(dev)
    ad.load_state_dict(torch.load(init_path, map_location=dev))
    print(name, "init", init_path, flush=True)
    opt = torch.optim.AdamW(ad.parameters(), lr=lr_peak, weight_decay=0.0)
    warmup = 50
    def frac(step):
        if step < warmup: return (step+1)/warmup
        t = (step-warmup)/max(steps_cap-warmup, 1)
        return 0.1 + 0.9*0.5*(1+math.cos(math.pi*t))
    msgs_all, tpls_all = pool["msgs"], pool["tpls"]
    vals, idx, lens = pool["topk_vals"], pool["topk_idx"], pool["ans_lens"]
    N = len(msgs_all); rng = random.Random(seed)
    order = list(range(N)); rng.shuffle(order); ptr = 0
    # init val
    ad.eval(); ev0 = recv.eval_latent(ad, n=256, seed=12345); ad.train()
    best_val, best_step, stale = ev0["exact_n"], 0, 0
    best_path = os.path.join(WORK, f"adapter_distill_{name}_best.pt")
    last_path = os.path.join(WORK, f"adapter_distill_{name}_last.pt")
    torch.save(ad.state_dict(), best_path)
    bank(name + "_ckpt0_val256", ev0)
    losses, kd_losses, hard_losses = [], [], []
    t0 = time.time(); nonfinite = 0; stop = "cap"; done = 0
    for step in range(steps_cap):
        done = step + 1
        for g in opt.param_groups: g["lr"] = lr_peak * frac(step)
        if ptr + 64 > N:
            rng.shuffle(order); ptr = 0
        sel = order[ptr:ptr+64]; ptr += 64
        # OOM fix (phase2 run1): microbatch 2x32 grad accumulation, same
        # effective bs64/loss; gather before /TEMP avoids full-vocab copy.
        opt.zero_grad()
        loss_val = kd_val = hard_val = 0.0; finite = True
        for mb in range(2):
            msel = sel[mb*32:(mb+1)*32]
            batch = [msgs_all[i] for i in msel]; tpls = [tpls_all[i] for i in msel]
            z = ad.encode(batch, lambda i, t=tpls: t[i])
            logits, tgt, blens = logits_answer(ad.soft(z), batch)
            L = logits.shape[1]
            hard = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1),
                                   ignore_index=-100)
            tvals = vals[msel, :L].to(dev).float()
            tidx = idx[msel, :L].to(dev).long()
            s_top = torch.gather(logits, 2, tidx) / TEMP
            s_lp = F.log_softmax(s_top, dim=-1)
            t_lp = F.log_softmax(tvals / TEMP, dim=-1)
            kd_per = (t_lp.exp() * (t_lp - s_lp)).sum(-1) * (TEMP ** 2)
            mask = (tgt != -100).float()
            kd = (kd_per * mask).sum() / mask.sum().clamp(min=1.0)
            loss = KD_W * kd + (1 - KD_W) * hard
            if not torch.isfinite(loss):
                finite = False; break
            (loss / 2).backward()
            loss_val += loss.item() / 2; kd_val += kd.item() / 2; hard_val += hard.item() / 2
            del z, logits, tgt, hard, tvals, tidx, s_top, s_lp, t_lp, kd_per, mask, kd, loss
        if not finite:
            nonfinite += 1; opt.zero_grad(); losses.append(99.0); continue
        loss, kd, hard = loss_val, kd_val, hard_val
        gn = torch.nn.utils.clip_grad_norm_(ad.parameters(), 1.0)
        if torch.isfinite(gn): opt.step()
        losses.append(round(loss, 4)); kd_losses.append(round(kd, 4))
        hard_losses.append(round(hard, 4))
        if step % 100 == 0:
            print(name, step, losses[-1], kd_losses[-1], hard_losses[-1],
                  round(time.time()-t0), "s", flush=True)
        if (step + 1) % 100 == 0:
            ad.eval(); ev = recv.eval_latent(ad, n=256, seed=12345); ad.train()
            bank(f"{name}_ckpt{step+1}_val256", ev)
            torch.save(ad.state_dict(), last_path)
            if ev["exact_n"] > best_val:
                best_val, best_step, stale = ev["exact_n"], step+1, 0
                torch.save(ad.state_dict(), best_path)
            else:
                stale += 1
            print(name, "val", step+1, ev["exact_n"], "best", best_val, best_step,
                  "stale", stale, flush=True)
            if stale >= 4:
                stop = "plateau"; break
    torch.save(ad.state_dict(), last_path)
    info = {"init": os.path.basename(init_path), "steps_done": done, "stop": stop,
            "lr_peak": lr_peak, "kd_w": KD_W, "temp": TEMP, "topk": TOPK,
            "best_val_step": best_step, "best_val_n256": best_val,
            "loss_first10": round(sum(losses[:10])/max(len(losses[:10]),1), 4),
            "mean_loss_last50": round(sum(losses[-50:])/max(len(losses[-50:]),1), 4),
            "mean_kd_last50": round(sum(kd_losses[-50:])/max(len(kd_losses[-50:]),1), 4),
            "mean_hard_last50": round(sum(hard_losses[-50:])/max(len(hard_losses[-50:]),1), 4),
            "nonfinite": nonfinite, "seconds": round(time.time()-t0, 1),
            "best_file": os.path.basename(best_path), "best_sha256": sha256_file(best_path),
            "last_file": os.path.basename(last_path), "last_sha256": sha256_file(last_path)}
    bank(name + "_train", info)
    # selected checkpoint: test512 ONCE + controls
    ad2 = adapter_from_sd(torch.load(best_path, map_location="cpu"))
    bank(name + "_selected_test512", recv.eval_latent(ad2, n=512, seed=99))
    bank(name + "_selected_null256", recv.eval_latent(ad2, n=256, mode="null"))
    bank(name + "_selected_shuffle256", recv.eval_latent(ad2, n=256, mode="shuffle"))
    del ad, ad2; gc.collect(); torch.cuda.empty_cache()
    return info

try:
    t0 = time.time(); recv = Receiver("HuggingFaceTB/SmolLM2-360M-Instruct")
    sender.float(); recv.model.float()
    for m in (sender, recv.model):
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        m.config.use_cache = False
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    paths = {}; meta = {}
    for s in SEEDS:
        p = find_adapter(s); h = sha256_file(p)
        assert h == EXPECTED_SHA[s], (s, h)
        paths[s] = p; meta[str(s)] = {"sha256": h, "bytes": os.path.getsize(p)}
    bank("load", {"receiver": recv.id, "cfg": WINNER_CFG, "seeds": SEEDS,
                  "adapters": meta, "load_s": round(time.time()-t0, 1),
                  "phase": PHASE, "work": WORK})
    if PHASE in ("phase1", "phase1t", "phase12", "all"):
        ads = [adapter_from_sd(torch.load(paths[s], map_location="cpu")) for s in SEEDS]
        if PHASE != "phase1t":
            bank("ensemble_null256", eval_ensemble(ads, n=256, seed=99, mode="null"))
            bank("ensemble_shuffle256", eval_ensemble(ads, n=256, seed=99, mode="shuffle"))
            for pfx in [4, 8, 16, 32, 64]:
                bank(f"ensemble_bandwidth{pfx}_256",
                     eval_ensemble(ads, n=256, seed=99, prefix=pfx))
        pool = teacher_precompute(ads)
        del ads; gc.collect(); torch.cuda.empty_cache()
    if PHASE in ("phase2", "phase3", "phase12", "phase23", "all"):
        pool_path = os.path.join(WORK, "teacher_pool.pt")
        if not os.path.exists(pool_path):
            hits = glob.glob("/kaggle/input/**/teacher_pool.pt", recursive=True)
            assert hits, "teacher_pool.pt missing - run phase1 first"
            pool_path = hits[0]
        pool = torch.load(pool_path, map_location="cpu", weights_only=False)
        bank("pool_loaded", pool["meta"])
        if PHASE in ("phase2", "phase12", "phase23", "all"):
            kd_train("A_seed123", paths[123], pool)
        if PHASE in ("phase3", "phase23", "all"):
            kd_train("B_seed999", paths[999], pool)
except Exception as e:
    bank("error", {"error": repr(e), "tb": traceback.format_exc()[-3000:]})
    raise
bank("final", {"vram_peak_gib": round(torch.cuda.max_memory_allocated()/2**30, 2),
               "elapsed_s": round(time.time()-R["started"], 1)})
print("ALL_DONE", PHASE, flush=True)
