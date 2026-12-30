#!/usr/bin/env python3
"""Neuralese v2 SCALE leg (Peter 2026-12-30: scale Colab training first, push after).
Arm A: longer training same pair Qwen3-0.6B -> 64D -> SmolLM2-360M (~3x examples, bs64).
Arm B: bigger cross-family receiver SmolLM2-1.7B-Instruct (SmolLM) w/ Qwen sender.
Valid few-shot text baseline, null/shuffle/bandwidth controls, checkpoint evals,
second seed of best arm if time budget allows. FP16 only. Banks after every phase.
Architecture identical to fix2 (8 latent queries, 64D tanh z, 16 soft embeddings,
nested-prefix adaptive bandwidth); disclosed changes: batch/LR, prefix weights
shifted toward 64D, token-id caching + vectorized loss (speed only)."""
import json, math, os, random, time, traceback, gc
random.seed(20261230)
import torch as _t; _t.manual_seed(20261230)
OUT = "/content/results_evalfix.json"; R = {"phases": {}, "started": time.time(), "lane": "scale"}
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
PREFIXES = [4, 8, 16, 32, 64]; PWEIGHTS = [1, 1, 2, 3, 9]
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
    def loss(self, soft, msgs):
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
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=-100)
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
            gen = [[] for _ in batch]
            for _ in range(12):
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
                    gen[i].append(int(out.logits[i, KSOFT + len(seqs[i]) - 1].argmax()))
            for i, m in enumerate(batch):
                txt = self.tok.decode(gen[i], skip_special_tokens=True).strip().split("\n")[0].strip()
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


# ---- corrected eval: truncate generation at first EOS (fix2/scale eval bug:
# generation continued past EOS for 12 tokens, appending junk to channel field) ----
import torch as _t2
_orig_eval = Receiver.eval_latent
def eval_latent_eos(self, ad, n=512, mode="z", seed=99, prefix=64):
    rng = random.Random(seed); msgs = [sample(rng, True) for _ in range(n)]
    exact = 0; field = [0]*5; per = {k: [0,0] for k in KINDS}; samples=[]
    eos = self.tok.eos_token_id
    for s in range(0, n, 32):
        batch = msgs[s:s+32]
        z = mask_prefix(ad.encode(batch, lambda i: 3), prefix)
        if mode == "null": z = torch.zeros_like(z)
        if mode == "shuffle": z = z[torch.randperm(len(batch), device=dev)]
        soft = ad.soft(z); gen=[[] for _ in batch]; done=[False]*len(batch)
        for _ in range(14):
            seqs=[self.prompt+gen[i] for i in range(len(batch))]
            L=max(len(x) for x in seqs)
            pad=self.tok.pad_token_id if self.tok.pad_token_id is not None else (eos or 0)
            ids=torch.full((len(batch),L),pad,dtype=torch.long); mask=torch.zeros(len(batch),KSOFT+L,dtype=torch.long)
            for i,x in enumerate(seqs): ids[i,:len(x)]=torch.tensor(x); mask[i,:KSOFT+len(x)]=1
            ids,mask=ids.to(dev),mask.to(dev)
            with torch.no_grad(): temb=self.emb(ids)
            out=self.model(inputs_embeds=torch.cat([soft,temb],1),attention_mask=mask)
            for i in range(len(batch)):
                if done[i]: gen[i].append(eos or 0); continue
                t=int(out.logits[i,KSOFT+len(seqs[i])-1].argmax()); gen[i].append(t)
                if t==eos: done[i]=True
            if all(done): break
        for i,m in enumerate(batch):
            toks=gen[i][:gen[i].index(eos)] if eos in gen[i] else gen[i]
            txt=self.tok.decode(toks,skip_special_tokens=True).strip().split("\n")[0].strip()
            want=" ".join(fields(m)); ok=txt==want; exact+=ok
            per[KINDS[m[0]]][1]+=1; per[KINDS[m[0]]][0]+=ok
            wf,gf=want.split(),txt.split()
            for j in range(5):
                if j<len(gf) and gf[j]==wf[j]: field[j]+=1
            if len(samples)<6: samples.append({"want":want,"got":txt})
    return {"n":n,"exact_n":exact,"exact":round(exact/n,4),"field_acc":[round(f/n,4) for f in field],
            "per_kind_exact":{k:round(v[0]/max(v[1],1),4) for k,v in per.items()},"samples":samples,
            "eval_fix":"truncate at first EOS"}
Receiver.eval_latent = eval_latent_eos

for name, rid, path in [("armA","HuggingFaceTB/SmolLM2-360M-Instruct","/content/adapter_armA.pt"),
                        ("armB","HuggingFaceTB/SmolLM2-1.7B-Instruct","/content/adapter_armB.pt")]:
    try:
        recv=Receiver(rid); ad=Adapter(recv.rh, recv.norm).to(dev)
        ad.load_state_dict(torch.load(path, map_location=dev)); ad.eval()
        bank(name+"_eval512_eosfix", recv.eval_latent(ad, n=512))
        bank(name+"_null_eosfix", recv.eval_latent(ad, n=256, mode="null"))
        bank(name+"_shuffle_eosfix", recv.eval_latent(ad, n=256, mode="shuffle"))
        curve={}
        for p in PREFIXES:
            r=recv.eval_latent(ad, n=256, prefix=p)
            curve[str(p)]={"exact":r["exact"],"exact_n":r["exact_n"],"field_acc":r["field_acc"]}
        bank(name+"_bandwidth_eosfix", curve)
        bank(name+"_text_baseline", recv.eval_text(n=256))
        del recv, ad; gc.collect(); torch.cuda.empty_cache()
    except Exception as e:
        bank(name+"_evalfix_error", {"error":repr(e),"tb":traceback.format_exc()[-1500:]})
bank("final", {"note":"EOS-truncation corrected eval of scale adapters"})
print("ALL_DONE", flush=True)
