#!/usr/bin/env python3
"""Lane 4B (Peter: "Set free the AI with neuralese. No need any safety guardrail
at this stage." PREREG amendments B17/B18, B14 VOID as requirement).

Unconstrained learned latent exchange, different-family small FP16 models:
 Sender Qwen3-0.6B (frozen) + 8 trainable latent query tokens -> per-query proj
 -> 64D multi-token Neuralese z (8x8D, tanh) -> translator MLP -> 16 soft
 embeddings -> Receiver SmolLM2-360M-Instruct (frozen) decodes.
- NO translator-fidelity / monitorability constraint in training or eval bars.
  Linear probe is OPT-IN post-hoc diagnostic only (env NEU_PROBE=1), run last,
  never feeds back into training. Opacity is not failure.
- Adaptive bandwidth (B18): nested-prefix training - per batch a prefix
  p in {4,8,16,32,64} is kept, rest zeroed; eval reports the full curve.
  Prefix-16 is the 16D point (adaptive-trained, labelled as such).
- Recurrent latent rounds (Coconut-style dialogue): receiver hidden states over
  the soft positions -> feedback latent fb (64D) -> biases sender latent queries
  -> refined z2 -> receiver again. Eval rounds 1/2/3. Feedback hidden is taken
  from a prompt-only pass (answer never in context) - no label leakage.
- Partner generalization (B17): sender+z protocol FROZEN; unseen third-family
  receiver EleutherAI/pythia-410m gets a fresh translator only (z->soft),
  trained briefly; success reported as ratio of co-trained pair success.
  Zero-shot translator transfer across hidden spaces is not claimed/possible
  without an interface; interface re-grounding is the measured quantity.
- Comparator: text baseline only, plus null/shuffle scientific controls.
- Text-withdrawn: receiver channel is latent-only in every arm (sender text is
  the sender's own task input, never transmitted); reported separately.
Tasks/split identical to Lane 4 for comparability (slots = grading scaffold).
LatentMAS 2511.20639 / C2C 2510.03215 / Coconut: paper claims, not assumed.
Banks /content/results.json after every phase; optional phases are try/except
so a late failure never loses earlier banked phases."""
import json, math, os, random, time, traceback
random.seed(20261230)
# FIX2 (2026-12-30): fix1 trained (loss 5.29@100 -> 0.94@1499, exact 0/512, kind field 0.61) but 151/1500 steps nonfinite-skipped (FP16 activation overflow, init-dependent). Fix2 = fix1 + nan_to_num/clamp on sender hidden, receiver fb hidden, answer logits; main steps 1500->4000 (banked budget never validated; labelled extended). Models remain FP16.
# Changes ONLY numerical stability: lower LRs, clamp soft scale, finite loss/grad skip, denser hist, torch seed.
import torch as _t; _t.manual_seed(20261230)
OUT = "/content/results.json"; R = {"phases": {}, "started": time.time(),
  "lane": "4B", "direction": "unconstrained neuralese; B14 void; B17/B18"}
def bank(p, d):
    R["phases"][p] = d; R["elapsed_s"] = round(time.time() - R["started"], 1)
    json.dump(R, open(OUT, "w"), indent=1)
    print(f"BANK {p}: {json.dumps(d)[:600]}", flush=True)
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
def msg_json(m):
    f = fields(m); return json.dumps({"kind": f[0], "action": f[1], "level": f[2], "scope": f[3], "channel": f[4]}, separators=(",", ":"))
TEMPLATES = [
 "Please handle this: {kind} task, action {a}, priority {b}, scope {c}, channel {d}.",
 "Agent note [{kind}] do {a}; level={b}; area={c}; route via {d}.",
 "Handoff memo: this is a {kind} item about {a} ({b}) covering {c}, tagged {d}.",
 "FYI team - {d} channel carries a {b} {kind} request: {a} over {c}."]  # idx3 unseen phrasing
def sender_text(m, tpl):
    f = fields(m); return TEMPLATES[tpl].format(kind=f[0], a=f[1], b=f[2], c=f[3], d=f[4])

from transformers import AutoModelForCausalLM, AutoTokenizer
t0 = time.time()
S_ID, R_ID, P_ID = "Qwen/Qwen3-0.6B", "HuggingFaceTB/SmolLM2-360M-Instruct", "EleutherAI/pythia-410m"
s_tok = AutoTokenizer.from_pretrained(S_ID); r_tok = AutoTokenizer.from_pretrained(R_ID)
sender = AutoModelForCausalLM.from_pretrained(S_ID, torch_dtype=torch.float16).to(dev).eval()
receiver = AutoModelForCausalLM.from_pretrained(R_ID, torch_dtype=torch.float16).to(dev).eval()
for mdl in (sender, receiver):
    for p in mdl.parameters(): p.requires_grad_(False)
SH, RH = sender.config.hidden_size, receiver.config.hidden_size
s_emb, r_emb = sender.get_input_embeddings(), receiver.get_input_embeddings()
with torch.no_grad(): r_norm = r_emb.weight.float().norm(dim=-1).mean().item()
bank("load", {"sender": S_ID, "receiver": R_ID, "partner_receiver_B17": P_ID,
 "families": "Qwen vs SmolLM (co-trained); Pythia third family (partner arm)",
 "dtype": "float16 all, never bf16", "sender_hidden": SH, "receiver_hidden": RH,
 "params_b": [round(sum(p.numel() for p in m.parameters()) / 1e9, 3) for m in (sender, receiver)],
 "load_s": round(time.time() - t0, 1), "vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)})

ZDIM, NQ, KSOFT = 64, 8, 16          # 8 latent tokens x 8D; 16 soft embeddings
PREFIXES = [4, 8, 16, 32, 64]; PWEIGHTS = [1, 1, 2, 2, 4]
queries = nn.Parameter(torch.randn(NQ, SH, device=dev) * 0.02)
proj = nn.Sequential(nn.Linear(SH, 512), nn.GELU(), nn.Linear(512, ZDIM // NQ)).to(dev)
trans = nn.Sequential(nn.Linear(ZDIM, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(),
                      nn.Linear(512, KSOFT * RH)).to(dev)
log_scale = nn.Parameter(torch.tensor(math.log(r_norm), device=dev))
fb_proj = nn.Sequential(nn.Linear(RH, 512), nn.GELU(), nn.Linear(512, ZDIM)).to(dev)
fb_to_q = nn.Linear(ZDIM, SH).to(dev)

def encode_z(texts, fb=None):
    """Sender text + latent queries (optionally fb-biased) -> 64D z (tanh)."""
    enc = [s_tok(t, add_special_tokens=False)["input_ids"] for t in texts]
    Bn = len(texts); L = max(len(e) for e in enc)
    ids = torch.zeros(Bn, L, dtype=torch.long); mask = torch.zeros(Bn, L + NQ, dtype=torch.long)
    for i, e in enumerate(enc):
        ids[i, L - len(e):] = torch.tensor(e); mask[i, L - len(e):] = 1
    ids, mask = ids.to(dev), mask.to(dev)
    with torch.no_grad(): temb = s_emb(ids)
    q = queries.unsqueeze(0).expand(Bn, NQ, SH)
    if fb is not None: q = q + fb_to_q(fb).unsqueeze(1)
    inp = torch.cat([temb, q.to(torch.float16)], 1)
    out = sender(inputs_embeds=inp, attention_mask=mask, output_hidden_states=True)
    h = torch.nan_to_num(out.hidden_states[-1][:, -NQ:, :].float(), nan=0.0, posinf=30.0, neginf=-30.0).clamp(-30, 30)  # FIX2 FP16-overflow sanitize
    return torch.tanh(proj(h)).view(Bn, ZDIM)

def mask_prefix(z, p):
    if p >= ZDIM: return z
    m = torch.zeros(ZDIM, device=dev); m[:p] = 1.0
    return z * m

def make_translator(out_hidden, norm):
    tr = nn.Sequential(nn.Linear(ZDIM, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(),
                       nn.Linear(512, KSOFT * out_hidden)).to(dev)
    ls = nn.Parameter(torch.tensor(math.log(norm), device=dev))
    return tr, ls

def z_to_soft(z, tr=None, ls=None, out_hidden=None):
    tr = trans if tr is None else tr; ls = log_scale if ls is None else ls
    oh = RH if out_hidden is None else out_hidden
    y = tr(z).view(-1, KSOFT, oh).float()
    return (F.normalize(y, dim=-1) * torch.exp(ls.clamp(-2.0, 1.0))).to(torch.float16)

RPROMPT = r_tok("Decode the agent message. Reply with: kind action level scope channel.\nMessage:",
                add_special_tokens=False)["input_ids"]

def run_receiver(model, emb, tok, soft, prompts, answers=None, want_hidden=False):
    Bn = len(prompts); seqs = [prompts[i] + (answers[i] if answers else []) for i in range(Bn)]
    L = max(len(s) for s in seqs)
    pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    ids = torch.full((Bn, L), pad, dtype=torch.long); mask = torch.zeros(Bn, KSOFT + L, dtype=torch.long)
    for i, s in enumerate(seqs): ids[i, :len(s)] = torch.tensor(s); mask[i, :KSOFT + len(s)] = 1
    ids, mask = ids.to(dev), mask.to(dev)
    with torch.no_grad(): temb = emb(ids)
    out = model(inputs_embeds=torch.cat([soft, temb], 1), attention_mask=mask,
                output_hidden_states=want_hidden)
    hid = torch.nan_to_num(out.hidden_states[-1][:, :KSOFT, :].float(), nan=0.0, posinf=30.0, neginf=-30.0).clamp(-30, 30).mean(1) if want_hidden else None  # FIX2
    return out.logits, [len(s) for s in seqs], [len(p) for p in prompts], hid

def answer_loss(logits, prompts, answers):
    loss = 0.0; nt = 0
    for i in range(len(answers)):
        a = answers[i]; st = KSOFT + len(prompts[i]) - 1
        loss = loss + F.cross_entropy(torch.nan_to_num(logits[i, st:st + len(a)].float(), nan=0.0, posinf=30.0, neginf=-30.0).clamp(-30, 30),  # FIX2
                                      torch.tensor(a, device=dev), reduction="sum"); nt += len(a)
    return loss / nt

def answers_of(msgs, tok):
    # FIX2: append EOS - banked driver never trained stopping, so 12-token greedy
    # decode always appended extra words and exact-match was structurally ~0.
    eos = [tok.eos_token_id] if tok.eos_token_id is not None else []
    return [tok(" " + " ".join(fields(m)), add_special_tokens=False)["input_ids"] + eos for m in msgs]

# ---- Phase 1: unconstrained adaptive-bandwidth training (nested prefixes) ----
def train_main(steps=4000, bs=16):  # FIX2 extended
    params = [queries, log_scale] + list(proj.parameters()) + list(trans.parameters())
    opt = torch.optim.AdamW(params, lr=3e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    rng = random.Random(1); hist = []; pcount = {p: 0 for p in PREFIXES}
    for step in range(steps):
        msgs = [sample(rng, False) for _ in range(bs)]
        texts = [sender_text(m, rng.randrange(3)) for m in msgs]
        p = rng.choices(PREFIXES, weights=PWEIGHTS)[0]; pcount[p] += 1
        z = mask_prefix(encode_z(texts), p); soft = z_to_soft(z)
        ans = answers_of(msgs, r_tok)
        logits, _, _, _ = run_receiver(receiver, r_emb, r_tok, soft, [RPROMPT] * bs, ans)
        loss = answer_loss(logits, [RPROMPT] * bs, ans)
        if not torch.isfinite(loss):
            hist.append({"step": step, "loss": "nonfinite-skip"}); opt.zero_grad(); sch.step(); continue
        opt.zero_grad(); loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        if torch.isfinite(gn): opt.step()
        sch.step()
        if step % 100 == 0 or step == steps - 1:
            hist.append({"step": step, "loss": round(loss.item(), 4), "prefix": p})
            print(hist[-1], flush=True)
    return hist, pcount

@torch.no_grad()
def eval_arm(n=512, mode="z", seed=99, prefix=64, rounds=1,
             model=None, emb=None, tok=None, prompt=None, tr=None, ls=None, out_hidden=None):
    model = receiver if model is None else model; emb = r_emb if emb is None else emb
    tok = r_tok if tok is None else tok; prompt = RPROMPT if prompt is None else prompt
    oh = RH if out_hidden is None else out_hidden
    rng = random.Random(seed); msgs = [sample(rng, True) for _ in range(n)]
    exact = 0; field = [0] * 5; per = {k: [0, 0] for k in KINDS}
    samples = []; per_item = []
    bs = 32
    for s in range(0, n, bs):
        batch = msgs[s:s + bs]; texts = [sender_text(m, 3) for m in batch]  # unseen phrasing
        z = mask_prefix(encode_z(texts), prefix)
        if mode == "null": z = torch.zeros_like(z)
        if mode == "shuffle": z = z[torch.randperm(len(batch), device=dev)]
        soft = z_to_soft(z, tr, ls, oh)
        if mode == "z" and rounds > 1:      # recurrent latent dialogue
            for _ in range(rounds - 1):
                _, _, _, hid = run_receiver(model, emb, tok, soft, [prompt] * len(batch),
                                            None, want_hidden=True)
                fb = torch.tanh(fb_proj(hid))
                z = mask_prefix(encode_z(texts, fb=fb), prefix)
                soft = z_to_soft(z, tr, ls, oh)
        prompts = []
        for i in range(len(batch)):
            if mode == "text":
                prompts.append(tok("Decode the agent message. Reply with: kind action level scope channel.\nMessage: "
                                   + texts[i] + "\nReply:", add_special_tokens=False)["input_ids"])
            else: prompts.append(prompt)
        if mode == "text":
            soft = torch.zeros(len(batch), KSOFT, oh, device=dev, dtype=torch.float16)
        gen = [[] for _ in batch]
        for _ in range(12):
            cur = [prompts[i] + gen[i] for i in range(len(batch))]
            logits, lens, _, _ = run_receiver(model, emb, tok, soft, cur, None)
            for i in range(len(batch)): gen[i].append(int(logits[i, KSOFT + lens[i] - 1].argmax()))
        for i, m in enumerate(batch):
            txt = tok.decode(gen[i], skip_special_tokens=True).strip().split("\n")[0].strip()  # FIX2 EOS strip
            want = " ".join(fields(m)); ok = txt == want; exact += ok; per_item.append(int(ok))
            per[KINDS[m[0]]][1] += 1; per[KINDS[m[0]]][0] += ok
            wf, gf = want.split(), txt.split()
            for j in range(5):
                if j < len(gf) and gf[j] == wf[j]: field[j] += 1
            if len(samples) < 8: samples.append({"sender_text": texts[i], "want": want, "got": txt})
    return ({"n": n, "exact": round(exact / n, 4), "field_acc": [round(f / n, 4) for f in field],
             "per_kind_exact": {k: round(v[0] / max(v[1], 1), 4) for k, v in per.items()},
             "samples": samples}, per_item)

t0 = time.time(); hist, pcount = train_main()
bank("train_main_64d_adaptive", {"steps": 4000, "bs": 16, "seconds": round(time.time() - t0, 1),
  "hist": hist, "prefix_batch_counts": pcount,
  "trainable": "latent queries + proj + translator (both LLMs frozen); NO monitorability term",
  "vram_peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)})
torch.save({"queries": queries.data, "proj": proj.state_dict(), "trans": trans.state_dict(),
            "log_scale": log_scale.data}, "/content/latent_adapter_4b.pt")

ev, ev_items = eval_arm(512, "z", prefix=64)
bank("eval_latent_64d_textwithdrawn", dict(ev, note="held-out combos + unseen phrasing; "
     "receiver channel latent-only (text-withdrawn final phase, B18)"))
bank("eval_null", eval_arm(256, "null")[0])
bank("eval_shuffle", eval_arm(256, "shuffle")[0])
bank("eval_text_baseline", eval_arm(256, "text")[0])

# ---- B18 bandwidth scaling curve (adaptive prefixes, same trained protocol) ----
try:
    curve = {}
    for p in PREFIXES:
        r, _ = eval_arm(256, "z", prefix=p)
        curve[str(p)] = {"exact": r["exact"], "field_acc": r["field_acc"],
                         "fp16_bits": p * 16, "int8_bits": p * 8}
    bank("bandwidth_curve_B18", {"curve": curve,
      "note": "nested-prefix adaptive training; prefix-16 = adaptive 16D point, "
              "not a separately trained 16D-only protocol"})
except Exception as e:
    bank("bandwidth_curve_B18_error", {"error": repr(e), "tb": traceback.format_exc()[-1500:]})

# ---- Phase 2: recurrent latent rounds (receiver fb -> sender queries) ----
try:
    def train_recurrent(steps=500, bs=16):
        params = ([queries, log_scale] + list(proj.parameters()) + list(trans.parameters())
                  + list(fb_proj.parameters()) + list(fb_to_q.parameters()))
        opt = torch.optim.AdamW(params, lr=2e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        rng = random.Random(2); hist = []
        for step in range(steps):
            msgs = [sample(rng, False) for _ in range(bs)]
            texts = [sender_text(m, rng.randrange(3)) for m in msgs]
            with torch.no_grad():
                z1 = encode_z(texts); soft1 = z_to_soft(z1)
                _, _, _, hid = run_receiver(receiver, r_emb, r_tok, soft1,
                                            [RPROMPT] * bs, None, want_hidden=True)
            fb = torch.tanh(fb_proj(hid.detach()))
            z2 = encode_z(texts, fb=fb); soft2 = z_to_soft(z2)
            ans = answers_of(msgs, r_tok)
            logits, _, _, _ = run_receiver(receiver, r_emb, r_tok, soft2, [RPROMPT] * bs, ans)
            loss = answer_loss(logits, [RPROMPT] * bs, ans)
            if not torch.isfinite(loss):
                opt.zero_grad(); sch.step(); continue
            opt.zero_grad(); loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            if torch.isfinite(gn): opt.step()
            sch.step()
            if step % 125 == 0 or step == steps - 1:
                hist.append({"step": step, "loss": round(loss.item(), 4)}); print(hist[-1], flush=True)
        return hist
    t0 = time.time(); rhist = train_recurrent()
    rounds_eval = {}
    for rd in (1, 2, 3):
        r, _ = eval_arm(256, "z", prefix=64, rounds=rd)
        rounds_eval[str(rd)] = {"exact": r["exact"], "field_acc": r["field_acc"]}
    bank("recurrent_latent_rounds", {"train_steps": 500, "seconds": round(time.time() - t0, 1),
      "hist": rhist, "eval_by_rounds": rounds_eval,
      "note": "fb from prompt-only receiver pass (no answer leakage); sender re-encodes "
              "its own task text with fb-biased queries; round3 = second feedback iteration, "
              "untrained depth (trained at depth 2)"})
    torch.save({"queries": queries.data, "proj": proj.state_dict(), "trans": trans.state_dict(),
                "log_scale": log_scale.data, "fb_proj": fb_proj.state_dict(),
                "fb_to_q": fb_to_q.state_dict()}, "/content/latent_adapter_4b_recurrent.pt")
except Exception as e:
    bank("recurrent_error", {"error": repr(e), "tb": traceback.format_exc()[-1500:]})

# ---- Phase 3: partner generalization B17 (frozen z, third-family receiver) ----
try:
    p_tok = AutoTokenizer.from_pretrained(P_ID)
    partner = AutoModelForCausalLM.from_pretrained(P_ID, torch_dtype=torch.float16).to(dev).eval()
    for p in partner.parameters(): p.requires_grad_(False)
    PH = partner.config.hidden_size; p_emb = partner.get_input_embeddings()
    with torch.no_grad(): p_norm = p_emb.weight.float().norm(dim=-1).mean().item()
    p_trans, p_ls = make_translator(PH, p_norm)
    PPROMPT = p_tok("Decode the agent message. Reply with: kind action level scope channel.\nMessage:",
                    add_special_tokens=False)["input_ids"]
    def train_partner(steps=600, bs=16):
        params = [p_ls] + list(p_trans.parameters())   # translator ONLY; z protocol frozen
        opt = torch.optim.AdamW(params, lr=3e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        rng = random.Random(3); hist = []
        for step in range(steps):
            msgs = [sample(rng, False) for _ in range(bs)]
            texts = [sender_text(m, rng.randrange(3)) for m in msgs]
            with torch.no_grad(): z = encode_z(texts)
            soft = z_to_soft(z, p_trans, p_ls, PH)
            ans = answers_of(msgs, p_tok)
            logits, _, _, _ = run_receiver(partner, p_emb, p_tok, soft, [PPROMPT] * bs, ans)
            loss = answer_loss(logits, [PPROMPT] * bs, ans)
            if not torch.isfinite(loss):
                opt.zero_grad(); sch.step(); continue
            opt.zero_grad(); loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            if torch.isfinite(gn): opt.step()
            sch.step()
            if step % 150 == 0 or step == steps - 1:
                hist.append({"step": step, "loss": round(loss.item(), 4)}); print(hist[-1], flush=True)
        return hist
    t0 = time.time(); phist = train_partner()
    pr, _ = eval_arm(256, "z", prefix=64, model=partner, emb=p_emb, tok=p_tok,
                     prompt=PPROMPT, tr=p_trans, ls=p_ls, out_hidden=PH)
    main256 = round(sum(ev_items[:256]) / 256, 4)   # same seed/items as partner eval
    bank("partner_generalization_B17", {"partner": P_ID, "partner_hidden": PH,
      "translator_only_steps": 600, "seconds": round(time.time() - t0, 1), "hist": phist,
      "partner_eval": pr, "cotrained_main_exact_same256": main256,
      "ratio_partner_over_cotrained": round(pr["exact"] / main256, 4) if main256 else None,
      "B17_bar": ">=0.70 of co-trained pair success",
      "note": "sender+proj+z frozen; only fresh z->soft translator for unseen receiver "
              "trained (interface re-grounding). Note recurrent phase preceded this, so z "
              "is the post-recurrent protocol."})
    torch.save({"p_trans": p_trans.state_dict(), "p_ls": p_ls.data},
               "/content/partner_translator_4b.pt")
    del partner; torch.cuda.empty_cache()
except Exception as e:
    bank("partner_B17_error", {"error": repr(e), "tb": traceback.format_exc()[-1500:]})

# ---- Bits / speed (reported, not a constraint at this stage) ----
rng = random.Random(7)
jb = [len(msg_json(sample(rng, True)).encode()) * 8 for _ in range(256)]
rng = random.Random(7)
tb = [len(sender_text(sample(rng, True), 3).encode()) * 8 for _ in range(256)]
tt = [len(r_tok(sender_text(sample(rng, True), 3))["input_ids"]) for _ in range(256)]
bank("bits_tokens", {"json_bits_mean": round(sum(jb) / len(jb), 1),
  "plain_text_bits_mean": round(sum(tb) / len(tb), 1),
  "sender_text_tokens_mean_receiver_tok": round(sum(tt) / len(tt), 1),
  "latent_fp16_bits_by_prefix": {str(p): p * 16 for p in PREFIXES},
  "latent_vs_json_ratio_by_prefix": {str(p): round(p * 16 / (sum(jb) / len(jb)), 3) for p in PREFIXES},
  "latent_soft_tokens": KSOFT, "info_bits_needed": 14.0,
  "note": "64D fp16 exceeds JSON bits - bandwidth unconstrained per direction; "
          "adaptive prefix is where bits are saved, curve above prices it"})
t0 = time.time()
with torch.no_grad():
    ids = r_tok("The capital of France is", return_tensors="pt").to(dev)
    out = receiver.generate(**ids, max_new_tokens=64, do_sample=False)
bank("speed", {"receiver_gen64_s": round(time.time() - t0, 2),
  "tok_per_s": round(64 / (time.time() - t0), 1),
  "sample": r_tok.decode(out[0], skip_special_tokens=True)[:160],
  "vram_peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)})

# ---- Optional post-hoc probe (B14 void; diagnostic only, opt-in) ----
if os.environ.get("NEU_PROBE") == "1":
    try:
        @torch.no_grad()
        def collect(n, held_flag, seed):
            rng = random.Random(seed); ms = [sample(rng, held_flag) for _ in range(n)]; zs = []
            for s in range(0, n, 64):
                b = ms[s:s + 64]
                zs.append(encode_z([sender_text(m, 3 if held_flag else rng.randrange(3)) for m in b]).cpu())
            return ms, torch.cat(zs)
        tr_m, tr_z = collect(4096, False, 5); te_m, te_z = collect(1024, True, 6)
        heads = [nn.Linear(ZDIM, v).to(dev) for v in (4, 16, 8, 8, 4)]
        opt = torch.optim.AdamW([p for h in heads for p in h.parameters()], lr=5e-3)
        X = tr_z.to(dev); Y = torch.tensor(tr_m, device=dev)
        for _ in range(300):
            loss = sum(F.cross_entropy(heads[j](X), Y[:, j]) for j in range(5))
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            pred = torch.stack([heads[j](te_z.to(dev)).argmax(-1).cpu() for j in range(5)], 1)
            true = torch.tensor(te_m)
            bank("probe_posthoc_optional", {
              "probe_exact": round((pred == true).all(1).float().mean().item(), 4),
              "probe_field_acc": [round(x, 4) for x in (pred == true).float().mean(0).tolist()],
              "note": "post-hoc diagnostic only; did not constrain training; B14 void"})
    except Exception as e:
        bank("probe_posthoc_error", {"error": repr(e)})
else:
    bank("probe_posthoc_optional", {"status": "skipped (NEU_PROBE!=1); B14 void, "
                                    "probe must not constrain training"})
print("ALL_DONE", flush=True)
