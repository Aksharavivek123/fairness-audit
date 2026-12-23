"""Revision agent: prompt format, generation, plain-PyTorch LoRA-SFT and DPO.

Own loops (instead of TRL) keep behaviour identical across library versions and make the DPO loss
auditable. LoRA via peft. Prompt format is plain text so it works for any causal LM.
"""
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


# Standard consumer-protection remedies per CLAUDETTE category, used to tell the rewriter HOW to make a clause fair.
LEGAL_REMEDIES = {
    "Limitation of liability": "keep the limitation but state that it does not apply to gross negligence, wilful misconduct, or liability that cannot be excluded by law",
    "Unilateral termination": "require reasonable prior notice and a stated reason before termination, and refund any prepaid fees",
    "Unilateral change": "require advance notice of changes and let the user reject them by closing the account without penalty",
    "Content removal": "require notice and a reason for removing content and give the user a way to appeal",
    "Contract by using": "require the user's explicit acceptance instead of treating mere use as acceptance",
    "Choice of law": "state that consumers keep the protection of the mandatory laws of their country of residence",
    "Jurisdiction": "allow consumers to bring claims in the courts of their place of residence",
    "Arbitration": "make arbitration optional and keep the user's right to go to court, including small-claims court",
}


def make_prompt(text, spans=None, domain="news", feedback=None, categories=None):
    if domain == "news":
        head = "Rewrite the sentence in a neutral, encyclopedic tone. Keep every fact. Change only what is needed."
    else:
        head = ("Rewrite the contract clause so it is fair and balanced for both parties. Keep the clause type, parties, "
                "amounts, dates and obligations exactly; soften only the one-sided or unfair wording.")
    s = f"### Task\n{head}\n"
    if domain != "news" and categories:
        hints = [f"- {c}: {LEGAL_REMEDIES[c]}" for c in categories if c in LEGAL_REMEDIES]
        if hints:
            s += "### How to make it fair\n" + "\n".join(hints) + "\n"
    if spans:
        s += f"### Flagged spans\n{'; '.join(spans)}\n"
    if feedback:
        s += f"### Reviewer feedback\n{feedback}\n"
    return s + f"### Original\n{text}\n### Revised\n"


def load_lm(name, lora=None, device=None, dtype=None, load_4bit=False, adapter_dir=None, trainable=False):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = dtype or (torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else (torch.float16 if device == "cuda" else torch.float32))
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token or tok.sep_token
    tok.padding_side = "left"
    kw = {}
    if load_4bit and device == "cuda":
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=dtype, bnb_4bit_quant_type="nf4")
    else:
        kw["torch_dtype"] = dtype
    model = AutoModelForCausalLM.from_pretrained(name, **kw)
    if not load_4bit:
        model.to(device)
    if adapter_dir:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_dir, is_trainable=trainable)
    elif lora:
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(model, LoraConfig(r=lora.get("r", 16), lora_alpha=lora.get("alpha", 32), lora_dropout=0.05,
                                                 target_modules=lora.get("targets", "all-linear"), task_type="CAUSAL_LM"))
    return model, tok


def _eos(tok):
    return tok.eos_token_id if tok.eos_token_id is not None else tok.sep_token_id


@torch.no_grad()
def generate(model, tok, prompts, max_new_tokens=96, temperature=0.0, num_return=1, top_p=0.95, bs=8):
    model.eval()
    outs = []
    dev = next(model.parameters()).device
    for i in range(0, len(prompts), bs):
        enc = tok(prompts[i:i + bs], return_tensors="pt", padding=True, truncation=True, max_length=512)
        enc.pop("token_type_ids", None)
        enc = enc.to(dev)
        kw = dict(max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id, eos_token_id=_eos(tok), num_return_sequences=num_return)
        kw.update(dict(do_sample=True, temperature=temperature, top_p=top_p) if temperature > 0 else dict(do_sample=False))
        g = model.generate(**enc, **kw)[:, enc.input_ids.shape[1]:]
        txt = tok.batch_decode(g, skip_special_tokens=True)
        for j in range(0, len(txt), num_return):
            outs.append([t.split("###")[0].strip().split("\n")[0].strip() for t in txt[j:j + num_return]])
    return outs


def _encode_pair(tok, prompt, completion, max_len=384, max_completion=64):
    p = tok(prompt, add_special_tokens=False).input_ids[-(max_len - max_completion):]
    c = tok(" " + completion if not completion.startswith(" ") else completion, add_special_tokens=False).input_ids[:max_completion] + [_eos(tok)]
    return p, c


def _collate(batch, pad_id):
    L = max(len(p) + len(c) for p, c in batch)
    ids = torch.full((len(batch), L), pad_id)
    att = torch.zeros((len(batch), L), dtype=torch.long)
    lab = torch.full((len(batch), L), -100)
    for i, (p, c) in enumerate(batch):
        s = p + c
        ids[i, :len(s)] = torch.tensor(s)
        att[i, :len(s)] = 1
        lab[i, len(p):len(s)] = torch.tensor(c)
    return ids, att, lab


def _train_mode(model, on):
    """Gradient checkpointing for LoRA training on a 16 GB T4 (activations of a 1.5B LM + 150k-vocab logits
    do not fit otherwise); switched off again so generation can use the KV cache."""
    if on:
        model.train()
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
        if getattr(model, "config", None) is not None:
            model.config.use_cache = False
    else:
        if hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        if getattr(model, "config", None) is not None:
            model.config.use_cache = True
        model.eval()


def sft(model, tok, examples, out_dir, epochs=1, lr=2e-4, bs=8, grad_accum=2, max_len=384, seed=0, log=print, resume_steps=None, max_completion=64):
    """examples: list of (prompt, completion). Trains only LoRA params. Saves adapter each epoch."""
    random.seed(seed)
    dev = next(model.parameters()).device
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    enc = [_encode_pair(tok, p, c, max_len, max_completion) for p, c in examples]
    total = epochs * math.ceil(len(enc) / (bs * grad_accum))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, int(0.05 * total))) * max(0.0, 1 - s / max(total, 1)))
    _train_mode(model, True)
    use_amp = _use_amp(model, dev)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    step, hist = 0, []
    for ep in range(epochs):
        order = list(range(len(enc)))
        random.shuffle(order)
        for k in range(0, len(order), bs):
            ids, att, lab = _collate([enc[i] for i in order[k:k + bs]], tok.pad_token_id)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                out = model(input_ids=ids.to(dev), attention_mask=att.to(dev), labels=lab.to(dev))
            scaler.scale(out.loss / grad_accum).backward()
            if (k // bs + 1) % grad_accum == 0 or k + bs >= len(order):  # also step on the last partial accumulation
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(); step += 1
                hist.append(float(out.loss))
                if step % 20 == 0:
                    log(f"sft step {step}/{total} loss {np.mean(hist[-20:]):.4f}")
        model.save_pretrained(out_dir)
    _train_mode(model, False)
    return hist


def _use_amp(model, dev):
    """fp16 base weights on CUDA (T4 has no bf16): train LoRA params in fp32 under autocast + GradScaler."""
    return dev.type == "cuda" and any(p.dtype == torch.float16 for p in model.parameters())


def _seq_logp(model, ids, att, lab):
    logits = model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
    tgt = lab[:, 1:]
    mask = tgt != -100
    lp = torch.gather(F.log_softmax(logits, -1), 2, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return (lp * mask).sum(-1)


def dpo(model, tok, triples, out_dir, beta=0.1, epochs=1, lr=5e-6, bs=4, grad_accum=4, max_len=384, seed=0, log=print):
    """Direct Preference Optimisation on a LoRA adapter. triples: (prompt, chosen, rejected).
    Reference policy = the same model with the adapter disabled (so SFT should be merged/loaded first
    as the starting point; reference is then the frozen SFT policy via a cached log-prob pass)."""
    random.seed(seed)
    dev = next(model.parameters()).device
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr)
    enc = [(_encode_pair(tok, p, c, max_len), _encode_pair(tok, p, r, max_len)) for p, c, r in triples]
    # reference log-probs from the starting policy (before any DPO step)
    model.eval()
    ref = []
    with torch.no_grad():
        for k in range(0, len(enc), bs):
            b = enc[k:k + bs]
            for side in (0, 1):
                ids, att, lab = _collate([x[side] for x in b], tok.pad_token_id)
                ref.append(_seq_logp(model, ids.to(dev), att.to(dev), lab.to(dev)).cpu())
    ref = torch.cat([torch.stack([ref[2 * i], ref[2 * i + 1]], 1) for i in range(len(ref) // 2)])  # (N,2)
    _train_mode(model, True)
    use_amp = _use_amp(model, dev)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    step, accs, losses = 0, [], []
    for ep in range(epochs):
        order = list(range(len(enc)))
        random.shuffle(order)
        for k in range(0, len(order), bs):
            idx = order[k:k + bs]
            ci, ca, cl = _collate([enc[i][0] for i in idx], tok.pad_token_id)
            ri, ra, rl = _collate([enc[i][1] for i in idx], tok.pad_token_id)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                pc = _seq_logp(model, ci.to(dev), ca.to(dev), cl.to(dev))
                pr = _seq_logp(model, ri.to(dev), ra.to(dev), rl.to(dev))
            rc, rr = ref[idx, 0].to(dev), ref[idx, 1].to(dev)
            margin = beta * ((pc - rc) - (pr - rr))
            loss = -F.logsigmoid(margin).mean()
            scaler.scale(loss / grad_accum).backward()
            accs.append(float((margin > 0).float().mean())); losses.append(float(loss))
            if (k // bs + 1) % grad_accum == 0 or k + bs >= len(order):  # also step on the last partial accumulation
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(); step += 1
                if step % 10 == 0:
                    log(f"dpo step {step} loss {np.mean(losses[-40:]):.4f} pref-acc {np.mean(accs[-40:]):.3f}")
        model.save_pretrained(out_dir)
    _train_mode(model, False)
    return {"loss": losses, "pref_acc": accs}


def build_preference_pairs(model, tok, items, reward_fn, n_samples=6, temperature=0.9, min_gap=0.1, bs=4, log=print):
    """items: list of dict(prompt, orig, domain). Samples candidates, scores with verifier reward, keeps best vs worst."""
    triples, stats = [], []
    for k in range(0, len(items), bs):
        chunk = items[k:k + bs]
        cands = generate(model, tok, [c["prompt"] for c in chunk], temperature=temperature, num_return=n_samples, bs=bs)
        for it, cs in zip(chunk, cands):
            cs = [c for c in dict.fromkeys(cs) if c.strip()]
            if len(cs) < 2:
                continue
            sc = [reward_fn(it["orig"], c, it["domain"]) for c in cs]
            hi, lo = int(np.argmax(sc)), int(np.argmin(sc))
            stats.append(sc[hi] - sc[lo])
            if sc[hi] - sc[lo] >= min_gap:
                triples.append((it["prompt"], cs[hi], cs[lo]))
        if (k // bs) % 10 == 0:
            log(f"pairs {len(triples)} from {k + len(chunk)} items")
    return triples, stats
