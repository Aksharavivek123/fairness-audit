"""Fine-tuned seq2seq rewriter baseline (FLAN-T5-base / BART-base)."""
import random
import numpy as np
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


def t5_input(text, spans):
    return f"neutralize: {text}" + (f" | flagged: {'; '.join(spans)}" if spans else "")


def train_t5(name, examples, out_dir, epochs=2, lr=3e-4, bs=16, seed=0, device=None, log=print):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(seed); torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSeq2SeqLM.from_pretrained(name).float().to(device)  # T5 is unstable in fp16
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    for ep in range(epochs):
        idx = list(range(len(examples))); random.shuffle(idx)
        for k in range(0, len(idx), bs):
            b = [examples[i] for i in idx[k:k + bs]]
            x = tok([e[0] for e in b], return_tensors="pt", padding=True, truncation=True, max_length=192)
            x.pop("token_type_ids", None)
            x = x.to(device)
            y = tok([e[1] for e in b], return_tensors="pt", padding=True, truncation=True, max_length=128).input_ids.to(device)
            y[y == tok.pad_token_id] = -100
            loss = model(**x, labels=y).loss
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); opt.zero_grad()
            if (k // bs) % 50 == 0:
                log(f"t5 ep{ep} step{k // bs} loss {loss.item():.4f}")
    model.save_pretrained(out_dir); tok.save_pretrained(out_dir)
    return model, tok


@torch.no_grad()
def t5_generate(model, tok, inputs, bs=32, beams=4, max_new_tokens=96):
    dev = next(model.parameters()).device
    model.eval(); out = []
    for i in range(0, len(inputs), bs):
        x = tok(inputs[i:i + bs], return_tensors="pt", padding=True, truncation=True, max_length=192)
        x.pop("token_type_ids", None)
        x = x.to(dev)
        g = model.generate(**x, num_beams=beams, max_new_tokens=max_new_tokens)
        out += tok.batch_decode(g, skip_special_tokens=True)
    return out
