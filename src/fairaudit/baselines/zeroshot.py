"""Zero-shot LLM detector baseline: P(Yes) vs P(No) for 'is this text biased/unfair?'."""
import numpy as np
import torch

PROMPTS = {
    "news": "Sentence: {t}\nQuestion: Does this sentence use biased, loaded or non-neutral language? Answer Yes or No.\nAnswer:",
    "legal": "Contract clause: {t}\nQuestion: Is this clause unfair or one-sided against the consumer or weaker party? Answer Yes or No.\nAnswer:",
}


@torch.no_grad()
def zeroshot_scores(model, tok, texts, domain="news", bs=16):
    yes = [tok(" Yes", add_special_tokens=False).input_ids[0], tok("Yes", add_special_tokens=False).input_ids[0]]
    no = [tok(" No", add_special_tokens=False).input_ids[0], tok("No", add_special_tokens=False).input_ids[0]]
    dev = next(model.parameters()).device
    model.eval()
    out = []
    for i in range(0, len(texts), bs):
        enc = tok([PROMPTS[domain].format(t=t) for t in texts[i:i + bs]], return_tensors="pt", padding=True, truncation=True, max_length=384).to(dev)
        lg = model(**enc).logits[:, -1].float()
        ly, ln = torch.logsumexp(lg[:, yes], -1), torch.logsumexp(lg[:, no], -1)
        out.append(torch.sigmoid(ly - ln).cpu().numpy())
    return np.concatenate(out)
