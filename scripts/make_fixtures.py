"""SYNTHETIC fixtures that mimic the WNC and CLAUDETTE file formats so loaders/stages can be tested
offline. They carry no scientific meaning and are never used for reported results."""
import json, random, sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, "src")
from fairaudit.data.babe import load_babe

LOADED = ["disgraceful", "notorious", "brutal", "shocking", "so-called", "infamous", "radical"]


def make(raw_dir, n_wnc=600, n_cl=400, seed=0):
    random.seed(seed)
    raw = Path(raw_dir)
    b = load_babe(raw)
    wd = raw / "WNC" / "bias_data" / "WNC"
    wd.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, t in enumerate(b.text.sample(n_wnc, random_state=seed)):
        w = t.split()
        k = random.randrange(len(w))
        pre = " ".join(w[:k] + [random.choice(LOADED)] + w[k:])
        rows.append(f"{100000 + i // 3}\t{pre}\t{t}\t{pre}\t{t}\tx\ty")
    for f in ["biased.word.train", "biased.full"]:
        (wd / f).write_text("\n".join(rows))
    cl = []
    clauses = ["The Company may terminate your account at any time without notice.", "We may change these terms at any time.",
               "You agree to binding arbitration.", "The service is provided as is.", "Disputes are governed by the laws of Malta.",
               "We are not liable for any damages whatsoever.", "You can contact us by email.", "We collect your name and address."]
    cats = ["Unilateral termination", "Unilateral change", "Arbitration", None, "Choice of law", "Limitation of liability", None, None]
    for i in range(n_cl):
        j = random.randrange(len(clauses))
        cl.append({"id": f"c{i}", "text": clauses[j] + f" ({i})", "labels": json.dumps([cats[j]] if cats[j] else []), "unfair": int(cats[j] is not None),
                   "official_split": random.choices(["train", "validation", "test"], [0.6, 0.2, 0.2])[0], "group_id": "x", "source": "CLAUDETTE", "domain": "legal"})
    d = raw / "CLAUDETTE"
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(cl).to_csv(d / "claudette_lexglue.csv", index=False)


if __name__ == "__main__":
    make(sys.argv[1])
