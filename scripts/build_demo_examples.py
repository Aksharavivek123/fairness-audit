"""Build app/demo_examples.json: real held-out outputs of the final system, with the verifier's decision on each.

Nothing is generated here. News examples are the final rewriter's outputs on the held-out WNC slice
(results/final/final_heldout_outputs.csv) with the news panel's checks recomputed from the saved per-item scores
(default thresholds). Legal examples are the final legal system's outputs (legal_sft, best of 9) on the held-out
CLAUDETTE clauses (results/final/legal_v3_outputs.csv), checked with the contract rules v2 and the saved NLI scores.
A fixed random seed picks a mix of accepted and rejected items, so the demo is not cherry-picked.

  python scripts/build_demo_examples.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from fairaudit.verify.panel import Thresholds
from fairaudit.verify.legal_verifier import verify_legal

R = ROOT / "results" / "final"
NEWS_SYS, LEGAL_SYS = "lora_sft_occ_seed0", "legal_sft_best_of_n"


def news_examples(n_pass=6, n_fail=6, seed=7):
    o = pd.read_csv(R / "final_heldout_outputs.csv", keep_default_na=False)
    it = pd.read_csv(R / "final_heldout_item_scores.csv")
    it = it[it.system == NEWS_SYS].sort_values("item").reset_index(drop=True)
    t = Thresholds()
    rows = []
    for i in range(len(o)):
        s = it.iloc[i]
        p0, p1 = float(s.p_orig_verifier_detector), float(s.p_rev_verifier_detector)
        checks = [("Bias reduced (2nd detector)", p0 - p1 >= t.min_bias_drop, f"score {p0:.2f} → {p1:.2f}"),
                  ("No longer flagged", p1 < t.max_final_score, f"final score {p1:.2f} (must be < {t.max_final_score})"),
                  ("Small edit", float(s.edit_distance) <= t.max_edit, f"edit distance {float(s.edit_distance):.2f}"),
                  ("Meaning kept", float(s.similarity) >= t.min_similarity, f"similarity {float(s.similarity):.2f}"),
                  ("No contradiction", float(s.contradiction) <= t.max_contradiction, f"NLI contradiction {float(s.contradiction):.2f}"),
                  ("Fluent", float(s.ppl_ratio) <= t.max_ppl_ratio, f"perplexity ratio {float(s.ppl_ratio):.2f}")]
        if bool(s.unchanged) or p0 < 0.5:
            continue                          # show only sentences the detector flagged and the model changed
        rows.append({"domain": "news", "original": o.orig[i], "highlighted": json.loads(o.spans_occ[i]), "rewrite": o[NEWS_SYS][i],
                     "human_edit": o.gold[i], "accepted": all(c[1] for c in checks),
                     "checks": [{"name": a, "passed": bool(b), "detail": c} for a, b, c in checks]})
    rng = np.random.default_rng(seed)
    acc = [r for r in rows if r["accepted"]]
    rej = [r for r in rows if not r["accepted"]]
    pick = [acc[i] for i in rng.choice(len(acc), min(n_pass, len(acc)), replace=False)] + \
           [rej[i] for i in rng.choice(len(rej), min(n_fail, len(rej)), replace=False)]
    return pick, {"flagged_and_changed": len(rows), "accepted": len(acc)}


FIX_LABELS = [("negligen|misconduct|fraud|excluded|mandatory", "exception for gross negligence / what law forbids excluding"),
              ("notice|notify", "advance notice"), ("refund", "refund"), ("reason|cause", "a stated reason"),
              ("appeal|contest|review", "a way to appeal"), ("reject|decline|object|close|cancel", "right to reject or leave without penalty"),
              ("explicit|express|click|affirmative|only", "explicit acceptance"), ("residence|protection|deprive", "consumer's own law kept"),
              ("court|live|reside", "consumer's local courts"), ("optional|opt|choose|elect|option|small", "optional arbitration / small claims")]


def fix_names(found):
    import re
    names = []
    for pats in found.values():
        for p in pats:
            for key, lab in FIX_LABELS:
                if re.search(key, p) and lab not in names:
                    names.append(lab)
                    break
    return ", ".join(names) or "none found"


def legal_examples(n_pass=6, n_fail=4, seed=7):
    o = pd.read_csv(R / "legal_v3_outputs.csv", keep_default_na=False)
    it = pd.read_csv(R / "legal_v3_item_scores.csv")
    it = it[it.system == LEGAL_SYS].sort_values("item").reset_index(drop=True)
    rows = []
    for i in range(len(o)):
        cats = json.loads(o.predicted_categories[i])
        v = verify_legal(o.original[i], o[LEGAL_SYS][i], cats, contradiction=float(it.contradiction[i]))
        s = v.scores
        f = set(v.failures)
        checks = [("Fair fix added", not ({"no_remedy", "no_category", "unchanged"} & f), fix_names(s["remedies_added"])),
                  ("Original kept (≥85%)", "lost_content" not in f, f"{s['retention']:.0%} of original content words kept"),
                  ("Numbers, dates, parties kept", "entities" not in f, "all kept" if s["entity_keep"] >= 1 else f"missing: {s['entity_missing']}"),
                  ("Limited additions (≤45 words)", "too_much_added" not in f, f"{s['added_words']} words added"),
                  ("No contradiction (else human sign-off)", "rights_changed" not in f, f"NLI contradiction {s.get('contradiction', 0):.2f}")]
        rows.append({"domain": "legal", "original": o.original[i], "categories": cats, "rewrite": o[LEGAL_SYS][i],
                     "accepted": v.passed, "signoff": v.failures == ["rights_changed"],
                     "added": s["added_text"], "removed": s["removed_text"],
                     "checks": [{"name": a, "passed": bool(b), "detail": c} for a, b, c in checks]})
    rng = np.random.default_rng(seed)
    acc = [r for r in rows if r["accepted"]]
    rej = [r for r in rows if not r["accepted"]]
    pick = [acc[i] for i in rng.choice(len(acc), min(n_pass, len(acc)), replace=False)] + \
           [rej[i] for i in rng.choice(len(rej), min(n_fail, len(rej)), replace=False)]
    return pick, {"clauses": len(rows), "accepted": len(acc)}


def headline():
    j = lambda f: json.loads((R / f).read_text())
    pool = j("pipeline_pooled_cis.json")["variants"]
    nv, fin = pool["no_verifier(accept_first), occlusion spans"], pool["final(default thresholds, occlusion spans)"]
    leg = j("legal_final_v3.json")["systems"]
    rv = j("router_v2.json")
    return {"verifier_bad_without": nv["bad_among_accepted"], "verifier_bad_with": fin["bad_among_accepted"],
            "verifier_n_inputs": j("pipeline_pooled_cis.json")["n_inputs"],
            "legal_fixed_base_greedy": leg["base_greedy"]["fixed_rate"], "legal_fixed_sft_greedy": leg["legal_sft_greedy"]["fixed_rate"],
            "legal_fixed_sft_best": leg["legal_sft_best_of_n"]["fixed_rate"],
            "router_unseen_source": rv["loso_mean_embedding_accuracy"]}


def main():
    news, ns = news_examples()
    legal, ls = legal_examples()
    out = {"note": "Real outputs of the final system on held-out data; checks recomputed from saved scores. Nothing generated live.",
           "news": news, "legal": legal, "news_stats": ns, "legal_stats": ls, "headline": headline()}
    p = ROOT / "app" / "demo_examples.json"
    p.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {p}: {len(news)} news ({sum(r['accepted'] for r in news)} accepted), {len(legal)} legal ({sum(r['accepted'] for r in legal)} accepted)")
    print(json.dumps(out["headline"], indent=1))


if __name__ == "__main__":
    main()
