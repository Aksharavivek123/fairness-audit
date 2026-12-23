"""95% bootstrap CIs and paired bootstrap tests for the news revision systems (CPU, no models).

Text metrics (unchanged / edit distance / over-edit / corpus BLEU and chrF vs gold) come straight from the
saved rewrites; detector, similarity, NLI and fluency metrics need the per-item scores written by the
`revision_rescore*` (or a re-run `revision`) stages.

  python scripts/revision_cis.py --outputs results/g3_revision/revision_outputs.csv \
      [--item-scores results/g7_grouped/revision_item_scores.csv] [--reference results/g3_revision/revision.json] \
      --out results/g7_grouped/revision_cis.json

Several output files over the same test items (same orig/gold order) can be combined, e.g. to compare the
occlusion-span rewrites (group 8) with the group-3 systems:

  python scripts/revision_cis.py --outputs results/g3_revision/revision_outputs.csv results/g8_round2/revision_occlusion_outputs.csv \
      --item-scores results/g7_grouped/revision_item_scores.csv results/g8_round2/revision_occlusion_item_scores.csv \
      --reference results/g3_revision/revision.json results/g8_round2/revision_occlusion.json \
      --compare lora_sft_occ_spans:lora_sft_nospans lora_sft_occ_spans:lora_sft_spans lora_sft_occ_spans:gold_reference \
      --out results/g8_round2/revision_occlusion_cis.json
"""
import argparse, json, platform, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from fairaudit.eval.metrics import bootstrap_stat_ci, paired_bootstrap_stat, mean_stat, ratio_stat
from fairaudit.verify.components import word_edit_distance

HIGHER_BETTER = {"bias_drop_verifier_detector", "bias_drop_reward_detector", "flipped_verifier_detector", "flipped_reward_detector",
                 "bleu_vs_gold", "chrf_vs_gold", "similarity"}
COMPARISONS = [  # (A, B, question)
    ("lora_sft_nospans", "llm_prompted_nospans", "H3: LoRA-SFT vs prompting (same LLM, no spans)"),
    ("lora_sft_spans", "llm_prompted_spans", "H3: LoRA-SFT vs prompting (predicted spans)"),
    ("lora_sft_nospans", "lora_sft_spans", "Addition B: no spans vs predicted spans"),
    ("lora_sft_spans", "lora_sft_randspans", "Addition B: predicted vs random spans"),
    ("lora_sft_spans", "flan_t5_spans", "LoRA-SFT vs FLAN-T5 (predicted spans)"),
    ("lora_sft_nospans", "gold_reference", "LoRA-SFT vs the human rewrite"),
]


def corpus_stat(metric, hyps, refs):
    """stat(idx) for corpus BLEU / chrF from per-sentence sufficient statistics (sacrebleu), so a resample
    costs a sum instead of a re-tokenisation."""
    st = np.asarray(metric._extract_corpus_statistics(list(hyps), [list(refs)]), dtype=float)
    return lambda i: float(metric._compute_score_from_stats(st[i].sum(0).tolist()).score)


def stats_for(system, outs, items):
    """{metric: stat(idx)} for one system."""
    o, g = outs.orig.tolist(), outs.gold.tolist()
    r = g if system == "gold_reference" else outs[system].tolist()
    ed = np.array([word_edit_distance(a, b) for a, b in zip(o, r)])
    s = {"unchanged_rate": mean_stat([a.strip() == b.strip() for a, b in zip(o, r)]), "edit_distance": mean_stat(ed),
         "over_edit_rate": mean_stat(ed > 0.6)}
    if system != "gold_reference":
        from sacrebleu.metrics import BLEU, CHRF
        s["bleu_vs_gold"], s["chrf_vs_gold"] = corpus_stat(BLEU(), r, g), corpus_stat(CHRF(), r, g)
    if items is not None and system in set(items.system):
        it = items[items.system == system].sort_values("item")
        assert len(it) == len(outs), f"{system}: {len(it)} item scores for {len(outs)} outputs"
        for det in ("verifier_detector", "reward_detector"):
            if f"p_orig_{det}" in it:
                p0, p1 = it[f"p_orig_{det}"].values, it[f"p_rev_{det}"].values
                s[f"bias_drop_{det}"] = mean_stat(p0 - p1)
                s[f"flipped_{det}"] = ratio_stat((p0 >= .5) & (p1 < .5), p0 >= .5)
        for col, name, f in [("similarity", "similarity", None), ("contradiction", "contradiction_rate", lambda c: c > .5), ("ppl_ratio", "ppl_ratio", None)]:
            if col in it:
                v = it[col].values.astype(float)
                s[name] = mean_stat(f(v) if f else v)
    return s


def load_outputs(paths):
    """Combine system columns of several output files over the same items (checked: identical orig and gold)."""
    outs = pd.read_csv(paths[0], keep_default_na=False)
    for p in paths[1:]:
        o = pd.read_csv(p, keep_default_na=False)
        assert len(o) == len(outs) and (o.orig.values == outs.orig.values).all() and (o.gold.values == outs.gold.values).all(), f"{p}: different test items"
        new = [c for c in o.columns if c not in ("orig", "gold") and not c.startswith("spans")]
        assert not set(new) & set(outs.columns), f"{p}: duplicate system names {set(new) & set(outs.columns)}"
        outs = pd.concat([outs, o[new]], axis=1)
    return outs


def load_items(paths):
    """Concatenate per-item score files; gold_reference rows are kept from the first file only."""
    if not paths:
        return None
    frames = [pd.read_csv(p) for p in paths]
    return pd.concat([frames[0]] + [f[f.system != "gold_reference"] for f in frames[1:]], ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", nargs="+", required=True)
    ap.add_argument("--item-scores", nargs="*", default=[])
    ap.add_argument("--reference", nargs="*", default=[], help="JSONs whose point estimates must be reproduced")
    ap.add_argument("--compare", nargs="*", default=None, help="A:B pairs (default: the group-3 comparisons)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    outs = load_outputs(a.outputs)
    items = load_items(a.item_scores)
    systems = [c for c in outs.columns if c not in ("orig", "gold") and not c.startswith("spans")] + ["gold_reference"]
    comparisons = COMPARISONS if a.compare is None else [(*c.split(":"), f"{c.split(':')[0]} vs {c.split(':')[1]}") for c in a.compare]
    n = len(outs)
    stats = {k: stats_for(k, outs, items) for k in systems}
    res = {"n_items": n, "n_boot": a.n_boot, "seed": a.seed, "ci": "95% percentile bootstrap over test items",
           "sources": {"outputs": a.outputs, "item_scores": a.item_scores},
           "python": platform.python_version(), "systems": {}, "paired": []}
    for k, st in stats.items():
        res["systems"][k] = {m: bootstrap_stat_ci(f, n, a.n_boot, a.seed) for m, f in st.items()}
    for A, B, q in comparisons:
        if A not in stats or B not in stats:
            print(f"skip comparison {A} vs {B}: system missing")
            continue
        for m in sorted(set(stats[A]) & set(stats[B])):
            hb = m in HIGHER_BETTER
            sa, sb = stats[A][m], stats[B][m]
            r = paired_bootstrap_stat(sa, sb, n, 2 * a.n_boot, a.seed) if hb else paired_bootstrap_stat(sb, sa, n, 2 * a.n_boot, a.seed)
            res["paired"].append({"question": q, "A": A, "B": B, "metric": m, "better": "higher" if hb else "lower",
                                  "advantage_A": r["diff"], "ci_low": r["ci_low"], "ci_high": r["ci_high"],
                                  "p_A_not_better": r["p_not_better"],
                                  "note": "advantage_A = A - B if higher is better, else B - A (positive = A better)"})
    if a.reference:
        ref_sys, ref_gold = {}, None
        for p in a.reference:
            ref = json.loads(Path(p).read_text())
            ref_sys.update(ref.get("systems", {}))
            ref_gold = ref_gold or ref.get("gold_reference")
        diffs = {}
        for k, v in res["systems"].items():
            rv = (ref_gold or {}) if k == "gold_reference" else ref_sys.get(k, {})
            for m, c in v.items():
                if m in rv:
                    diffs[f"{k}.{m}"] = abs(c["value"] - rv[m])
        res["point_estimate_check"] = {"reference": a.reference, "n_checked": len(diffs), "max_abs_diff": max(diffs.values()) if diffs else None,
                                       "worst": max(diffs, key=diffs.get) if diffs else None}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print("wrote", a.out, "| systems", len(res["systems"]), "| paired tests", len(res["paired"]), "| check", res.get("point_estimate_check"))


if __name__ == "__main__":
    main()
