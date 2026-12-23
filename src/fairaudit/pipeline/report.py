"""Collate results/*.json into results_summary.md and figures. Every number is read from a results file."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ..paths import RESULTS_DIR, FIGURES_DIR, ensure


def _j(n):
    p = RESULTS_DIR / f"{n}.json"
    return json.loads(p.read_text()) if p.exists() else None


def ms(d):
    return f"{d['mean']:.3f} ± {d['std']:.3f}" if isinstance(d, dict) and "mean" in d else "n/a"


def build():
    ensure(RESULTS_DIR, FIGURES_DIR)
    L = ["# Results summary (auto-generated from results/*.json)", ""]
    a = _j("router_audit")
    if a:
        L += ["## 1. News-vs-Legal router: shortcut audit", "", f"- Sources: {a['sources']}",
              f"- As-ingested (whole contracts vs news): length-only accuracy **{a['A_as_ingested']['length_only_acc']:.3f}**, TF-IDF {a['A_as_ingested']['tfidf_acc']:.3f}",
              f"- Clause-segmented: TF-IDF random split {a['B_clause_segmented']['tfidf_random_split'][0]:.3f}, grouped split {a['B_clause_segmented']['tfidf_grouped_split'][0]:.3f}, "
              f"length-only {a['B_clause_segmented']['length_only'][0]:.3f}, shuffled-label control {a['B_clause_segmented']['shuffled_label_control'][0]:.3f}"]
        if a.get("B_length_matched_20_60_words"):
            L.append(f"- Length-matched (20-60 words): TF-IDF {a['B_length_matched_20_60_words']['tfidf_acc']:.3f}, length-only {a['B_length_matched_20_60_words']['length_only_acc']:.3f}")
        if a.get("D_leave_one_source_out_acc"):
            L.append(f"- Leave-one-source-out accuracy: {json.dumps({k: (round(v, 3) if v is not None else None) for k, v in a['D_leave_one_source_out_acc'].items()})}")
        L.append("")
    b = _j("baselines")
    if b:
        L += ["## 2. Baselines", "", "### News bias detection (BABE), accuracy / macro-F1 by validation regime", "", "| regime | model | accuracy | macro-F1 |", "|---|---|---|---|"]
        for reg, v in b["news"].items():
            for m, x in v.items():
                L.append(f"| {reg} | {m} | {ms(x['accuracy'])} | {ms(x['macro_f1'])} |")
        if "legal" in b:
            t = b["legal"]["tfidf_lr"]
            L += ["", f"### CLAUDETTE (TF-IDF LR): micro-F1 {t['micro_f1']:.3f}, macro-F1 {t['macro_f1']:.3f}, unfair-vs-fair F1 {t['unfair_vs_fair_f1']:.3f}"]
        for k in ("zero_shot_llm_news", "zero_shot_llm_legal_unfair_vs_fair"):
            if k in b:
                L.append(f"- {k}: macro-F1 {b[k]['macro_f1']:.3f}, AUROC {b[k].get('auroc', float('nan')):.3f}")
        L.append("")
    d = _j("detectors")
    if d:
        L += ["## 3. Fine-tuned detectors", ""]
        for k, v in d.items():
            if isinstance(v, dict) and k != "_minutes":
                L.append(f"- **{k}**: " + ", ".join(f"{m}={ms(x) if isinstance(x, dict) and 'mean' in x else (round(x, 3) if isinstance(x, float) else x)}" for m, x in v.items() if not isinstance(x, (dict, list)) or (isinstance(x, dict) and 'mean' in x)))
        L.append("")
    e = _j("explanation")
    if e:
        L += ["## 4. Explanation quality", "", "| gold | method | top-k precision | IoU | AUPRC | comprehensiveness | sufficiency | n |", "|---|---|---|---|---|---|---|---|"]
        for g, ms_ in e.items():
            if g.startswith("_"):
                continue
            for m, x in ms_.items():
                f = lambda k: f"{x[k]:.3f}" if x.get(k) is not None else "n/a"
                L.append(f"| {g} | {m} | {f('top_k_precision')} | {f('iou')} | {f('auprc')} | {f('comprehensiveness')} | {f('sufficiency')} | {x['n']} |")
        L.append("")
    r = _j("revision")
    if r:
        L += ["## 5. Revision systems (news, WNC test)", "", "| system | bias drop (reward det.) | bias drop (held-out verifier det.) | similarity | contradiction rate | BLEU vs gold | edit dist. | unchanged |", "|---|---|---|---|---|---|---|---|"]
        for k, x in {**r["systems"], "GOLD (human)": r["gold_reference"]}.items():
            L.append(f"| {k} | {x['bias_drop_reward_detector']:.3f} | {x['bias_drop_verifier_detector']:.3f} | {x['similarity']:.3f} | {x['contradiction_rate']:.3f} | {x['bleu_vs_gold']:.1f} | {x['edit_distance']:.3f} | {x['unchanged_rate']:.3f} |")
        L.append("")
    p = _j("dpo")
    if p:
        L += ["## 6. DPO with verifier reward", "", f"- Preference pairs: {p['pairs']['n_pairs']}", f"- Reward-hacking check: {json.dumps(p['reward_hacking_check'])}", ""]
    ab = _j("ablation")
    if ab:
        L += ["## 7. Pipeline ablations", "", "| variant | flagged | auto-accepted | to human | mean attempts | indep. panel pass rate |", "|---|---|---|---|---|---|"]
        for k, x in ab.items():
            if isinstance(x, dict) and "n_flagged" in x:
                L.append(f"| {k} | {x['n_flagged']} | {x['auto_accepted']} | {x['sent_to_human']} | {x['mean_attempts']:.2f} | {x.get('independent_panel_pass_rate', float('nan')):.3f} |")
        if ab.get("risk_coverage"):
            plt.figure(figsize=(4.5, 3.2))
            rc = ab["risk_coverage"]
            plt.plot([x["coverage"] for x in rc], [x["accuracy"] for x in rc], "o-")
            plt.xlabel("coverage"); plt.ylabel("accuracy"); plt.title("Risk-coverage (news detector)"); plt.tight_layout()
            plt.savefig(FIGURES_DIR / "risk_coverage.png", dpi=160); plt.close()
        L.append("")
    o = _j("ocr_robustness")
    if o and "skipped" not in o:
        L += ["## 8. OCR robustness", "", "| condition | WER | OCR conf. | label agreement with clean text |", "|---|---|---|---|"]
        for k, x in o.items():
            if isinstance(x, dict):
                L.append(f"| {k} | {x['wer']:.3f} | {x['ocr_conf']:.1f} | {x['label_agreement_with_clean_text']:.3f} |")
    (RESULTS_DIR / "results_summary.md").write_text("\n".join(L))
    return "\n".join(L)


if __name__ == "__main__":
    print(build())
