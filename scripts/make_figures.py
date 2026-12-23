"""Final paper figures, drawn only from results/ files (no numbers typed in by hand).

  python scripts/make_figures.py   -> figures/fig_*.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R, F = Path("results"), Path("figures")
F.mkdir(exist_ok=True)
J = lambda p: json.loads((R / p).read_text())
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def fig_rewriters():
    c = J("final/final_heldout_cis.json")["systems"]
    rows = [("Lexicon", "lexicon"), ("Delete occ. spans", "delete_occ_spans"), ("Prompted 1.5B", "llm_prompted_nospans"),
            ("LoRA, IG spans", "lora_sft_ig_seed0"), ("LoRA, no spans", "lora_sft_nospans_seed0"),
            ("LoRA, occ. spans (final)", "lora_sft_occ_seed0"), ("Human editors", "gold_reference")]
    s = R / "final" / "strong_llm_heldout_cis.json"
    if s.exists():
        c2 = json.loads(s.read_text())["systems"]
        c.update(c2)
        rows[3:3] = [("Qwen2.5-7B zero-shot", "qwen7b_zeroshot"), ("Qwen2.5-7B 3-shot", "qwen7b_3shot")]
    rows = [r for r in rows if r[1] in c]
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
    y = np.arange(len(rows))
    for a, (m, lab) in zip(ax, [("bias_drop_verifier_detector", "Bias drop, held-out detector"), ("bleu_vs_gold", "BLEU vs human rewrite")]):
        v = [c[k].get(m, {"value": 100 if m == "bleu_vs_gold" else np.nan, "ci_low": np.nan, "ci_high": np.nan}) for _, k in rows]
        val = np.array([x["value"] for x in v])
        err = np.array([[x["value"] - x["ci_low"], x["ci_high"] - x["value"]] for x in v]).T
        col = ["#c0392b" if "final" in r[0] else ("#7f8c8d" if "Human" in r[0] else "#2c7fb8") for r in rows]
        a.barh(y, val, xerr=np.nan_to_num(err), color=col, capsize=2)
        a.set_xlabel(lab)
    ax[0].set_yticks(y, [r[0] for r in rows])
    fig.suptitle("Rewriters on 500 held-out WNC pairs (95% bootstrap CI)")
    fig.tight_layout()
    fig.savefig(F / "fig_rewriters_heldout.png", dpi=200)


def fig_pipeline():
    v = J("final/pipeline_pooled_cis.json")["variants"]   # both held-out slices pooled (800 inputs)
    n = J("final/pipeline_pooled_cis.json")["n_inputs"]
    keys = [("No verifier", "no_verifier(accept_first), occlusion spans"), ("Verifier (final)", "final(default thresholds, occlusion spans)"),
            ("Verifier, calibrated", "calibrated thresholds, occlusion spans")]
    fig, ax = plt.subplots(1, 2, figsize=(7.5, 2.9))
    for a, (m, lab) in zip(ax, [("acceptance_rate", "Auto-accepted (share of inputs)"), ("bad_among_accepted", "Bad among accepted")]):
        val = np.array([v[k][m] for _, k in keys])
        lo = np.array([v[k][m + "_ci95"][0] for _, k in keys])
        hi = np.array([v[k][m + "_ci95"][1] for _, k in keys])
        a.bar(range(3), val, yerr=[val - lo, hi - val], color=["#7f8c8d", "#c0392b", "#e67e22"], capsize=3)
        a.set_xticks(range(3), [k[0] for k in keys], rotation=20)
        a.set_title(lab)
    fig.suptitle(f"End-to-end pipeline on {n} held-out inputs (95% CI)")
    fig.tight_layout()
    fig.savefig(F / "fig_pipeline_heldout.png", dpi=200)


def fig_verifier_risk_coverage():
    p = pd.concat([pd.read_csv(R / "final" / "final_pipeline_items.csv"), pd.read_csv(R / "final" / "pipeline_more_items.csv")], ignore_index=True)
    nv = p[p.variant.str.startswith("no_verifier") & p.accepted & (p.domain == "news")]
    bad = ((nv.reward_rev >= .5) | (nv.contradiction > .5)).values[np.argsort(-nv.verifier_drop.values, kind="stable")]
    n = len(bad)
    cov, risk = np.arange(1, n + 1) / n, np.cumsum(bad) / np.arange(1, n + 1)
    rc = J("final/pipeline_pooled_cis.json")["risk_coverage"]
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.plot(cov, risk, label=f"verifier order (AURC {rc['aurc_verifier_order']:.2f})", color="#c0392b")
    ax.axhline(bad.mean(), ls="--", color="#7f8c8d", label=f"accept all / random ({bad.mean():.2f})")
    ax.set_xlabel(f"coverage (share of {n} rewrites accepted)")
    ax.set_ylabel("risk (share bad)")
    ax.legend(frameon=False)
    ax.set_title("Verifier risk-coverage, held-out")
    fig.tight_layout()
    fig.savefig(F / "fig_verifier_risk_coverage.png", dpi=200)


def fig_explainers():
    e = J("g2_detectors_explain/explanation.json")
    fig, ax = plt.subplots(figsize=(5, 2.8))
    meth = ["occlusion", "ig", "attention", "random"]
    w = 0.38
    for i, (k, lab) in enumerate([(k, "BABE annotated words" if "BABE" in k else "WNC edited words") for k in e if isinstance(e[k], dict) and "occlusion" in e[k]]):
        ax.bar(np.arange(4) + i * w, [e[k][m]["top_k_precision"] for m in meth], w, label=lab)
    ax.set_xticks(np.arange(4) + w / 2, ["Occlusion", "Integrated Gradients", "Attention", "Random"])
    ax.set_ylabel("top-k precision vs human rationale")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(F / "fig_explainers.png", dpi=200)


def fig_ocr():
    """500 BABE test sentences (results/final/ocr_v2.json). Agreement is measured only on items OCR could read;
    a condition where OCR fails is drawn as a failure marker, because those items go to a human, not to the detector."""
    o = J("final/ocr_v2.json")["conditions"]
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.1), gridspec_kw={"width_ratios": [3, 2]})
    cols = {"noise": "#1f77b4", "blur": "#ff7f0e", "skew": "#2ca02c"}
    for kind in ("noise", "blur", "skew"):
        xs, ys = [0], [100 * o["clean_0"]["label_agreement_when_read"]]
        for lv in (1, 2, 3):
            v = o[f"{kind}_{lv}"]
            if v["label_agreement_when_read"] is not None and v["ocr_failure_rate"] < 0.5:
                xs.append(lv); ys.append(100 * v["label_agreement_when_read"])
            else:
                ax[0].scatter([lv], [50], marker="x", s=60, color=cols[kind], zorder=3)
        ax[0].plot(xs, ys, marker="o", color=cols[kind], label=kind)
    ax[0].text(2.5, 53, "heavy noise: OCR fails,\nsent to a human (x)", ha="center", fontsize=8, color="#1f77b4")
    ax[0].set_xticks([0, 1, 2, 3], ["clean", "1", "2", "3"])
    ax[0].set_ylim(45, 100)
    ax[0].set_xlabel("degradation severity")
    ax[0].set_ylabel("same label as clean text (%)")
    ax[0].set_title("Detector stability when OCR reads the text", fontsize=10)
    ax[0].legend(frameon=False, loc="lower left")
    lv = [f"{k}_{i}" for k in ("noise", "blur", "skew") for i in (1, 2, 3)]
    ax[1].bar(range(len(lv)), [100 * o[k]["ocr_failure_rate"] for k in lv], color=[cols[k.split("_")[0]] for k in lv])
    ax[1].set_xticks(range(len(lv)), [k.replace("_", " ") for k in lv], rotation=60, fontsize=8)
    ax[1].set_ylabel("OCR failures, sent to human (%)")
    ax[1].set_title("Routed to human review", fontsize=10)
    fig.suptitle(f"OCR robustness on {J('final/ocr_v2.json')['n']} test sentences", fontsize=11)
    fig.tight_layout()
    fig.savefig(F / "fig_ocr_robustness.png", dpi=200)


def fig_detectors():
    lg = J("g9_detectors_large/lexglue_protocol.json")
    pub = lg["published_reference"]["rows"]
    rows = [(k, v[1], None) for k, v in pub.items() if k in ("TFIDF+SVM", "DeBERTa", "RoBERTa-large", "Legal-BERT")]
    rows += [("LegalBERT (ours, 3 seeds)", 100 * lg["models"]["legal_reward"]["macro_f1"]["mean"], 100 * lg["models"]["legal_reward"]["macro_f1"]["std"]),
             ("Ensemble (ours)", 100 * lg["ensembles"]["all_models"]["macro_f1"], None)]
    ci = [100 * x for x in lg["ensembles"]["all_models"]["ci95"]["macro_f1"]]
    fig, ax = plt.subplots(figsize=(5, 2.8))
    y = np.arange(len(rows))
    val = [r[1] for r in rows]
    err = [[0] * len(rows), [0] * len(rows)]
    for i, r in enumerate(rows):
        if r[2] is not None:
            err[0][i] = err[1][i] = r[2]
    err[0][-1], err[1][-1] = val[-1] - ci[0], ci[1] - val[-1]
    ax.barh(y, val, xerr=err, color=["#7f8c8d"] * 4 + ["#c0392b"] * 2, capsize=2)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(70, 90)
    ax.set_xlabel("UNFAIR-ToS test macro-F1 (LexGLUE protocol)")
    fig.tight_layout()
    fig.savefig(F / "fig_lexglue.png", dpi=200)


if __name__ == "__main__":
    for f in (fig_rewriters, fig_pipeline, fig_verifier_risk_coverage, fig_explainers, fig_ocr, fig_detectors):
        f()
        print("ok", f.__name__)
