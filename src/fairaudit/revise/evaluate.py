"""Revision metrics: bias reduction (two independent detectors), fidelity to gold, semantic
preservation, fluency, edit size and verifier pass rate.

Pass items={} to also get per-item scores (one list per column, same order as origs); stages write them
to *_item_scores.csv so bootstrap CIs can be computed later without a GPU (scripts/revision_cis.py)."""
import numpy as np
from ..verify.components import word_edit_distance, entity_preservation


def evaluate_revisions(origs, revs, golds=None, reward_det=None, verifier_det=None, embedder=None, nli=None, fluency=None, panel=None, domain="news", items=None):
    it = {}
    m = {"n": len(origs)}
    unchanged = [o.strip() == r.strip() for o, r in zip(origs, revs)]
    ed = [word_edit_distance(o, r) for o, r in zip(origs, revs)]
    it.update(unchanged=unchanged, edit_distance=ed, over_edit=[e > 0.6 for e in ed])
    m["unchanged_rate"] = float(np.mean(unchanged))
    m["edit_distance"] = float(np.mean(ed))
    m["over_edit_rate"] = float(np.mean(it["over_edit"]))
    for name, det in [("reward_detector", reward_det), ("verifier_detector", verifier_det)]:
        if det is not None:
            p0, p1 = np.asarray(det(list(origs))), np.asarray(det(list(revs)))
            m[f"bias_drop_{name}"] = float((p0 - p1).mean())
            m[f"flipped_{name}"] = float(((p0 >= .5) & (p1 < .5)).sum() / max(1, (p0 >= .5).sum()))
            it.update({f"p_orig_{name}": p0.tolist(), f"p_rev_{name}": p1.tolist()})
    if golds is not None:
        import sacrebleu
        m["bleu_vs_gold"] = float(sacrebleu.corpus_bleu(list(revs), [list(golds)]).score)
        m["chrf_vs_gold"] = float(sacrebleu.corpus_chrf(list(revs), [list(golds)]).score)
    if embedder is not None:
        a, b = embedder.encode(list(origs)), embedder.encode(list(revs))
        sim = (a * b).sum(1)
        m["similarity"] = float(sim.mean())
        it["similarity"] = np.asarray(sim, dtype=float).tolist()
    if nli is not None:
        c = [nli.bidirectional(o, r)["contradiction"] for o, r in zip(origs, revs)]
        m["contradiction_mean"] = float(np.mean(c)); m["contradiction_rate"] = float(np.mean(np.array(c) > .5))
        it["contradiction"] = [float(x) for x in c]
    if fluency is not None:
        pr = [fluency.perplexity(r) / max(fluency.perplexity(o), 1e-6) for o, r in zip(origs, revs)]
        m["ppl_ratio"] = float(np.mean(pr))
        it["ppl_ratio"] = [float(x) for x in pr]
    if domain == "legal":
        ek = [entity_preservation(o, r)[0] for o, r in zip(origs, revs)]
        m["entity_keep"] = float(np.mean(ek))
        it["entity_keep"] = [float(x) for x in ek]
    if panel is not None:
        ps = [panel.verify(o, r).passed for o, r in zip(origs, revs)]
        m["verifier_pass_rate"] = float(np.mean(ps))
        it["verifier_pass"] = ps
    if items is not None:
        items.update(it)
    return m


def item_frame(per_system):
    """Long table: one row per (system, item) from {system: items-dict} filled by evaluate_revisions."""
    import pandas as pd
    frames = []
    for sysname, it in per_system.items():
        d = pd.DataFrame(it)
        d.insert(0, "item", range(len(d)))
        d.insert(0, "system", sysname)
        frames.append(d)
    return pd.concat(frames, ignore_index=True)
