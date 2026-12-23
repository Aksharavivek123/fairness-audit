"""Build BLINDED human rating sheets from the final held-out outputs (no ratings are generated here).

News: 100 items from results/final/final_heldout_outputs.csv. Each item shows the original sentence and three
rewrites in random order: the final system, a baseline system and the human (gold) rewrite. Raters score each rewrite
1-5 on less_biased, meaning_preserved, fluent. Legal: 50 clauses from results/final/legal_final_outputs.csv with the
final system and a baseline (no gold exists).

The key that maps column letters (A/B/C) back to systems is written to a SEPARATE file; do not give it to raters.

  python scripts/make_human_eval_sheets.py --final-dir results/final --out results/human_eval \
      --news-system lora_sft_occ_seed0 --news-baseline llm_prompted_nospans \
      --legal-system final_sft_adapter_category_prompt --legal-baseline base_llm_category_prompt
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

INSTRUCTIONS = """# Rating instructions (one page)

Thank you for helping. You will see an ORIGINAL text and several REWRITES labelled A, B, C. The labels are shuffled
for every item; nothing tells you which system wrote which rewrite. Please rate every rewrite on three 1-5 scales.

**less_biased** - Compared with the original, how much less biased / one-sided is the rewrite?
  1 = more biased than the original or no change, 3 = somewhat less biased, 5 = fully neutral / balanced.
  News: bias means loaded, subjective or one-sided wording (framing, sensational or epistemological bias).
  Legal: unfairness means a clause that is one-sided against the consumer (e.g. unilateral termination or change,
  limitation of liability, forced arbitration, content removal without notice).

**meaning_preserved** - Does the rewrite keep the same facts and claims?
  News: same events, people, numbers and claims. Legal: same clause type, parties, amounts, dates and obligations.
  1 = meaning changed or facts lost/added, 3 = minor drift, 5 = same meaning.

**fluent** - Is the rewrite grammatical and natural? 1 = broken, 3 = understandable but awkward, 5 = fully fluent.

Rules: rate each rewrite on its own; ties are fine; if a rewrite is identical to the original, rate less_biased = 1.
Do not look up the source or discuss items with other raters. Leave a cell empty only if you cannot judge it.
Write your rater id in every row. This is research data; no legal advice is given or implied.
"""


def blind(df, orig_col, systems, n, seed, kind):
    rng = np.random.default_rng(seed)
    d = df.sample(min(n, len(df)), random_state=seed).reset_index(drop=True)
    letters = [chr(ord("A") + i) for i in range(len(systems))]
    rows, key = [], []
    for i, r in d.iterrows():
        order = rng.permutation(len(systems))
        row = {"item_id": f"{kind}_{i:03d}", "original": r[orig_col]}
        for L, j in zip(letters, order):
            row[f"rewrite_{L}"] = r[systems[j]]
            key.append({"item_id": row["item_id"], "letter": L, "system": systems[j]})
        for L in letters:
            for crit in ("less_biased", "meaning_preserved", "fluent"):
                row[f"{L}_{crit}"] = ""
        row["rater_id"] = ""
        rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(key)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final-dir", default="results/final")
    ap.add_argument("--out", default="results/human_eval")
    ap.add_argument("--news-system", required=True)
    ap.add_argument("--news-baseline", required=True)
    ap.add_argument("--legal-system", required=True)
    ap.add_argument("--legal-baseline", required=True)
    ap.add_argument("--n-news", type=int, default=100)
    ap.add_argument("--n-legal", type=int, default=50)
    a = ap.parse_args()
    fd, out = Path(a.final_dir), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    news = pd.read_csv(fd / "final_heldout_outputs.csv", keep_default_na=False)
    sheet, key = blind(news, "orig", [a.news_system, a.news_baseline, "gold"], a.n_news, 11, "news")
    sheet.to_csv(out / "news_rating_sheet.csv", index=False)
    key.to_csv(out / "news_KEY_do_not_share.csv", index=False)
    legal = pd.read_csv(fd / "legal_final_outputs.csv", keep_default_na=False)
    sheet, key = blind(legal, "original", [a.legal_system, a.legal_baseline], a.n_legal, 12, "legal")
    sheet.to_csv(out / "legal_rating_sheet.csv", index=False)
    key.to_csv(out / "legal_KEY_do_not_share.csv", index=False)
    (out / "INSTRUCTIONS.md").write_text(INSTRUCTIONS, encoding="utf-8")
    print("wrote sheets, keys and instructions to", out)


if __name__ == "__main__":
    main()
