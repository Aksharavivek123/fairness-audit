# Results summary (Kaggle runs, 2026-10-19/20)

Every number here is copied from the JSON files in the listed folders. Synthetic fixtures and sanity-run (tiny subset) numbers are not reported anywhere.

| Folder | Kaggle kernel | Stages |
|---|---|---|
| `g1_data_audit_baselines/` | `fairaudit-g1-data` (CPU) | data v2, router shortcut audit, baselines, zero-shot LLM |
| `g2_detectors_explain/` | `fairaudit-g2` | detectors (3 seeds), calibration, cross-dataset, explanations |
| `g3_revision/` | `fairaudit-g3` | LoRA-SFT, FLAN-T5, prompted LLM, baselines on 500 WNC pairs |
| `g4_dpo/` | `fairaudit-g4` | DPO with verifier reward, reward-hacking check |
| `g5_legal/` | `fairaudit-g5` | legal revision on 172 clauses, human rating sheet |
| `g6_ablation_ocr/` | `fairaudit-g6`, `fairaudit-g6b` | OCR robustness, end-to-end ablations, risk–coverage |
| `g7_grouped/` | `fairaudit-g7-grouped` | RoBERTa vs TF-IDF vs zero-shot under random / article-grouped / leave-one-outlet-out splits; per-item re-scoring of g3 rewrites + bootstrap CIs (`revision_cis.json`, from `scripts/revision_cis.py`) |
| `g8_round2/` | `fairaudit-g8`, `fairaudit-g7-occ` | occlusion-span revision (+ CIs), legal v2, verifier calibration, pipeline v2 |
| `phase0_real_data/` | earlier local run | phase-0 audit (superseded by g1 for reporting) |

## FINAL headline results (fresh held-out data, evaluated once; added 2026-10-22)

Sources: `results/final/*.json`, CIs in `results/final/*_cis.json`. Everything below this section is **development** unless it says otherwise (`reports/TEST_USE_AUDIT.md`).

| Result | Number |
|---|---|
| Final rewriter (LoRA 1.5B + occlusion spans), bias drop on 500 held-out WNC pairs | 0.070 ± 0.002 (3 seeds) vs human editors 0.061; paired +0.010 [0.001, 0.020], i.e. comparable to human editors |
| Occlusion spans vs no spans | +0.005 to +0.011 (significant on 2 of 3 seeds), a modest effect with slightly more contradictions |
| Delete-flagged-words baseline | 0.073, matches the rewriter, so detector drop alone is gameable |
| Qwen2.5-7B-Instruct (zero-shot / 3-shot) | bias drop 0.089 / 0.054, BLEU 37 / 49 (ours 87) |
| Pipeline without verifier (800 held-out inputs, 2 slices pooled) | 22.3% auto-accepted, **53.9% [46.3, 61.1]** of them bad, 70 rewrites of already-neutral inputs |
| Pipeline with verifier (final) | 5.8% auto-accepted, **26.1% [14.0, 39.1]** bad (calibrated thresholds: 3.5%, 10.7% [0, 22.7]); AURC 0.386 [0.300, 0.482] vs 0.539 |
| Official WNC test (Pryzant et al. protocol, 1,000 pairs) | ours 33.3 ± 1.0% exact match (39.7% without spans) vs MODULAR 45.80 / CONCURRENT 44.87; **below the 2020 state of the art** |
| CLAUDETTE with the LexGLUE protocol | LegalBERT 96.0 / 83.5 µ/m-F1 vs published 96.0 / 83.0 (reproduction); ensemble 96.3 / 85.0 |
| Router hard cases | 93.0–99.6% TF-IDF accuracy; the unsure band catches 6–7%; a near-trivial task |
| Router, 10 sources (CPU) | 95% on familiar sources; **84.4% on an unseen source** (90.3% excluding ECtHR court judgments, which fail at 32%); old 4-source setup 74% |
| OCR, 500 sentences | 95–98% same label under mild damage; heavy noise = 100% OCR failure, all routed to a human (the old "60% agreement" was an artefact) |
| Legal rewriting (230 held-out clauses, contract rules v2) | base greedy 29.6% → self-trained legal adapter 44.3% (+14.8 [7.8, 22.2]); best of 9: 81.3% (acceptance rate); the LLM judge does **not** confirm it is fairer (0.43–0.48) but finds it keeps the clause's meaning better (0.61) |
| Automatic LLM judge (Phi-4, 300 items) | final rewriter vs human edits: 0.42–0.44 win rate (slightly below humans); does not confirm the span gain; favours 7B paraphrase even over human edits |
| Human ratings | not collected (user decision) |

## Headline numbers

| Component | Result | vs baseline |
|---|---|---|
| Router shortcut | TF-IDF 0.979 length-matched; shuffled labels 0.512 | earlier "97%" is a vocabulary shortcut |
| BABE bias detection | RoBERTa macro-F1 0.799 ± 0.010 (3 seeds, data-v2 article-grouped split) | TF-IDF 0.725 ± 0.023; zero-shot Qwen 0.706 |
| BABE, grouped / outlet held out (g7) | RoBERTa 0.815 ± 0.016 grouped by article; 0.718 ± 0.046 leave-one-outlet-out (8 outlets); pooled 0.802 [0.789, 0.815] | TF-IDF 0.721 / 0.577 / 0.617 [0.599, 0.634]; zero-shot 0.712 / 0.596 / 0.622; RoBERTa better on 8/8 outlets vs TF-IDF, 6/8 vs zero-shot (paired p < 0.05) |
| CLAUDETTE unfair clauses | LegalBERT macro-F1 0.816 ± 0.011 (3 seeds) | TF-IDF 0.743 |
| Calibration | ECE 0.129 → 0.062 (temperature scaling) | |
| Explanations (BABE gold) | occlusion top-k precision 0.418, AUPRC 0.511 | IG 0.201 / 0.312; attention 0.193 / 0.308; random 0.074 / 0.184 |
| News revision (WNC) | LoRA-SFT no spans: held-out bias drop 0.060 [0.047, 0.074], flipped 0.573 [0.475, 0.675], BLEU 89.7 [88.6, 90.8], over-edit 0.000 | human rewrite 0.057 [0.045, 0.070] / 0.512 (difference vs LoRA-SFT not significant, p = 0.17); prompted Qwen larger drop 0.081 [0.066, 0.097] but BLEU 9.1, over-edit 0.866 |
| Span guidance (round 1, IG spans) | predicted spans 0.030 [0.020, 0.041] drop; random 0.015 [0.006, 0.024]; none 0.060 | none > predicted (p < 0.001) > random (p = 0.003): IG spans hurt |
| **Span guidance (round 2, occlusion spans, g8)** | LoRA-SFT + occlusion spans: drop 0.068, flipped 0.634, BLEU 88.8 | vs IG spans +0.038 [0.028, 0.050] drop (p ≤ 0.01); vs no spans a modest +0.008 [0.001, 0.015] (p = 0.008), BLEU −0.9; comparable to human editors (detector-measured +0.012 [0.004, 0.020]; not a human judgment). Development set. |
| DPO | held-out drop 0.030 → 0.028; no reward hacking | no gain over SFT |
| Legal revision | round 1: ≤ 6% flipped, panel pass ≤ 3.5%; round 2 (category remedies, g8): SFT adapter flipped 0.067, pass 0.052; base flipped 0.101, pass 0.012 | modest gain; still the weakest component |
| OCR | label agreement 0.93–0.97 (mild), 0.60 (heavy noise) | |
| Ablation | round 1 full: 6 / 103 flagged auto-accepted; round 2 (occlusion spans, default thresholds): 13 / 103; no verifier: 96 accepted, panel pass 0.052 (r1) / 0.124 (r2) | verification essential but strict; human-calibrated thresholds were stricter (9 / 103), not adopted |
| Risk–coverage | accuracy 0.797 (100%) → 0.902 (61.7% coverage) | |

## Hypotheses
- **H1** (contextual detectors beat TF-IDF and zero-shot under grouped / cross-source splits): **supported for news (BABE)**. RoBERTa beats both baselines in every random and article-grouped fold and, with whole outlets held out, on 8/8 outlets vs TF-IDF and 6/8 vs zero-shot (paired bootstrap p < 0.05); pooled outlet-held-out macro-F1 is 0.802 vs 0.617 / 0.622. Outlet shift costs RoBERTa about 0.10 macro-F1 (0.815 → 0.718 per-outlet mean), so robustness is not complete. The cross-dataset transfer BABE→WNC is still weak (0.524). For legal (CLAUDETTE) the claim rests on the official split only, because there are no document ids for grouping.
- **H2** (gradient attributions align best with rationales): **not supported**; occlusion is best, IG ≈ attention.
- **H3** (LoRA-SFT beats prompting; DPO improves further without hacking): first part supported on intent preservation (BLEU +80.6, similarity +0.135, over-edit 0 vs 0.866; all p < 0.001), although prompting gives a significantly larger raw detector drop (0.081 vs 0.060); DPO part **not supported** (no gain, no hacking; no CIs yet).
- **H4** (verification loop + abstention raise intent preservation at small cost): quality gain supported; the coverage cost is large, not small.

## Not yet done
Bootstrap CIs for DPO, legal and ablation metrics (stages now save per-item scores, so the next run will produce them); training-seed variance for the rewriters; grouped evaluation of the legal detector (no document ids); human ratings and verifier meta-evaluation; tuning verifier thresholds for coverage.
