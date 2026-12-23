# Results summary (auto-generated from results/*.json)

## 1. News-vs-Legal router: shortcut audit

- Sources: {'news': ['BABE', 'WNC'], 'legal': ['CUAD_clauses', 'CLAUDETTE']}
- As-ingested (whole contracts vs news): length-only accuracy **1.000**, TF-IDF 0.987
- Clause-segmented: TF-IDF random split 0.971, grouped split 0.978, length-only 0.802, shuffled-label control 0.512
- Length-matched (20-60 words): TF-IDF 0.979, length-only 0.699
- Leave-one-source-out accuracy: {"BABE": 0.875, "WNC": 0.753, "CUAD_clauses": 0.705, "CLAUDETTE": 0.496}

## 2. Baselines

### News bias detection (BABE), accuracy / macro-F1 by validation regime

| regime | model | accuracy | macro-F1 |
|---|---|---|---|
| random_split | majority | 0.508 ± 0.000 | 0.337 ± 0.000 |
| random_split | length_only_lr | 0.554 ± 0.007 | 0.554 ± 0.008 |
| random_split | tfidf_lr | 0.726 ± 0.023 | 0.725 ± 0.023 |
| random_split | tfidf_svm | 0.711 ± 0.014 | 0.711 ± 0.015 |
| random_split | tfidf_cnb | 0.725 ± 0.006 | 0.724 ± 0.006 |
| grouped_by_article | majority | 0.535 ± 0.026 | 0.348 ± 0.011 |
| grouped_by_article | length_only_lr | 0.547 ± 0.011 | 0.546 ± 0.012 |
| grouped_by_article | tfidf_lr | 0.719 ± 0.005 | 0.717 ± 0.005 |
| grouped_by_article | tfidf_svm | 0.716 ± 0.006 | 0.715 ± 0.005 |
| grouped_by_article | tfidf_cnb | 0.731 ± 0.006 | 0.728 ± 0.006 |
| leave_one_outlet_out | majority | 0.283 ± 0.125 | 0.213 ± 0.076 |
| leave_one_outlet_out | length_only_lr | 0.397 ± 0.124 | 0.379 ± 0.124 |
| leave_one_outlet_out | tfidf_lr | 0.631 ± 0.055 | 0.577 ± 0.071 |
| leave_one_outlet_out | tfidf_svm | 0.643 ± 0.038 | 0.581 ± 0.056 |
| leave_one_outlet_out | tfidf_cnb | 0.648 ± 0.051 | 0.589 ± 0.055 |

### CLAUDETTE (TF-IDF LR): micro-F1 0.720, macro-F1 0.743, unfair-vs-fair F1 0.799
- zero_shot_llm_news: macro-F1 0.706, AUROC 0.758
- zero_shot_llm_legal_unfair_vs_fair: macro-F1 0.440, AUROC 0.683
