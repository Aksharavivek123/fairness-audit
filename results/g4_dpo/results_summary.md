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

## 3. Fine-tuned detectors

- **news_babe_reward_detector**: accuracy=0.800 ± 0.010, macro_f1=0.799 ± 0.010, mcc=0.603 ± 0.019, auroc=0.881 ± 0.001, ece=0.062 ± 0.011, ece_uncalibrated=0.129 ± 0.035
- **news_babe_verifier_detector**: accuracy=0.806 ± 0.000, macro_f1=0.805 ± 0.000, auroc=0.887 ± 0.000
- **cross_babe_to_wnc**: accuracy=0.559, macro_f1=0.524, precision=0.628, recall=0.288, f1=0.395, mcc=0.14, kappa=0.117, auroc=0.594, pr_auc=0.59, brier=0.301, ece=0.232
- **wnc_in_domain**: accuracy=0.738, macro_f1=0.738, auroc=0.818
- **cross_wnc_to_babe**: accuracy=0.664, macro_f1=0.664, precision=0.626, recall=0.733, f1=0.675, mcc=0.336, kappa=0.332, auroc=0.737, pr_auc=0.686, brier=0.213, ece=0.075
- **legal_claudette_reward_detector**: micro_f1=0.796 ± 0.006, macro_f1=0.816 ± 0.011
- **legal_claudette_verifier_detector**: micro_f1=0.724, macro_f1=0.731

## 4. Explanation quality

| gold | method | top-k precision | IoU | AUPRC | comprehensiveness | sufficiency | n |
|---|---|---|---|---|---|---|---|
| BABE_test_gold=annotated_biased_words | ig | 0.201 | 0.153 | 0.312 | 0.083 | 0.036 | 200 |
| BABE_test_gold=annotated_biased_words | occlusion | 0.418 | 0.353 | 0.511 | 0.241 | -0.071 | 200 |
| BABE_test_gold=annotated_biased_words | attention | 0.193 | 0.149 | 0.308 | 0.074 | 0.044 | 200 |
| BABE_test_gold=annotated_biased_words | random | 0.074 | 0.052 | 0.184 | 0.010 | 0.119 | 200 |
| WNC_test_gold=edited_words | ig | 0.128 | 0.127 | 0.247 | -0.005 | -0.086 | 200 |
| WNC_test_gold=edited_words | occlusion | 0.378 | 0.375 | 0.502 | 0.148 | -0.222 | 200 |
| WNC_test_gold=edited_words | attention | 0.035 | 0.033 | 0.162 | 0.019 | -0.072 | 200 |
| WNC_test_gold=edited_words | random | 0.062 | 0.062 | 0.179 | -0.043 | -0.052 | 200 |

## 5. Revision systems (news, WNC test)

| system | bias drop (reward det.) | bias drop (held-out verifier det.) | similarity | contradiction rate | BLEU vs gold | edit dist. | unchanged |
|---|---|---|---|---|---|---|---|
| delete_pred_spans | 0.013 | 0.016 | 0.904 | 0.018 | 77.7 | 0.102 | 0.016 |
| lexicon | 0.007 | 0.007 | 0.999 | 0.000 | 91.2 | 0.003 | 0.948 |
| llm_prompted_spans | 0.110 | 0.054 | 0.800 | 0.038 | 18.1 | 0.702 | 0.006 |
| llm_prompted_nospans | 0.137 | 0.081 | 0.840 | 0.022 | 9.1 | 0.792 | 0.000 |
| lora_sft_spans | 0.043 | 0.030 | 0.968 | 0.088 | 85.1 | 0.083 | 0.050 |
| lora_sft_nospans | 0.086 | 0.060 | 0.975 | 0.040 | 89.7 | 0.075 | 0.034 |
| lora_sft_randspans | 0.018 | 0.015 | 0.974 | 0.058 | 83.8 | 0.091 | 0.090 |
| flan_t5_spans | 0.028 | 0.015 | 0.968 | 0.062 | 87.4 | 0.054 | 0.288 |
| GOLD (human) | 0.092 | 0.057 | 0.974 | 0.034 | 100.0 | 0.063 | 0.000 |

## 6. DPO with verifier reward

- Preference pairs: 433
- Reward-hacking check: {"reward_detector_gain": -0.0017259791493415833, "heldout_verifier_gain": -0.0027878955006599426, "interpretation": "A large reward-detector gain with a small held-out gain indicates reward hacking."}
