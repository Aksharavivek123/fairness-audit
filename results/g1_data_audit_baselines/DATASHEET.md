# Data v2 datasheet

| table | rows |
|---|---|
| BABE | 3673 |
| CUAD_clauses | 55031 |
| WNC_pairs | 30000 |
| CLAUDETTE | 9414 |

## Router source mix

|                  |   rows |
|:-----------------|-------:|
| ('BABE', 0)      |   3673 |
| ('CLAUDETTE', 1) |   4000 |
| ('CUAD', 1)      |   4000 |
| ('WNC', 0)       |   4000 |

## Split sizes

- BABE: train=2627, test=527, val=519
- CUAD clauses: train=40384, test=8031, val=6616
- WNC pairs: train=21428, test=4286, val=4286

## Known issues
- WNC is Wikipedia text, not news; used for edit-pair training/rationales, not as news-domain evidence.
- CUAD has no gold fairness labels; `weak_risky` is a proxy from clause categories.
- Splits are grouped (article / contract / revision) so no group spans two splits.
- CLAUDETTE uses the official LexGLUE train/val/test splits (no document id available for regrouping).