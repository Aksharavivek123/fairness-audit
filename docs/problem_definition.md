# Problem definition

**Fairness is defined per domain.**

| | News | Legal contracts / Terms of Service |
|---|---|---|
| Unfairness / bias | subjective, loaded or non-neutral wording (framing, epistemological, sensational bias) | unfair or one-sided clauses: unilateral change/termination, limitation of liability, content removal, contract by using, choice of law, jurisdiction, arbitration |
| Labelled data | BABE (expert sentence labels, annotated biased words), WNC (biased -> neutral Wikipedia edit pairs; edited words = gold rationale) | CLAUDETTE / Unfair-ToS (8 categories, via LexGLUE); CUAD only as segmentation + weak "risky clause" proxy |
| Intent preservation | same facts and claims, less loaded wording | same clause type, parties, amounts, dates, obligations; only the one-sided element softened |

**Pipeline:** input (text / PDF / image) -> preprocessing + OCR (with confidence) -> cleaning + segmentation (sentences / clauses) -> domain router (News | Legal | Unsure) -> per-segment agents: Detection -> Explanation (spans) -> Revision (span-guided) -> Verification (panel, retry loop) -> audit report; low confidence anywhere routes the item to human review; user accept/reject decisions are logged for future active learning.

**Non-claims.** The system flags and suggests; it gives no legal advice. CUAD risk flags are a weak proxy, not a fairness ground truth. WNC is Wikipedia text, not news. CLAUDETTE rewrites have no gold references, so legal revision is evaluated with verifiers plus a small human rating sheet.

**Honesty rules.** Every number comes from `results/*.json` written by code. Test sets are used once after tuning on validation. Any metric above 95% on a non-trivial task triggers the shortcut audit.
