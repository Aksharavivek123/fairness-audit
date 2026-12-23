"""OCR robustness: render test sentences to images, degrade, OCR, and measure word error rate and the
change in detector score. Replaces the VisualNews plan (VisualNews has no fairness labels)."""
import numpy as np
import pandas as pd
from . import ocr as O


def wer(ref, hyp):
    r, h = ref.split(), hyp.split()
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        p, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            c = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, p + (r[i - 1] != h[j - 1]))
            p = c
    return d[-1] / max(1, len(r))


def render(text, width=900, font_scale=0.8):
    import cv2
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)[0][0] > width - 40:
            lines.append(cur); cur = w
        else:
            cur = t
    lines.append(cur)
    img = np.full((40 + 32 * len(lines), width, 3), 255, np.uint8)
    for i, l in enumerate(lines):
        cv2.putText(img, l, (20, 40 + 32 * i), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), 1, cv2.LINE_AA)
    return img


def degrade(img, kind, level, seed=0):
    import cv2
    rng = np.random.default_rng(seed)
    if kind == "noise":
        return np.clip(img + rng.normal(0, 25 * level, img.shape), 0, 255).astype(np.uint8)
    if kind == "blur":
        k = int(2 * level + 1)
        return cv2.GaussianBlur(img, (k, k), 0)
    if kind == "skew":
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), 2.0 * level, 1)
        return cv2.warpAffine(img, M, (w, h), borderValue=(255, 255, 255))
    return img


def run(cfg, v2_dir, model_root, n=60):
    if not O.available():
        return {"skipped": "tesseract binary not installed (apt-get install -y tesseract-ocr)"}
    from ..detect.train_encoder import Detector
    b = pd.read_csv(f"{v2_dir}/news_babe.csv")
    te = b[(b.split == "test")].head(n)
    det = Detector(f"{model_root}/news_reward/seed0/best")
    base = det.proba(te.text.tolist())
    res = {}
    for kind, levels in [("clean", [0]), ("noise", [1, 2, 3]), ("blur", [1, 2, 3]), ("skew", [1, 2, 3])]:
        for lv in levels:
            wers, confs, hyps = [], [], []
            for t in te.text:
                im = degrade(render(t), kind, lv)
                h, c = O.ocr_image(im)
                wers.append(wer(t, h)); confs.append(c); hyps.append(h)
            p = det.proba(hyps)
            res[f"{kind}_{lv}"] = {"wer": float(np.mean(wers)), "ocr_conf": float(np.mean(confs)),
                                   "mean_abs_score_shift": float(np.abs(p - base).mean()),
                                   "label_agreement_with_clean_text": float(((p >= .5) == (base >= .5)).mean())}
    return res


def _boot(x, n=2000, seed=0):
    x = np.asarray(x, dtype=float)
    if not len(x):
        return None
    rng = np.random.default_rng(seed)
    b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def run_v2(cfg, v2_dir, model_root, n=500, min_conf=60.0, min_words_frac=0.5):
    """Like run(), but an OCR failure is reported as a failure, not as label agreement.

    An item counts as an OCR failure (and is routed to human review by the pipeline) when the OCR confidence is below
    `min_conf` or the OCR text has fewer than `min_words_frac` of the original words. Label agreement is measured only
    on the items OCR did read; `handled_correctly` = same label as clean text OR routed to human review.
    """
    if not O.available():
        return {"skipped": "tesseract binary not installed (apt-get install -y tesseract-ocr)"}
    from ..detect.train_encoder import Detector
    b = pd.read_csv(f"{v2_dir}/news_babe.csv")
    te = b[(b.split == "test")].head(n)
    det = Detector(f"{model_root}/news_reward/seed0/best")
    base = det.proba(te.text.tolist()) >= .5
    res = {"n": int(len(te)), "failure_rule": f"OCR confidence < {min_conf} or fewer than {min_words_frac:.0%} of the words recovered",
           "conditions": {}}
    for kind, levels in [("clean", [0]), ("noise", [1, 2, 3]), ("blur", [1, 2, 3]), ("skew", [1, 2, 3])]:
        for lv in levels:
            wers, confs, hyps, fail = [], [], [], []
            for t in te.text:
                im = degrade(render(t), kind, lv)
                h, c = O.ocr_image(im)
                wers.append(wer(t, h)); confs.append(c); hyps.append(h)
                fail.append(c < min_conf or len(h.split()) < min_words_frac * len(t.split()))
            fail = np.asarray(fail)
            p = det.proba(hyps) >= .5
            agree = (p == base)
            ok = agree[~fail]
            res["conditions"][f"{kind}_{lv}"] = {
                "wer": float(np.mean(wers)), "ocr_conf": float(np.mean(confs)),
                "ocr_failure_rate": float(fail.mean()), "ocr_failure_rate_ci95": _boot(fail),
                "label_agreement_when_read": float(ok.mean()) if len(ok) else None, "label_agreement_when_read_ci95": _boot(ok),
                "n_read": int((~fail).sum()),
                "handled_correctly": float((agree | fail).mean()), "handled_correctly_ci95": _boot(agree | fail)}
    return res
