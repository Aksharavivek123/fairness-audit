"""Multi-objective verifier reward used to build DPO preference pairs.

R = w_bias * bias_reduction + w_ent * (1 - contradiction) + w_flu * fluency - w_edit * edit_size
Legal: hard gate. If any number/date/party of the original is lost, R = -1.
The reward detector must differ from the verification detector (reward-hacking control)."""
import math
from .components import word_edit_distance, entity_preservation


def reward(orig, rev, reward_detector, domain="news", nli=None, fluency=None, w=(1.0, 0.5, 0.2, 0.5)):
    w_bias, w_ent, w_flu, w_edit = w
    if domain == "legal":
        keep, _ = entity_preservation(orig, rev)
        if keep < 1.0:
            return -1.0
    r = w_bias * (float(reward_detector(orig)) - float(reward_detector(rev)))
    if nli is not None:
        r += w_ent * (1 - nli.bidirectional(orig, rev)["contradiction"] - 0.5)
    if fluency is not None:
        ratio = fluency.perplexity(rev) / max(fluency.perplexity(orig), 1e-6)
        r += w_flu * (1 - min(ratio, 3.0) / 3.0 - 0.5)
    r -= w_edit * word_edit_distance(orig, rev)
    return float(r)
