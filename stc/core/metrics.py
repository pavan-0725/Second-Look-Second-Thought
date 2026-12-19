"""Metrics (proposal §7.1): transition P/R/F1 at tau, state-sequence NED, the log-quality score E,
balanced accuracy, paired bootstrap."""
import re

import numpy as np


def match_events(pred, gold, tau):
    """One-to-one matching: a predicted event matches a gold event if the types agree and its time lies in
    [t_start - tau, t_end + tau]. Greedy by distance to the gold midpoint. Returns the number of matches."""
    pairs = []
    for i, p in enumerate(pred):
        for j, g in enumerate(gold):
            if p["event"] == g["event"] and g["t_start"] - tau <= p["t"] <= g["t_end"] + tau:
                pairs.append((abs(p["t"] - (g["t_start"] + g["t_end"]) / 2), i, j))
    used_p, used_g = set(), set()
    for _, i, j in sorted(pairs):
        if i not in used_p and j not in used_g:
            used_p.add(i)
            used_g.add(j)
    return len(used_p)


def prf(pred, gold, tau=1.0):
    """(precision, recall, F1). Empty pred and empty gold count as perfect."""
    if not pred and not gold:
        return 1.0, 1.0, 1.0
    m = match_events(pred, gold, tau)
    p = m / len(pred) if pred else 0.0
    r = m / len(gold) if gold else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def ned(a, b):
    """Normalized edit distance between two sequences (0 = identical, 1 = completely different)."""
    if not a and not b:
        return 0.0
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[len(b)] / max(len(a), len(b))


def log_quality(pred_events, pred_states, gold_events, gold_states, tau=1.0, beta=0.5):
    """E = beta * F1_tau + (1 - beta) * (1 - NED)   (proposal §5.6)."""
    return beta * prf(pred_events, gold_events, tau)[2] + (1 - beta) * (1 - ned(pred_states, gold_states))


def balanced_accuracy(gold, pred):
    """Mean per-class recall over the classes present in `gold`, in percent."""
    gold, pred = list(gold), list(pred)
    classes = sorted(set(gold))
    return 100 * float(np.mean([np.mean([p == c for g, p in zip(gold, pred) if g == c]) for c in classes]))


def paired_bootstrap(a, b, n=5000, seed=0):
    """Mean of (a - b) in points with a 95% CI, resampling items (videos) with replacement."""
    d = (np.asarray(a, float) - np.asarray(b, float)) * 100
    bs = d[np.random.default_rng(seed).integers(0, len(d), size=(n, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def rescue_bare_answers(records):
    """Direct-answer records with bare replies scored. eval_val.parse_answer needs an 'Answer:' line (so a cut-off
    step-by-step reply is not guessed at), but untrained models often reply with just '1' or 'red', which was then
    scored wrong. A reply that is nothing but one number or one word is taken as the answer; everything else,
    including the stored files, is unchanged."""
    out = []
    for r in records:
        t = r["raw"].strip().strip(".*").strip().lower() if r["pred"] is None else ""
        if re.fullmatch(r"-?\d+|[a-z]+", t):
            gold = str(r["answer"]).lower()
            num = re.fullmatch(r"-?\d+", t) and re.fullmatch(r"-?\d+", gold)
            r = dict(r, pred=t, correct=t == gold, abs_err=abs(int(t) - int(gold)) if num else None)
        out.append(r)
    return out
