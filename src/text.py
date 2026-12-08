"""Earnings-call parsing and text features.

Each call arrives as an ordered list of {speaker, text} turns. The Q&A session starts with the
first Operator turn that introduces a question. Inside Q&A, the first speaker after each Operator
turn is the analyst. Later turns by that analyst are follow-up questions, and turns by anyone
else (not the Operator) are management answers.
"""
import os, re
import numpy as np
import pandas as pd

WORD = re.compile(r"[a-z]+")
Q_INTRO = re.compile(r"question", re.I)


def load_lm():
    import pysentiment2
    p = os.path.join(os.path.dirname(pysentiment2.__file__), "static", "LM.csv")
    d = pd.read_csv(p)
    w = d.Word.str.lower()
    return {"pos": set(w[d.Positive > 0]), "neg": set(w[d.Negative > 0]),
            "unc": set(w[d.Uncertainty > 0]), "weak": set(w[d.Modal == 3])}


# phrases managers use to decline or defer (non-answers), after Gow, Larcker & Zakolyukina (2021)
NONANSWER = re.compile(r"(not going to (comment|get into|give|provide|break)|we don't (disclose|guide|break out|comment)|"
                       r"too early to (say|tell|comment)|wouldn't want to (speculate|comment)|we'll (see|have to see)|"
                       r"can't (comment|get into|give)|not (in a position|prepared) to|don't want to get ahead)", re.I)


def parse_call(turns):
    """Return (prepared management text, list of (question, answer) pairs)."""
    qa_start, words = None, 0
    for i, t in enumerate(turns):
        is_op = t["speaker"].strip().lower() == "operator"
        # first Operator turn mentioning a question, after at least 300 words of prepared remarks
        if is_op and words >= 300 and Q_INTRO.search(t["text"] or "") and i + 1 < len(turns):
            qa_start = i
            break
        if not is_op:
            words += len((t["text"] or "").split())
    if qa_start is None:
        return " ".join(t["text"] for t in turns if t["speaker"].lower() != "operator"), []
    prepared = " ".join(t["text"] for t in turns[:qa_start] if t["speaker"].strip().lower() != "operator")
    pairs, analyst, q, a = [], None, [], []

    def flush():
        if q and a:
            pairs.append((" ".join(q), " ".join(a)))

    for t in turns[qa_start:]:
        spk = t["speaker"].strip()
        if spk.lower() == "operator":
            flush(); analyst, q, a = None, [], []
            continue
        if analyst is None:
            analyst, q, a = spk, [t["text"]], []
        elif spk == analyst:
            if a and len(" ".join(a).split()) >= 25:   # a follow-up after a real answer starts a new pair
                flush(); q, a = [t["text"]], []
            else:                                      # pleasantries ("Hey, Vijay.") are not answers
                q += a + [t["text"]]; a = []
        else:
            a.append(t["text"])
    flush()
    return prepared, pairs


def counts(text, lm):
    w = WORD.findall(text.lower())
    n = max(len(w), 1)
    pos = sum(x in lm["pos"] for x in w); neg = sum(x in lm["neg"] for x in w)
    return {"n": len(w), "tone": (pos - neg) / max(pos + neg, 1), "neg": neg / n,
            "unc": sum(x in lm["unc"] for x in w) / n, "weak": sum(x in lm["weak"] for x in w) / n}


def call_features(turns, lm):
    prep, pairs = parse_call(turns)
    P = counts(prep, lm)
    A = counts(" ".join(a for _, a in pairs), lm)
    Q = counts(" ".join(q for q, _ in pairs), lm)
    ans_len = [len(a.split()) for _, a in pairs]
    q_len = [len(q.split()) for q, _ in pairs]
    nonans = sum(bool(NONANSWER.search(a)) for _, a in pairs)
    return {
        "n_pairs": len(pairs), "w_prep": P["n"], "w_ans": A["n"],
        "tone_prep": P["tone"], "tone_ans": A["tone"], "tone_q": Q["tone"],
        "neg_ans": A["neg"], "unc_ans": A["unc"], "weak_ans": A["weak"], "unc_prep": P["unc"],
        "tone_gap": A["tone"] - P["tone"],                 # spontaneous minus scripted tone
        "nonanswer": nonans / max(len(pairs), 1),
        "ans_q_ratio": np.median(ans_len) / max(np.median(q_len), 1) if pairs else np.nan,
    }, pairs
