"""Step 1: parse every call, compute dictionary features, and Q-A semantic distance.

Evasiveness = 1 - cosine similarity between an analyst's question and management's answer, averaged
over the call's Q&A pairs. Two versions:
  * emb:   sentence embeddings (all-MiniLM-L6-v2), last 64 words of the question vs first 64 words
           of the answer (questions end with the actual ask, answers start with the direct reply),
           for the first 10 Q&A pairs of each call (the lead analysts; keeps CPU time to ~35 minutes)
  * tfidf: TF-IDF vectors on the full texts, vocabulary and IDF fitted on 2012-2014 calls only
Outputs out/text_features.pkl (one row per call).
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
from text import load_lm, call_features

FAST = os.environ.get("FAST", "0") == "1"      # skip embeddings (TF-IDF only) for a quick run


def main(src="data/public/transcripts_314.pkl", out="out/text_features.pkl"):
    d = pd.read_pickle(src).reset_index(drop=True)
    d["date"] = pd.to_datetime(d["date"])
    lm = load_lm()
    feats, pairs = [], []
    for i, r in d.iterrows():
        f, p = call_features(list(r.structured_content), lm)
        feats.append(f)
        pairs += [(i, q, a) for q, a in p]
    F = pd.concat([d[["symbol", "year", "quarter", "date"]], pd.DataFrame(feats)], axis=1)
    P = pd.DataFrame(pairs, columns=["call", "q", "a"])
    print("calls", len(F), "pairs", len(P), flush=True)

    # TF-IDF distance, IDF fitted on early calls only (no look-ahead into the test years)
    from sklearn.feature_extraction.text import TfidfVectorizer
    early = P.call.isin(F.index[F.date < "2015-01-01"])
    vec = TfidfVectorizer(min_df=5, max_df=0.5, stop_words="english", sublinear_tf=True)
    vec.fit(pd.concat([P.q[early], P.a[early]]))
    Q, A = vec.transform(P.q), vec.transform(P.a)
    P["sim_tfidf"] = np.asarray(Q.multiply(A).sum(axis=1)).ravel()

    if not FAST:
        import torch
        from sentence_transformers import SentenceTransformer
        torch.set_num_threads(os.cpu_count())
        m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
        m.max_seq_length = 96
        tail = lambda s: " ".join(s.split()[-64:])
        head = lambda s: " ".join(s.split()[:64])
        E = P[P.groupby("call").cumcount() < 10]
        t = time.time(); sims = []
        qs, as_ = E.q.map(tail).tolist(), E.a.map(head).tolist()
        for k in range(0, len(E), 10000):                       # chunks keep memory small
            eq = m.encode(qs[k:k + 10000], batch_size=64, normalize_embeddings=True, show_progress_bar=False)
            ea = m.encode(as_[k:k + 10000], batch_size=64, normalize_embeddings=True, show_progress_bar=False)
            sims.append((eq * ea).sum(axis=1))
            print(f"embedded {min(k + 10000, len(E)):,}/{len(E):,} pairs  {time.time() - t:.0f}s", flush=True)
        P.loc[E.index, "sim_emb"] = np.concatenate(sims)
    g = P.groupby("call")
    F["evasion_tfidf"] = 1 - g.sim_tfidf.mean()
    if "sim_emb" in P:
        F["evasion_emb"] = 1 - g.sim_emb.mean()
        F["evasion_emb_max"] = 1 - g.sim_emb.min()       # the single most evasive answer
    os.makedirs("out", exist_ok=True)
    F.to_pickle(out)
    P.drop(columns=["q", "a"]).to_pickle("out/qa_pairs.pkl")
    print("done", F.shape)


if __name__ == "__main__":
    main()
