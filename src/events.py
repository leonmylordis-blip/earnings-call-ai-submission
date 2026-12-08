"""Step 2: read the Bloomberg pull, align each call to its trading day 0, and build the event panel.

Day 0 is the first trading session in which the call can be traded on: the call date itself if
the call starts before 16:00 New York time, otherwise the next trading day.
Windows (trading days, market-adjusted with the S&P 500 total-return index):
  car01  = [0, 1]    announcement reaction (known at the close of day 1)
  drift  = [2, 61]   the post-call drift we try to predict (about one quarter)
"""
import os, sys, zipfile, io
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
from openpyxl import load_workbook

BBG = "data/bloomberg"


def _pairs_sheet(ws):
    rows = list(ws.iter_rows(values_only=True)); hdr = rows[0]; out = {}
    for j in range(0, len(hdr), 2):
        if not hdr[j]:
            continue
        s = {a: b for a, b in ((r[j], r[j + 1]) for r in rows[1:] if r[j] is not None)
             if hasattr(a, "year") and isinstance(b, (int, float))}
        if s:
            out[hdr[j].replace(" US Equity", "")] = pd.Series(s)
    return pd.DataFrame(out).sort_index()


def load_bloomberg(path=f"{BBG}/BBG_pull_v2_values.xlsx", index_path=f"{BBG}/BBG_pull_v1_values.xlsx"):
    wb = load_workbook(path, data_only=True, read_only=True)
    tri = _pairs_sheet(wb["Returns"])
    mcap = _pairs_sheet(wb["MktCap"])
    rows = list(wb["Earnings"].iter_rows(values_only=True)); recs, cur = [], None
    for r in rows:
        if r[0]:
            cur = r[0].replace(" US Equity", "")
        elif cur and len(r) > 6 and hasattr(r[2], "year") and r[1] != "Year/Period":
            recs.append((cur, r[1], r[2], r[3], r[4], r[5], r[6]))
    earn = pd.DataFrame(recs, columns=["symbol", "period", "ann_date", "ann_time", "eps", "eps_comp", "eps_est"])
    for c in ("eps", "eps_comp", "eps_est"):
        earn[c] = pd.to_numeric(earn[c], errors="coerce")
    wi = load_workbook(index_path, data_only=True, read_only=True)["Index"]
    idx = {r[0]: r[1] for r in list(wi.iter_rows(values_only=True))[1:] if hasattr(r[0], "year") and isinstance(r[1], (int, float))}
    spx = pd.Series(idx).sort_index()
    return tri, mcap, earn, spx


def build_events(text, tri, mcap, earn, spx, drop=("AMCR", "IR")):
    ret = 100 * tri.pct_change(fill_method=None)               # daily total returns, percent
    mkt = 100 * spx.pct_change()
    ret = ret.loc[ret.index >= "2011-12-02"]
    ar = ret.sub(mkt.reindex(ret.index), axis=0)               # market-adjusted
    days = ret.index
    ev = text[~text.symbol.isin(drop) & text.symbol.isin(ret.columns)].copy()
    ev["call_dt"] = pd.to_datetime(ev.date)
    after = ev.call_dt.dt.hour >= 16
    base = ev.call_dt.dt.normalize() + pd.to_timedelta(after.astype(int), unit="D")
    pos = days.searchsorted(base)                              # first trading day >= base
    ev = ev[pos < len(days)].copy(); pos = pos[pos < len(days)]
    ev["t0"] = pos; ev["day0"] = days[pos]
    A = ar.values; R = ret.values; col = {c: i for i, c in enumerate(ret.columns)}
    out = []
    for (s, t0) in zip(ev.symbol, ev.t0):
        j = col[s]
        def cum(a, b, M=A):
            if t0 + a < 0 or t0 + b >= len(days):
                return np.nan
            x = M[t0 + a: t0 + b + 1, j]
            return np.nan if np.isnan(x).any() else 100 * (np.prod(1 + x / 100) - 1)
        out.append((cum(0, 1), cum(2, 61), cum(-21, -2), cum(-252, -22, R), cum(2, 21)))
    ev[["car01", "drift", "rev1m", "mom12", "drift20"]] = np.array(out)
    # earnings surprise: nearest Bloomberg announcement within [-3, +1] days of the call
    earn = earn.dropna(subset=["eps_est"]).copy()
    earn["ann_date"] = pd.to_datetime(earn.ann_date)
    m = ev[["symbol", "call_dt"]].reset_index().merge(earn, on="symbol")
    m["gap"] = (m.call_dt.dt.normalize() - m.ann_date).dt.days
    m = m[(m.gap >= -1) & (m.gap <= 3)].sort_values("gap").drop_duplicates("index").set_index("index")
    ev = ev.join(m[["eps_comp", "eps_est", "ann_time"]])
    ev["surprise"] = (ev.eps_comp - ev.eps_est) / ev.eps_est.abs().clip(lower=0.05)
    lo, hi = ev.surprise.quantile([0.01, 0.99])
    ev["surprise"] = ev.surprise.clip(lo, hi)
    # size: log market cap at the last month-end before the call
    mc = mcap.stack().rename("mcap").reset_index(); mc.columns = ["mdate", "symbol", "mcap"]
    mc = mc.sort_values("mdate")
    ev = pd.merge_asof(ev.sort_values("call_dt"), mc, left_on="call_dt", right_on="mdate", by="symbol",
                       allow_exact_matches=False)
    ev["size"] = np.log(ev.mcap)
    return ev.sort_values(["day0", "symbol"]).reset_index(drop=True), ret, mkt


TEXT = ["tone_prep", "tone_ans", "tone_q", "tone_gap", "neg_ans", "unc_ans", "weak_ans", "unc_prep",
        "nonanswer", "ans_q_ratio", "evasion_tfidf", "evasion_emb", "evasion_emb_max"]
ABN = ["tone_prep", "tone_ans", "tone_q", "unc_ans", "nonanswer", "evasion_emb", "evasion_tfidf"]
CONTROLS = ["surprise", "car01", "rev1m", "mom12", "size"]


def add_firm_relative(ev):
    """Text relative to the firm's own past calls (expanding mean of previous calls, min 4)."""
    ev = ev.sort_values(["symbol", "call_dt"]).copy()
    for c in ABN:
        if c not in ev:
            continue
        past = ev.groupby("symbol")[c].transform(lambda s: s.shift(1).expanding(min_periods=4).mean())
        ev[c + "_abn"] = ev[c] - past
        ev[c + "_chg"] = ev[c] - ev.groupby("symbol")[c].shift(1)
    return ev.sort_values(["day0", "symbol"]).reset_index(drop=True)


def trailing_rank(ev, cols, window_days=365, min_obs=200):
    """Percentile of each value against calls in the previous `window_days` (no look-ahead), in [-1, 1]."""
    ev = ev.sort_values("day0").reset_index(drop=True)
    d = ev.day0.values.astype("datetime64[D]").astype(np.int64)
    out = pd.DataFrame(index=ev.index)
    for c in cols:
        x = ev[c].values; r = np.full(len(x), np.nan)
        for q in pd.PeriodIndex(ev.day0, freq="Q").unique():
            idx = np.where(pd.PeriodIndex(ev.day0, freq="Q") == q)[0]
            start = q.start_time.value // 86_400_000_000_000
            ref = x[(d < start) & (d >= start - window_days)]
            ref = np.sort(ref[~np.isnan(ref)])
            if len(ref) < min_obs:
                continue
            r[idx] = 2 * np.searchsorted(ref, x[idx]) / len(ref) - 1
        out[c] = np.where(np.isnan(x), 0.0, r)          # missing -> neutral
        out.loc[np.isnan(r) & ~np.isnan(x), c] = np.nan
    return ev, out
