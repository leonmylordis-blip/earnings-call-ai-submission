"""Tradable timing: returns from the first OPEN after the call has ended.

Calls are assumed to last 75 minutes. A call that ends before the 09:30 open is tradable at that
day's open; any other call is tradable at the next trading day's open. From that entry we measure
  oc    : open-to-close return of the entry day (market-adjusted with SPY open-to-close)
  hold5 : entry open to the close 4 trading days later (market-adjusted with SPY)
  gap   : close before the call's day 0 to the entry open (information already in the price)
Prices: PX_OPEN and PX_LAST (Bloomberg). Close-to-close moves use the total-return index, so
dividends and splits between closes are handled.
"""
import numpy as np, pandas as pd
from openpyxl import load_workbook
from events import _pairs_sheet


def load_open_close(path="data/bloomberg/BBG_pull_v3_values.xlsx"):
    wb = load_workbook(path, data_only=True, read_only=True)
    po, pc = _pairs_sheet(wb["Open"]), _pairs_sheet(wb["Close"])
    rows = list(wb["Index"].iter_rows(values_only=True)); hdr = rows[0]; idx = {}
    for j in range(0, len(hdr), 3):
        if hdr[j]:
            s = {a: b for a, b in ((r[j], r[j + 1]) for r in rows[1:] if r[j] is not None)
                 if hasattr(a, "year") and isinstance(b, (int, float))}
            idx[f"{hdr[j].split()[0]}_{hdr[j + 1]}"] = pd.Series(s)
    return po, pc, pd.DataFrame(idx).sort_index()


def entry_returns(ev, po, pc, tri, idx, call_minutes=75, hold=5):
    days = tri.index
    rcc = tri.pct_change(fill_method=None)                       # close-to-close total return
    po, pc = po.reindex(index=days, columns=tri.columns), pc.reindex(index=days, columns=tri.columns)
    roc = pc / po - 1                                            # open-to-close, same day
    spy_oc = (idx["SPY_PX_LAST"] / idx["SPY_PX_OPEN"] - 1).reindex(days)
    spy_cc = idx["SPY_PX_LAST"].reindex(days).pct_change()
    end = ev.call_dt + pd.Timedelta(minutes=call_minutes)
    open_time = end.dt.normalize() + pd.Timedelta(hours=9, minutes=30)
    first_day = np.where(end <= open_time, end.dt.normalize(), end.dt.normalize() + pd.Timedelta(days=1))
    e = days.searchsorted(pd.DatetimeIndex(first_day))            # entry day index
    col = {c: i for i, c in enumerate(tri.columns)}
    OC, CC, OCm, CCm = roc.values, rcc.values, spy_oc.values, spy_cc.values
    out = []
    for s, t0, te in zip(ev.symbol.values, ev.t0.values, e):
        j = col.get(s)
        if j is None or te + hold >= len(days) or te < 1 or t0 < 1:
            out.append((np.nan,) * 4); continue
        oc = OC[te, j] - OCm[te]
        # entry open -> close of day te+hold-1 : intraday leg then close-to-close legs
        r = (1 + OC[te, j]) * np.prod(1 + CC[te + 1: te + hold, j]) - 1
        m = (1 + OCm[te]) * np.prod(1 + CCm[te + 1: te + hold]) - 1
        # close of t0-1 -> open of te : total close-to-close up to te, divided by te's intraday move
        c = np.prod(1 + CC[t0: te + 1, j]) / (1 + OC[te, j]) - 1
        cm = np.prod(1 + CCm[t0: te + 1]) / (1 + OCm[te]) - 1
        out.append((100 * oc, 100 * (r - m), 100 * (c - cm), te - t0))
    ev = ev.copy()
    ev[["oc", "hold5", "gap", "entry_lag"]] = np.array(out)
    ev["entry_day"] = [days[i] if i < len(days) else pd.NaT for i in e]
    return ev
