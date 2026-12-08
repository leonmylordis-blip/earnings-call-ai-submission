"""Step 4: forecast accuracy, calendar-time portfolios, factor alphas."""
import numpy as np, pandas as pd
import statsmodels.api as sm


def nw(x, lags=5):
    x = pd.Series(x).dropna()
    r = sm.OLS(x.values, np.ones(len(x))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return float(r.params[0]), float(r.tvalues[0])


def accuracy(p, cols):
    """Out-of-sample R2 (vs. zero) and quarterly rank IC with Newey-West t-stat."""
    y = p.drift.clip(-50, 50); q = p.day0.dt.to_period("Q"); rows = []
    for c in cols:
        ic = p.groupby(q).apply(lambda g: g[c].corr(g.drift, method="spearman"))
        m, t = nw(ic, 2)
        rows.append({"signal": c, "R2oos_%": 100 * (1 - ((y - p[c]) ** 2).sum() / (y ** 2).sum()),
                     "rank_IC": m, "IC_t": t, "IC_hit_%": 100 * (ic > 0).mean()})
    return pd.DataFrame(rows).set_index("signal")


def trailing_bucket(p, col, n=5, window=91, min_obs=100):
    """Quintile of each forecast vs. forecasts of calls in the previous `window` days (no look-ahead)."""
    p = p.sort_values("day0"); d = p.day0.values.astype("datetime64[D]").astype(np.int64)
    x = p[col].values; b = np.full(len(x), np.nan)
    for i in range(len(x)):
        lo, hi = np.searchsorted(d, d[i] - window), np.searchsorted(d, d[i])
        if hi - lo >= min_obs:
            b[i] = min(int(np.searchsorted(np.sort(x[lo:hi]), x[i]) * n / (hi - lo)), n - 1)
    return pd.Series(b, index=p.index)


def calendar_portfolio(p, bucket, ret, n=5, hold=(2, 61)):
    """Daily equal-weighted long (top bucket) and short (bottom bucket) portfolios.
    A call enters at the close of day 1 and is held over trading days 2..61 after day 0."""
    days = ret.index; R = ret.values; col = {c: i for i, c in enumerate(ret.columns)}
    T = len(days); L = np.zeros((T, R.shape[1])); S = np.zeros_like(L)
    t0 = days.searchsorted(p.day0.values)
    for k, (s, t, b) in enumerate(zip(p.symbol.values, t0, bucket.reindex(p.index).values)):
        if np.isnan(b) or s not in col:
            continue
        a, z = t + hold[0], min(t + hold[1], T - 1)
        if b == n - 1:
            L[a:z + 1, col[s]] += 1
        elif b == 0:
            S[a:z + 1, col[s]] += 1
    Rz = np.nan_to_num(R / 100)
    def leg(W):
        n_ = W.sum(axis=1, keepdims=True); w = np.divide(W, n_, out=np.zeros_like(W), where=n_ > 0)
        r = (w * Rz).sum(axis=1)
        to = 0.5 * np.abs(np.diff(w, axis=0)).sum(axis=1)
        return pd.Series(100 * r, days), pd.Series(np.r_[0, to], days), pd.Series(n_.ravel(), days)
    lr, lto, ln = leg(L); sr, sto, sn = leg(S)
    live = (ln > 0) & (sn > 0)
    out = pd.DataFrame({"long": lr, "short": sr, "ls": lr - sr, "turnover": lto + sto, "n_long": ln, "n_short": sn})
    return out[live]


def perf(r, turnover=None, cost_bps=0.0):
    """r: daily returns in percent. cost_bps: one-way cost per unit traded."""
    r = r.copy()
    if turnover is not None and cost_bps:
        r = r - turnover * cost_bps / 100
    m, t = nw(r)
    w = (1 + r / 100).cumprod(); dd = (w / w.cummax() - 1).min()
    return {"ann_ret_%": 252 * m, "t_NW": t, "ann_vol_%": np.sqrt(252) * r.std(),
            "Sharpe": np.sqrt(252) * r.mean() / r.std(), "maxDD_%": 100 * dd}


def load_factors(path="data/public"):
    def rd(fn, names):
        rows = []
        for line in open(f"{path}/{fn}"):
            p = [x.strip() for x in line.split(",")]
            if len(p[0]) == 8 and p[0].isdigit() and len(p) == len(names) + 1:
                rows.append(p)
        f = pd.DataFrame([r[1:] for r in rows], index=pd.to_datetime([r[0] for r in rows]), columns=names).astype(float)
        return f
    f5 = rd("F-F_Research_Data_5_Factors_2x3_daily.csv", ["mkt_rf", "smb", "hml", "rmw", "cma", "rf"])
    mom = rd("F-F_Momentum_Factor_daily.csv", ["mom"])
    return f5.join(mom, how="inner")


def alpha(r, f):
    x = pd.concat([r.rename("r"), f[["mkt_rf", "smb", "hml", "rmw", "cma", "mom"]]], axis=1).dropna()
    res = sm.OLS(x.r, sm.add_constant(x.drop(columns="r"))).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    return {"alpha_ann_%": 252 * res.params["const"], "alpha_t": res.tvalues["const"],
            "beta_mkt": res.params["mkt_rf"], "beta_mom": res.params["mom"], "R2": res.rsquared}


def event_spread(p, col, target, n=5, freq="W-FRI"):
    """Per-period spread between top and bottom forecast quintiles (trailing cutoffs), by entry week.
    Returns the weekly series of (mean target | top) - (mean target | bottom), in percent."""
    b = trailing_bucket(p, col, n=n)
    d = p.assign(b=b).dropna(subset=["b", target])
    wk = d.entry_day.dt.to_period(freq) if "entry_day" in d else d.day0.dt.to_period(freq)
    top = d[d.b == n - 1].groupby(wk[d.b == n - 1])[target].mean()
    bot = d[d.b == 0].groupby(wk[d.b == 0])[target].mean()
    return (top - bot).dropna(), d.groupby("b")[target].mean()


def spread_stats(s, cost_bps_per_trade=0.0, periods=52):
    s = s - cost_bps_per_trade / 100
    m, t = nw(s, 4)
    w = (1 + s / 100).cumprod(); dd = (w / w.cummax() - 1).min()
    return {"mean_%": m, "t_NW": t, "Sharpe": np.sqrt(periods) * s.mean() / s.std(), "maxDD_%": 100 * dd,
            "hit_%": 100 * (s > 0).mean(), "n": len(s)}
