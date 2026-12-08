"""Step 5: every table and figure in the manuscript. Usage: python src/report.py   (env OUT=out)"""
import os, sys, json
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd, statsmodels.api as sm
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from evaluate import accuracy, trailing_bucket, calendar_portfolio, perf, load_factors, alpha, event_spread, spread_stats, nw

OUT = os.environ.get("OUT", "out"); FIG = f"{OUT}/figs"; os.makedirs(FIG, exist_ok=True)
C = {"blue": "#257de0", "orange": "#f47230", "aqua": "#00b894", "yellow": "#f2a600", "violet": "#6a4ce2", "grey": "#9c9c9c"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "axes.edgecolor": "#999999", "figure.dpi": 150})
H = ["gap", "oc", "hold5", "drift"]
LAB = {"gap": "Pre-open reaction\n(close → first tradable open)", "oc": "Entry day\n(open → close)",
       "hold5": "First week\n(open → day 5 close)", "drift": "Post-call drift\n(days 2–61)"}
ev = pd.read_pickle(f"{OUT}/events.pkl"); X = pd.read_pickle(f"{OUT}/X.pkl"); ret = pd.read_pickle(f"{OUT}/ret.pkl")
text_cols = pd.read_csv(f"{OUT}/text_cols.csv").iloc[:, 0].tolist()
P = {h: pd.read_pickle(f"{OUT}/preds_{h}.pkl") for h in H if os.path.exists(f"{OUT}/preds_{h}.pkl")}
for h in P:
    P[h] = P[h].join(ev[["entry_day", "call_dt", "gap", "oc", "hold5"]].drop(columns=[c for c in ("gap", "oc", "hold5") if c in P[h]]))
    P[h] = P[h].join(X[["surprise"]].add_prefix("x_"))
MODELS = sorted({c.split("|")[0] for c in P["gap"].columns if "|" in c})
R = {}

# ---------------------------------------------------------------- sample
test = P["drift"]
R["sample"] = {"firms": int(ev.symbol.nunique()), "calls": int(len(ev)), "qa_pairs_mean": float(ev.n_pairs.mean()),
               "first_call": str(ev.call_dt.min().date()), "last_call": str(ev.call_dt.max().date()),
               "test_calls": int(len(test)), "test_first": str(test.day0.min().date()), "test_last": str(test.day0.max().date()),
               "after_close_share": float((ev.call_dt.dt.hour >= 16).mean()),
               "entry_same_day_share": float((ev.entry_lag == 1).mean())}

# ---------------------------------------------------------------- accuracy by horizon x set x model
rows = []
for h, p in P.items():
    y = p[h].clip(-50, 50); q = p.day0.dt.to_period("Q")
    for c in [c for c in p.columns if "|" in c]:
        m, s = c.split("|")
        ic = p.groupby(q).apply(lambda g: g[c].corr(g[h], method="spearman"))
        mu, t = nw(ic, 2)
        rows.append({"horizon": h, "model": m, "set": s, "R2oos_%": 100 * (1 - ((y - p[c]) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
                     "rank_IC": mu, "IC_t": t})
acc = pd.DataFrame(rows); acc.round(3).to_csv(f"{OUT}/table_accuracy.csv", index=False)
best = acc.groupby(["horizon", "set"]).apply(lambda g: g.loc[g.rank_IC.idxmax()]).reset_index(drop=True)
R["accuracy"] = acc.round(3).to_dict("records")

# incremental value of text: ALL vs CONTROLS, same model (Diebold-Mariano on quarterly MSE)
inc = []
for h, p in P.items():
    y = p[h].clip(-50, 50); q = p.day0.dt.to_period("Q")
    for m in MODELS:
        d = ((y - p[f"{m}|CONTROLS"]) ** 2 - (y - p[f"{m}|ALL"]) ** 2).groupby(q).mean()
        mu, t = nw(d, 2)
        inc.append({"horizon": h, "model": m, "mse_gain": mu, "DM_t": t})
inc = pd.DataFrame(inc); inc.round(3).to_csv(f"{OUT}/table_text_increment.csv", index=False); R["increment"] = inc.round(3).to_dict("records")

# ---------------------------------------------------------------- portfolios
SIG = os.environ.get("SIGNAL_MODEL", "GBRT")
ports = []
for h in ["gap", "oc", "hold5"]:
    p = P[h]
    for sig in [f"{SIG}|ALL", f"{SIG}|TEXT", f"{SIG}|CONTROLS", "ENet|ALL", "x_surprise"]:
        s, by = event_spread(p, sig, h)
        for cost in (0, 20):
            st = spread_stats(s, cost); st.update({"horizon": h, "signal": sig, "cost_bps_rt": cost}); ports.append(st)
f6 = load_factors()
for sig in [f"{SIG}|ALL", f"{SIG}|TEXT", f"{SIG}|CONTROLS", "ENet|ALL", "x_surprise"]:
    p = P["drift"]; b = trailing_bucket(p, sig); cp = calendar_portfolio(p, b, ret)
    for cost in (0, 10):
        st = perf(cp.ls, cp.turnover, cost)
        st = {"mean_%": st["ann_ret_%"], "t_NW": st["t_NW"], "Sharpe": st["Sharpe"], "maxDD_%": st["maxDD_%"]}
        st.update({"horizon": "drift", "signal": sig, "cost_bps_rt": 2 * cost})
        if cost == 0:
            st.update(alpha(cp.ls, f6))
        ports.append(st)
ports = pd.DataFrame(ports); ports.round(3).to_csv(f"{OUT}/table_portfolios.csv", index=False); R["portfolios"] = ports.round(3).to_dict("records")

# ---------------------------------------------------------------- robustness: subperiods, timing, placebo
sub = []
for h, p in P.items():
    for lab, (a, b) in {"2016-19": (2016, 2019), "2020-21": (2020, 2021), "2022-25": (2022, 2025)}.items():
        s = p[(p.day0.dt.year >= a) & (p.day0.dt.year <= b)]
        for st in ["TEXT", "ALL", "CONTROLS"]:
            c = f"{SIG}|{st}"
            ic = s.groupby(s.day0.dt.to_period("Q")).apply(lambda g: g[c].corr(g[h], method="spearman"))
            sub.append({"horizon": h, "period": lab, "set": st, "rank_IC": ic.mean(), "IC_t": nw(ic, 2)[1]})
    for lab, mask in {"after close": p.call_dt.dt.hour >= 16, "before close": p.call_dt.dt.hour < 16}.items():
        s = p[mask]; c = f"{SIG}|TEXT"
        ic = s.groupby(s.day0.dt.to_period("Q")).apply(lambda g: g[c].corr(g[h], method="spearman"))
        sub.append({"horizon": h, "period": lab, "set": "TEXT", "rank_IC": ic.mean(), "IC_t": nw(ic, 2)[1]})
# when do words matter most? text-only skill on the pre-open move by size of the EPS surprise
p = P["gap"]; a = p.x_surprise.abs()
for lab, mask in {"small |surprise|": a <= a.quantile(1 / 3), "mid |surprise|": (a > a.quantile(1 / 3)) & (a <= a.quantile(2 / 3)),
                  "large |surprise|": a > a.quantile(2 / 3)}.items():
    s = p[mask]; c = f"{SIG}|TEXT"
    ic = s.groupby(s.day0.dt.to_period("Q")).apply(lambda g: g[c].corr(g["gap"], method="spearman"))
    sub.append({"horizon": "gap", "period": lab, "set": "TEXT", "rank_IC": ic.mean(), "IC_t": nw(ic, 2)[1]})
sub = pd.DataFrame(sub); sub.round(3).to_csv(f"{OUT}/table_robustness.csv", index=False); R["robustness"] = sub.round(3).to_dict("records")

# placebo: text predictions shuffled across calls within each quarter
rng = np.random.default_rng(0); pl = []
for h, p in P.items():
    c = f"{SIG}|TEXT"; q = p.day0.dt.to_period("Q"); vals = []
    for k in range(50):
        sh = p.groupby(q)[c].transform(lambda s: pd.Series(rng.permutation(s.values), s.index))
        vals.append(p.assign(sh=sh).groupby(q).apply(lambda g: g.sh.corr(g[h], method="spearman")).mean())
    real = p.groupby(q).apply(lambda g: g[c].corr(g[h], method="spearman")).mean()
    pl.append({"horizon": h, "real_IC": real, "placebo_mean": np.mean(vals), "placebo_p95": np.quantile(vals, 0.95),
               "p_value": float(np.mean(np.array(vals) >= real))})
pl = pd.DataFrame(pl); pl.round(4).to_csv(f"{OUT}/table_placebo.csv", index=False); R["placebo"] = pl.round(4).to_dict("records")

# explanatory regression of the pre-open reaction on text, controlling for the EPS surprise
d = X.join(ev[["gap", "day0"]], rsuffix="_raw").dropna(subset=["gap_raw"])
d = d[d.day0.dt.year >= 2013].fillna(0)
g = d.day0.dt.to_period("Q").astype(str)
y = d.gap_raw.clip(-30, 30)
ctrl = ["surprise", "rev1m", "mom12", "size"]
b0 = sm.OLS(y, sm.add_constant(d[ctrl])).fit()
keyv = ["tone_prep", "tone_ans", "tone_q", "neg_ans", "unc_ans", "nonanswer", "evasion_emb" if "evasion_emb" in d else "evasion_tfidf",
        "tone_prep_chg", "tone_ans_chg", "tone_q_chg"]
keyv = [v for v in keyv if v in d]
b1 = sm.OLS(y, sm.add_constant(d[ctrl + keyv])).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(g)[0]})
reg = pd.DataFrame({"coef": b1.params, "t": b1.tvalues}).round(3)
reg.to_csv(f"{OUT}/table_gap_regression.csv"); R["gap_reg"] = {"R2_controls": b0.rsquared, "R2_with_text": b1.rsquared,
                                                               "n": int(b1.nobs), "coefs": reg.to_dict("index")}


# ---------------------------------------------------------------- layered test and speaker breakdown (pre-open move)
from sklearn.linear_model import LinearRegression
NUM = ["surprise", "rev1m", "mom12", "size"]
SCRIPT = ["tone_prep", "unc_prep", "tone_prep_abn", "tone_prep_chg"]
QUEST = ["tone_q", "tone_q_abn", "tone_q_chg"]
ANS = ["tone_ans", "neg_ans", "unc_ans", "weak_ans", "tone_ans_abn", "tone_ans_chg", "unc_ans_abn", "unc_ans_chg"]
EVA = [c for c in ["nonanswer", "evasion_tfidf", "evasion_emb", "evasion_emb_max", "ans_q_ratio", "nonanswer_abn", "nonanswer_chg",
                   "evasion_emb_abn", "evasion_emb_chg", "evasion_tfidf_abn", "evasion_tfidf_chg"] if c in X]
LEVELS = [c for c in ["tone_prep", "tone_ans", "tone_q", "neg_ans", "unc_ans", "weak_ans", "unc_prep", "nonanswer", "evasion_emb", "evasion_tfidf"] if c in X]
CHANGES = [c for c in X.columns if c.endswith("_abn") or c.endswith("_chg")]
D = X.join(ev[["gap", "day0", "call_dt"]].rename(columns={"gap": "y_gap"})).dropna(subset=["y_gap"])
allc = list(dict.fromkeys(NUM + SCRIPT + QUEST + ANS + EVA + LEVELS + CHANGES)); D[allc] = D[allc].fillna(0)

def wf_ols(cols, data=D):
    out = []
    for Y in range(2016, 2026):
        tr = data[data.day0 < pd.Timestamp(f"{Y}-01-01") - pd.Timedelta(days=10)]; te = data[data.day0.dt.year == Y]
        m = LinearRegression().fit(tr[cols], tr.y_gap.clip(-30, 30)); mu = tr.y_gap.clip(-30, 30).mean()
        out.append(pd.DataFrame({"f": m.predict(te[cols]), "mu": mu}, index=te.index))
    return pd.concat(out)

def score(f, mask=None):
    s = D.loc[f.index] if mask is None else D.loc[f.index][mask]; f = f.loc[s.index]
    y = s.y_gap.clip(-30, 30); q = s.day0.dt.to_period("Q")
    r2 = 100 * (1 - ((y - f.f) ** 2).sum() / ((y - f.mu) ** 2).sum())
    ic = s.assign(f=f.f).groupby(q).apply(lambda g: g.f.corr(g.y_gap, method="spearman"))
    return r2, ic

layers = {"Headline numbers": NUM, "+ scripted remarks": NUM + SCRIPT, "+ live Q&A": NUM + SCRIPT + QUEST + ANS + EVA}
lay, prev = [], None
F = {k: wf_ols(v) for k, v in layers.items()}
for lab_, mask in {"all calls": None, "after-close calls": D.call_dt.dt.hour >= 16, "morning calls": D.call_dt.dt.hour < 16}.items():
    prev_ic = None; prev_f = None
    for k in layers:
        r2, ic = score(F[k], None if mask is None else mask.loc[F[k].index])
        row = {"sample": lab_, "layer": k, "R2oos_%": r2, "rank_IC": ic.mean()}
        if prev_ic is not None:
            row["IC_gain_t"] = nw(ic - prev_ic, 2)[1]
            s = D.loc[F[k].index] if mask is None else D.loc[F[k].index][mask.loc[F[k].index]]
            y = s.y_gap.clip(-30, 30); q = s.day0.dt.to_period("Q")
            dm = ((y - prev_f.loc[s.index].f) ** 2 - (y - F[k].loc[s.index].f) ** 2).groupby(q).mean()
            row["DM_t"] = nw(dm, 2)[1]
        lay.append(row); prev_ic, prev_f = ic, F[k]
lay = pd.DataFrame(lay); lay.round(3).to_csv(f"{OUT}/table_layers.csv", index=False); R["layers"] = lay.round(3).to_dict("records")

spk = []
for k, cols in {"EPS surprise alone": ["surprise"], "Scripted remarks": SCRIPT, "Analyst questions": QUEST,
                "Management answers": ANS, "Evasion and non-answers": EVA, "All text, levels only": LEVELS,
                "All text, changes vs. firm history": CHANGES}.items():
    r2, ic = score(wf_ols(cols))
    spk.append({"part": k, "n_features": len(cols), "R2oos_%": r2, "rank_IC": ic.mean(), "IC_t": nw(ic, 2)[1]})
spk = pd.DataFrame(spk); spk.round(3).to_csv(f"{OUT}/table_speakers.csv", index=False); R["speakers"] = spk.round(3).to_dict("records")

# ---------------------------------------------------------------- layers: numbers -> + script -> + live Q&A
from sklearn.linear_model import LinearRegression
NUM = ["surprise", "rev1m", "mom12", "size"]
SCRIPT = ["tone_prep", "unc_prep", "tone_prep_abn", "tone_prep_chg"]
QA = ["tone_q", "tone_q_abn", "tone_q_chg", "tone_ans", "neg_ans", "unc_ans", "weak_ans", "tone_ans_abn", "tone_ans_chg",
      "unc_ans_abn", "unc_ans_chg", "nonanswer", "nonanswer_abn", "nonanswer_chg", "ans_q_ratio",
      "evasion_tfidf", "evasion_tfidf_abn", "evasion_tfidf_chg", "evasion_emb", "evasion_emb_max", "evasion_emb_abn", "evasion_emb_chg"]
QA = [c for c in QA if c in X]
dg = X.join(ev[["gap", "day0", "call_dt"]], rsuffix="_y").dropna(subset=["gap_y"])
allc = list(dict.fromkeys(NUM + SCRIPT + QA + text_cols)); dg[allc] = dg[allc].fillna(0)

def wf_ols(cols, data=dg, y="gap_y"):
    """Walk-forward OLS (refit each January, 10-day embargo), the transparent model for the layer tests."""
    out = []
    for Y in range(2016, 2026):
        tr = data[data.day0 < pd.Timestamp(f"{Y}-01-01") - pd.Timedelta(days=10)]; te = data[data.day0.dt.year == Y]
        m = LinearRegression().fit(tr[cols], tr[y].clip(-30, 30)); out.append(pd.Series(m.predict(te[cols]), te.index))
    return pd.concat(out)

def skill(pred, data=dg, y="gap_y", mask=None):
    s = data.loc[pred.index]; p = pred
    if mask is not None:
        s, p = s[mask.loc[s.index]], p[mask.loc[s.index]]
    yy = s[y].clip(-30, 30); q = s.day0.dt.to_period("Q")
    ic = s.assign(p=p).groupby(q).apply(lambda g: g.p.corr(g[y], method="spearman"))
    r2 = 1 - ((yy - p) ** 2).sum() / ((yy - yy.mean()) ** 2).sum()
    return ic, 100 * r2

LAYERS = {"Numbers only": NUM, "+ scripted remarks": NUM + SCRIPT, "+ live Q&A": NUM + SCRIPT + QA}
lp = {k: wf_ols(v) for k, v in LAYERS.items()}
after = dg.call_dt.dt.hour >= 16
lay = []
for subset, mask in [("All calls", None), ("After-close calls", after), ("Morning calls", ~after)]:
    prev = None
    for k in LAYERS:
        ic, r2 = skill(lp[k], mask=mask)
        row = {"calls": subset, "layer": k, "rank_IC": ic.mean(), "IC_t": nw(ic, 2)[1], "R2oos_%": r2}
        if prev is not None:
            row["gain_t"] = nw(ic - prev, 2)[1]
        lay.append(row); prev = ic
lay = pd.DataFrame(lay); lay.round(4).to_csv(f"{OUT}/table_layers.csv", index=False); R["layers"] = lay.round(4).to_dict("records")
r2n = lay[(lay.calls == "All calls") & (lay.layer == "Numbers only")]["R2oos_%"].iloc[0]
r2a = lay[(lay.calls == "All calls") & (lay.layer == "+ live Q&A")]["R2oos_%"].iloc[0]
R["headline"] = {"R2_numbers_%": r2n, "R2_numbers_plus_call_%": r2a, "relative_gain_%": 100 * (r2a / r2n - 1),
                 "insample_R2_numbers_%": 100 * b0.rsquared, "insample_R2_with_text_%": 100 * b1.rsquared}

# who to listen to: each part of the call on its own, and levels vs. changes
GROUPS = {"Scripted remarks": SCRIPT, "Management answers": [c for c in QA if c.startswith(("tone_ans", "neg_ans", "unc_ans", "weak_ans"))],
          "Analyst questions": ["tone_q", "tone_q_abn", "tone_q_chg"],
          "Evasion & non-answers": [c for c in QA if c.startswith(("evasion", "nonanswer", "ans_q"))],
          "Levels (what is said)": [c for c in text_cols if not c.endswith(("_abn", "_chg"))],
          "Changes vs. firm history": [c for c in text_cols if c.endswith(("_abn", "_chg"))]}
spk = []
for k, v in GROUPS.items():
    ic, r2 = skill(wf_ols(v)); spk.append({"group": k, "n_features": len(v), "rank_IC": ic.mean(), "IC_t": nw(ic, 2)[1]})
spk = pd.DataFrame(spk); spk.round(4).to_csv(f"{OUT}/table_speakers.csv", index=False); R["speakers"] = spk.round(4).to_dict("records")

# how a desk would use it: hit rates and per-event spreads of the most bullish vs. most bearish calls
# (GBRT forecasts of the overnight move, trailing 91-day cutoffs), and what they mean on a $10m long / $10m short pair.
# LIKELY_SHARE is an outside assumption, not estimated here: published intraday studies put about two-thirds of the
# close-to-open move before 20:00 (Christensen, Timmermann & Veliyev 2024; Dubach 2026), so a desk entering when the
# call ends keeps roughly a third.
NOTIONAL, LIKELY_SHARE = 10_000_000, 1 / 3
desk = []
for n, lab in [(5, "Top vs. bottom fifth"), (10, "Top vs. bottom tenth")]:
    row = {"groups": lab}
    for st, k in [("CONTROLS", "numbers"), ("ALL", "with_call")]:
        p = P["gap"]; b = trailing_bucket(p, f"{SIG}|{st}", n=n); d = p.assign(b=b).dropna(subset=["b", "gap"])
        top, bot = d[d.b == n - 1].gap, d[d.b == 0].gap
        row.update({f"{k}_top_up_%": 100 * (top > 0).mean(), f"{k}_bottom_down_%": 100 * (bot < 0).mean(),
                    f"{k}_spread_pp": top.mean() - bot.mean(), f"{k}_n_top": len(top), f"{k}_n_bottom": len(bot)})
    row["edge_best_pp"] = row["with_call_spread_pp"] - row["numbers_spread_pp"]
    row["edge_likely_pp"] = LIKELY_SHARE * row["edge_best_pp"]
    for k in ["numbers_spread_pp", "with_call_spread_pp", "edge_best_pp", "edge_likely_pp"]:
        row[k.replace("_pp", "_usd")] = NOTIONAL * row[k] / 100
    desk.append(row)
desk = pd.DataFrame(desk); desk.round(3).to_csv(f"{OUT}/table_desk.csv", index=False); R["desk"] = desk.round(3).to_dict("records")
R["base_share_up_overnight_%"] = float(100 * (P["gap"].gap > 0).mean())

# SHAP
shp = {}
for h in H:
    f = f"{OUT}/shap_{h}.pkl"
    if os.path.exists(f):
        s = pd.read_pickle(f).abs().mean().sort_values(ascending=False); shp[h] = s
        s.round(4).to_csv(f"{OUT}/table_shap_{h}.csv")
R["shap_gap_top"] = shp["gap"].head(10).round(4).to_dict() if "gap" in shp else {}
json.dump(R, open(f"{OUT}/results.json", "w"), indent=1, default=float)

# ================================================================= figures
NICE = {"tone_q": "Analyst tone", "tone_prep": "Scripted tone", "tone_ans": "Answer tone", "tone_gap": "Answer − script tone",
        "neg_ans": "Negative words (answers)", "unc_ans": "Uncertainty (answers)", "weak_ans": "Weak modals (answers)",
        "unc_prep": "Uncertainty (script)", "nonanswer": "Non-answers", "ans_q_ratio": "Answer length / question",
        "evasion_tfidf": "Evasion (TF-IDF)", "evasion_emb": "Evasion (embeddings)", "evasion_emb_max": "Most evasive answer",
        "surprise": "EPS surprise", "rev1m": "1-month return", "mom12": "12-month momentum", "size": "Size", "gap": "Pre-open move",
        "car01": "2-day reaction"}
def nice(v):
    base = v.replace("_abn", "").replace("_chg", "")
    suf = " vs. firm norm" if v.endswith("_abn") else (" change" if v.endswith("_chg") else "")
    return NICE.get(base, base) + suf

# Fig 1: layers - numbers, + script, + live Q&A (out-of-sample rank IC), all vs after-close calls
fig, ax = plt.subplots(figsize=(8, 3.6)); xs = np.arange(3); w = 0.36
for k, (sub_, col) in enumerate([("All calls", C["blue"]), ("After-close calls", C["violet"])]):
    v = lay[lay.calls == sub_].rank_IC.values
    ax.bar(xs + (k - 0.5) * w, v, w, color=col, label=sub_ + (" (extended-hours trading during the call)" if k else ""))
    for x, val in zip(xs + (k - 0.5) * w, v):
        ax.text(x, val + 0.004, f"{val:.2f}", ha="center", fontsize=8.5, color="#191919")
ax.set_xticks(xs); ax.set_xticklabels(list(LAYERS)); ax.set_ylim(0.25, max(lay.rank_IC) + 0.03)
ax.set_ylabel("Rank correlation with\novernight move (out-of-sample)"); ax.legend(frameon=False, fontsize=8.5, loc="upper left")
ax.set_title("Each layer of the call adds to what the numbers predict about the overnight move (axis starts at 0.25)", fontsize=9.5, loc="left")
fig.tight_layout(); fig.savefig(f"{FIG}/fig1_layers.png"); plt.close()

# Fig 2: the deadline - rank IC of TEXT, CONTROLS and ALL models by horizon
fig, ax = plt.subplots(figsize=(8, 3.6)); xs = np.arange(len(H)); w = 0.26
for k, (st, col, lab) in enumerate([("ALL", C["blue"], "Numbers + call text"), ("TEXT", C["violet"], "Call text only"), ("CONTROLS", C["grey"], "Numbers only")]):
    vals, errs = [], []
    for h in H:
        p = P[h]; c = f"{SIG}|{st}"
        ic = p.groupby(p.day0.dt.to_period("Q")).apply(lambda g: g[c].corr(g[h], method="spearman"))
        vals.append(ic.mean()); errs.append(1.96 * ic.std() / np.sqrt(len(ic)))
    ax.bar(xs + (k - 1) * w, vals, w, yerr=errs, capsize=2, color=col, label=lab, error_kw={"lw": 0.8})
ax.axhline(0, color="#666", lw=0.8); ax.set_xticks(xs); ax.set_xticklabels([LAB[h] for h in H], fontsize=8.5)
ax.set_ylabel("Rank correlation with outcome"); ax.legend(frameon=False, fontsize=8.5)
ax.set_title("The edge expires at the opening bell (GBRT forecasts, 95% intervals)", fontsize=9.5, loc="left")
fig.tight_layout(); fig.savefig(f"{FIG}/fig2_deadline.png"); plt.close()

# Fig 4: who to listen to
fig, ax = plt.subplots(figsize=(8, 3.4))
order = ["Scripted remarks", "Analyst questions", "Management answers", "Evasion & non-answers", "Levels (what is said)", "Changes vs. firm history"]
sp = spk.set_index("group").loc[order]
cols = [C["blue"], C["violet"], C["blue"], C["grey"], C["aqua"], C["aqua"]]
ax.barh(range(len(order))[::-1], sp.rank_IC.values, color=cols)
for i, (v, n) in enumerate(zip(sp.rank_IC.values, sp.n_features.values)):
    ax.text(v + 0.003, len(order) - 1 - i, f"{v:.2f}  ({n} inputs)", va="center", fontsize=8.5)
ax.set_yticks(range(len(order))[::-1]); ax.set_yticklabels(order); ax.axvline(0, color="#666", lw=0.8)
ax.set_xlabel("Rank correlation with overnight move, each group alone (out-of-sample)"); ax.set_xlim(-0.01, sp.rank_IC.max() + 0.06)
ax.set_title("Analysts' tone carries as much as the whole script; evasion scores carry nothing", fontsize=9.5, loc="left")
fig.tight_layout(); fig.savefig(f"{FIG}/fig4_speakers.png"); plt.close()

# Fig 3: quintile profile - text score vs pre-open move and vs post-open returns
fig, axs = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
for ax, hs, title in [(axs[0], ["gap"], "Before the open"), (axs[1], ["oc", "hold5"], "After the first tradable open")]:
    for h, col in zip(hs, [C["violet"], C["orange"]]):
        p = P[h]; b = trailing_bucket(p, f"{SIG}|TEXT")
        m = p.assign(b=b).groupby("b")[h].mean()
        ax.plot(m.index + 1, m.values, marker="o", lw=2, color=col, label={"gap": "pre-call close → open", "oc": "open → close", "hold5": "open → day 5"}[h])
    ax.axhline(0, color="#666", lw=0.8); ax.set_xticks(range(1, 6)); ax.set_xlabel("Call-text score quintile (1 = most negative)")
    ax.set_title(title, fontsize=9.5, loc="left"); ax.legend(frameon=False, fontsize=8)
axs[0].set_ylabel("Mean market-adjusted return (%)")
fig.tight_layout(); fig.savefig(f"{FIG}/fig3_quintiles.png"); plt.close()

# Fig A1: SHAP importance for the pre-open model (appendix)
if "gap" in shp:
    s = shp["gap"].head(12)[::-1]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.barh([nice(v) for v in s.index], s.values, color=[C["grey"] if v in NUM else C["violet"] for v in s.index])
    ax.set_xlabel("Mean |SHAP| (percentage points of predicted overnight move)")
    ax.set_title("GBRT forecast of the overnight move: main drivers (violet = call text, grey = numbers)", fontsize=9.5, loc="left")
    fig.tight_layout(); fig.savefig(f"{FIG}/figA1_shap.png"); plt.close()
print("report done")
