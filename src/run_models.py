"""Build the event panel and run the walk-forward models for each horizon.

Usage: python src/run_models.py [text_features.pkl]    (env OUT=out, MODELS=OLS,ENet,RF,GBRT,NN)

Horizons (all market-adjusted, percent):
  gap    close before the call -> first tradable open   (how much the market absorbs before you can trade)
  oc     first tradable open -> same-day close          (tradable)
  hold5  first tradable open -> close 4 days later      (tradable)
  drift  trading days 2..61 after day 0                 (tradable, classic post-earnings drift)
Controls only use information available at the forecast time of each horizon.
"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
import pandas as pd
from events import load_bloomberg, build_events, add_firm_relative, trailing_rank, TEXT, ABN
from intraday import load_open_close, entry_returns
from models import walk_forward

text_path = sys.argv[1] if len(sys.argv) > 1 else "out/text_features.pkl"
OUT = os.environ.get("OUT", "out")
models = tuple(os.environ.get("MODELS", "OLS,ENet,RF,GBRT,NN").split(","))
HORIZONS = {
    "gap":   dict(controls=["surprise", "rev1m", "mom12", "size"], embargo_days=10, clip=30),
    "oc":    dict(controls=["surprise", "gap", "rev1m", "mom12", "size"], embargo_days=10, clip=15),
    "hold5": dict(controls=["surprise", "gap", "rev1m", "mom12", "size"], embargo_days=14, clip=25),
    "drift": dict(controls=["surprise", "car01", "rev1m", "mom12", "size"], embargo_days=91, clip=50),
}
only = os.environ.get("HORIZONS")
if only:
    HORIZONS = {k: v for k, v in HORIZONS.items() if k in only.split(",")}

text = pd.read_pickle(text_path)
tri, mcap, earn, spx = pd.read_pickle("out/bbg.pkl") if os.path.exists("out/bbg.pkl") else load_bloomberg()
po, pc, idx = pd.read_pickle("out/bbg_oc.pkl") if os.path.exists("out/bbg_oc.pkl") else load_open_close()
ev, ret, mkt = build_events(text, tri, mcap, earn, spx)
ev = add_firm_relative(ev)
ev = entry_returns(ev, po, pc, tri, idx)
text_cols = [c for c in TEXT if c in ev] + [c + s for c in ABN for s in ("_abn", "_chg") if c + s in ev]
ev, X = trailing_rank(ev, ["surprise", "gap", "car01", "rev1m", "mom12", "size"] + text_cols)
keep = ev.n_pairs >= 3                                          # calls with a real Q&A session
ev, X = ev[keep].copy(), X[keep]
os.makedirs(OUT, exist_ok=True)
ev.to_pickle(f"{OUT}/events.pkl"); X.to_pickle(f"{OUT}/X.pkl"); ret.to_pickle(f"{OUT}/ret.pkl")
pd.Series(text_cols).to_csv(f"{OUT}/text_cols.csv", index=False)
for h, cfg in HORIZONS.items():
    sets = {"CONTROLS": cfg["controls"], "TEXT": text_cols, "ALL": cfg["controls"] + text_cols}
    p, params, shap = walk_forward(ev, X, sets, models=models, target=h, embargo_days=cfg["embargo_days"],
                                   clip=cfg["clip"], log=lambda m: print(h, m, flush=True))
    p.to_pickle(f"{OUT}/preds_{h}.pkl"); params.to_csv(f"{OUT}/params_{h}.csv", index=False)
    if shap is not None:
        shap.to_pickle(f"{OUT}/shap_{h}.pkl")
print("saved")
