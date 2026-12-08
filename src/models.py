"""Step 3: walk-forward prediction of the post-call drift (CAR[2,61]).

For test year Y:
  * training rows: calls whose drift window had closed before 1 January Y (day0 + 61 trading days),
    i.e. an embargo of one quarter, so no training target overlaps the test period
  * validation: the last 12 months of that training window (hyperparameters, early stopping)
  * the final model is refit on training + validation with the chosen hyperparameters
Inputs are trailing-percentile ranks in [-1, 1] (see events.trailing_rank): no look-ahead in scaling.
Feature sets:
  CONTROLS  earnings surprise, announcement reaction, 1-month reversal, 12-month momentum, size
  TEXT      dictionary tone, uncertainty, non-answers, Q-A evasiveness (TF-IDF and embeddings),
            each also relative to the firm's own past calls
  ALL       both
"""
import copy, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import LinearRegression, ElasticNet
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
import lightgbm as lgb

warnings.filterwarnings("ignore")


def mse(y, f):
    return float(np.mean((y - f) ** 2))


def fit_ols(Xt, yt, Xv, yv, seed):
    return LinearRegression().fit(np.vstack([Xt, Xv]), np.r_[yt, yv]), {}


def fit_enet(Xt, yt, Xv, yv, seed):
    best = min(((mse(yv, ElasticNet(alpha=a, l1_ratio=0.5).fit(Xt, yt).predict(Xv)), a)
                for a in np.logspace(-3, 0.5, 8)))
    return ElasticNet(alpha=best[1], l1_ratio=0.5).fit(np.vstack([Xt, Xv]), np.r_[yt, yv]), {"alpha": best[1]}


def fit_rf(Xt, yt, Xv, yv, seed):
    def mk(d):
        return RandomForestRegressor(n_estimators=200, max_depth=d, min_samples_leaf=100, max_features=0.33,
                                     n_jobs=-1, random_state=seed)
    best = min(((mse(yv, mk(d).fit(Xt, yt).predict(Xv)), d) for d in (3, 5)))
    return mk(best[1]).fit(np.vstack([Xt, Xv]), np.r_[yt, yv]), {"depth": best[1]}


def fit_gbrt(Xt, yt, Xv, yv, seed):
    best = None
    for leaves in (4, 8):
        m = lgb.LGBMRegressor(objective="huber", alpha=10.0, learning_rate=0.02, n_estimators=2000,
                              num_leaves=leaves, min_child_samples=200, subsample=0.7, subsample_freq=1,
                              colsample_bytree=0.7, random_state=seed, verbose=-1, n_jobs=2)
        m.fit(Xt, yt, eval_set=[(Xv, yv)], callbacks=[lgb.early_stopping(100, verbose=False)])
        s = mse(yv, m.predict(Xv))
        if best is None or s < best[0]:
            best = (s, leaves, max(m.best_iteration_, 20))
    m = lgb.LGBMRegressor(objective="huber", alpha=10.0, learning_rate=0.02, n_estimators=best[2],
                          num_leaves=best[1], min_child_samples=200, subsample=0.7, subsample_freq=1,
                          colsample_bytree=0.7, random_state=seed, verbose=-1, n_jobs=2)
    return m.fit(np.vstack([Xt, Xv]), np.r_[yt, yv]), {"leaves": best[1], "trees": best[2]}


class _Ens:
    def __init__(self, nets): self.nets = nets
    def predict(self, X): return np.mean([n.predict(X) for n in self.nets], axis=0)


def fit_nn(Xt, yt, Xv, yv, seed, n_seeds=3):
    """Two-layer ReLU net (32-16), Adam, L2, early stopping on the time-ordered validation year; 3-seed ensemble."""
    nets = []
    for s in range(n_seeds):
        net = MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1e-2, batch_size=256, learning_rate_init=1e-3,
                           max_iter=1, warm_start=True, random_state=seed + s)
        best, bs, bad = None, np.inf, 0
        for _ in range(60):
            net.fit(Xt, yt); v = mse(yv, net.predict(Xv))
            if v < bs - 1e-4:
                best, bs, bad = copy.deepcopy(net), v, 0
            else:
                bad += 1
                if bad >= 5:
                    break
        nets.append(best)
    return _Ens(nets), {}


MODELS = {"OLS": fit_ols, "ENet": fit_enet, "RF": fit_rf, "GBRT": fit_gbrt, "NN": fit_nn}


def walk_forward(ev, X, sets, models=("OLS", "ENet", "RF", "GBRT", "NN"), first=2016, last=2025,
                 target="drift", log=print, shap_model=("GBRT", "ALL"), embargo_days=91, clip=50):
    """ev: event panel aligned with X (trailing-rank inputs). sets: {name: [columns]}."""
    ok = ev[target].notna() & X.notna().all(axis=1)
    end = ev.day0 + pd.Timedelta(days=embargo_days)             # target window must have closed
    preds, params, shap = [], [], []
    for Y in range(first, last + 1):
        start = pd.Timestamp(f"{Y}-01-01")
        tr_all = ok & (end < start)
        va = tr_all & (ev.day0 >= start - pd.Timedelta(days=365 + embargo_days))
        tr = tr_all & ~va
        te = ok & (ev.day0.dt.year == Y)
        if te.sum() == 0:
            continue
        out = ev.loc[te, list(dict.fromkeys(["symbol", "day0", "drift", "car01", "surprise", "size", target]))].copy()
        y_tr, y_va = ev.loc[tr, target].clip(-clip, clip).values, ev.loc[va, target].clip(-clip, clip).values  # winsorised targets
        for sname, cols in sets.items():
            Xt, Xv, Xe = X.loc[tr, cols].values, X.loc[va, cols].values, X.loc[te, cols].values
            for m in models:
                model, p = MODELS[m](Xt, y_tr, Xv, y_va, seed=Y)
                out[f"{m}|{sname}"] = model.predict(Xe)
                params.append({"year": Y, "set": sname, "model": m, **p})
                if (m, sname) == shap_model:
                    c = model.booster_.predict(Xe, pred_contrib=True)[:, :-1]
                    shap.append(pd.DataFrame(c, columns=cols, index=out.index))
            log(f"{Y} {sname} done  train={tr.sum()} val={va.sum()} test={te.sum()}")
        preds.append(out)
    return pd.concat(preds), pd.DataFrame(params), (pd.concat(shap) if shap else None)
