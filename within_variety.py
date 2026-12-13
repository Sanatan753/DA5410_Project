"""Step 4: within-variety target + white-scan-age study.
Usage: python within_variety.py [combined_fruits.csv] [output_folder] [raw|abs] [none|snv|sum] [svr|pls]
Keep svr.py in the same folder (its table-building and normalisation code is reused).

Idea 1 - within-variety target: the model learns Brix MINUS the training variety mean, then the variety
mean is added back. If the spectra carry no information the prediction falls back to the variety mean,
so the question becomes: do the spectra explain differences *inside* a variety?
NOTE: this model uses variety as an input, so it must be reported separately from spectra-only models.

Idea 2 - white-scan age: held-out errors are split by how old the matched white scan was.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import svr as base
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.svm import SVR
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score


class VarietyCentered(BaseEstimator, RegressorMixin):
    """Last column of X = integer variety code. Fit on (y - variety mean of the training data)."""
    def __init__(self, base=None):
        self.base = base
    def fit(self, X, y):
        codes = X[:, -1].astype(int)
        self.global_ = y.mean()
        self.means_ = {c: y[codes == c].mean() for c in np.unique(codes)}
        shift = np.array([self.means_[c] for c in codes])
        self.base_ = clone(self.base).fit(X[:, :-1], y - shift)
        return self
    def predict(self, X):
        codes = X[:, -1].astype(int)
        shift = np.array([self.means_.get(c, self.global_) for c in codes])
        return np.asarray(self.base_.predict(X[:, :-1])).ravel() + shift


def make_model(kind):
    if kind == "pls":
        pipe = Pipeline([("sc", StandardScaler()), ("pls", PLSRegression(scale=False))])
        grid = {"base__pls__n_components": list(range(1, 11))}
    else:
        pipe = Pipeline([("sc", StandardScaler()),
                         ("svr", TransformedTargetRegressor(regressor=SVR(kernel="rbf"), transformer=StandardScaler()))])
        grid = {"base__svr__regressor__C": [0.1, 1, 10], "base__svr__regressor__epsilon": [0.1, 0.3],
                "base__svr__regressor__gamma": ["scale", 0.01, 0.1]}
    return VarietyCentered(base=pipe), grid


def scores(d, col):
    return dict(RMSE=root_mean_squared_error(d.actual, d[col]), MAE=mean_absolute_error(d.actual, d[col]),
                R2=r2_score(d.actual, d[col]) if len(d) > 1 else np.nan)


def run(sub_df, fruit, feats, model_kind):
    df = sub_df[sub_df.fruit == fruit].dropna(subset=feats + ["brix"]).reset_index(drop=True)
    Xs = base.normalise_rows(df[feats].values, base.NORM)
    codes = pd.factorize(df.variety)[0].astype(float)
    X, y, g = np.column_stack([Xs, codes]), df.brix.values, df.fruit_id.values
    rng = np.random.RandomState(base.SEED)
    ids = np.unique(g); mp = dict(zip(ids, rng.permutation(len(ids)))); gg = np.array([mp[i] for i in g])
    rows = []
    for fold, (tr, te) in enumerate(GroupKFold(n_splits=5).split(X, y, gg), 1):
        vmean = df.iloc[tr].groupby("variety").brix.mean()
        est, grid = make_model(model_kind)
        gs = GridSearchCV(est, grid, cv=GroupKFold(n_splits=5), scoring="neg_root_mean_squared_error")
        gs.fit(X[tr], y[tr], groups=gg[tr])
        pred = gs.predict(X[te])
        print(f"{fruit} fold {fold}: {({k.split('__')[-1]: v for k, v in gs.best_params_.items()})}")
        for k, i in enumerate(te):
            rows.append(dict(fruit=fruit, fold=fold, fruit_id=g[i], sub_sample_number=df.sub_sample_number[i],
                             variety=df.variety[i], device_id=df.device_id[i], received_at=df.received_at[i],
                             white_gap_h=df.white_gap_h[i], actual=y[i], pred_within=pred[k],
                             pred_variety_mean=vmean.get(df.variety[i], y[tr].mean())))
    return pd.DataFrame(rows)


def main():
    a = sys.argv
    csv = Path(a[1]) if len(a) > 1 else Path(__file__).resolve().parent / "combined_fruits.csv"
    out = Path(a[2]) if len(a) > 2 else Path(__file__).resolve().parent / "within_output"
    kind, base.NORM = (a[3] if len(a) > 3 else "abs"), (a[4] if len(a) > 4 else "snv")
    model_kind = a[5] if len(a) > 5 else "svr"
    out.mkdir(parents=True, exist_ok=True)
    sub = base.build_subsample_table(csv)
    feats = [f"{kind}_{c}" for c in base.CHANNELS]
    P = pd.concat([run(sub, f, feats, model_kind) for f in ["Guava", "Mango"]], ignore_index=True)
    tag = f"{model_kind}_{kind}_{base.NORM}"
    P.to_csv(out / f"predictions_within_{tag}.csv", index=False)

    groups = [("Guava (all)", P[P.fruit == "Guava"]), ("Mango (all)", P[P.fruit == "Mango"])] + \
             [(v, d) for v, d in P.groupby("variety") if d.fruit_id.nunique() >= 20]
    M = pd.DataFrame([dict(group=n, n=len(d), fruits=d.fruit_id.nunique(),
                           **{f"{m}_{c}": v for c, col in [("variety_mean", "pred_variety_mean"), ("within", "pred_within")]
                              for m, v in scores(d, col).items()}) for n, d in groups]).round(3)
    M.to_csv(out / f"metrics_within_{tag}.csv", index=False)
    print(f"\n=== Within-variety-target {model_kind.upper()} ({kind}, norm={base.NORM}) vs variety-mean baseline ===")
    print(M.to_string(index=False))

    # White-scan age study (held-out predictions only)
    P["white_age"] = pd.cut(P.white_gap_h, [-1, 24, 1e9], labels=["<=24 h", ">24 h"])
    G = []
    for (fr, ag), d in P.dropna(subset=["white_age"]).groupby(["fruit", "white_age"], observed=True):
        G.append(dict(fruit=fr, white_age=ag, n=len(d), fruits=d.fruit_id.nunique(),
                      RMSE_variety_mean=root_mean_squared_error(d.actual, d.pred_variety_mean),
                      RMSE_within=root_mean_squared_error(d.actual, d.pred_within)))
    G = pd.DataFrame(G); G["delta"] = G.RMSE_within - G.RMSE_variety_mean
    G.round(3).to_csv(out / f"white_age_{tag}.csv", index=False)
    print("\n=== White-scan age (negative delta = model beats variety mean) ===")
    print(G.round(3).to_string(index=False))
    print("\nrows per variety and white age:")
    print(pd.crosstab(P.variety, P.white_age).to_string())


if __name__ == "__main__":
    main()
