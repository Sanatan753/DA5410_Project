"""Step 2: baselines + PLS with nested fruit-grouped cross-validation.
Usage: python pls.py [combined_fruits.csv] [output_folder] [raw|abs]
- Reads combined_fruits.csv directly, excludes Reference/Dark scans, and averages readings per subsample.
- Evaluates Guava and Mango separately.
- Outer: 5 folds grouped by fruit_id (sample_id, so all sides of a fruit stay together).
- Inner: grouped 5-fold CV on the training part only picks the PLS component count.
- Scaling and PLS are fitted inside each training fold (sklearn Pipeline).
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score

CHANNELS = ["A", "B", "C", "D", "E", "F", "G", "H", "R", "I", "S", "J", "T", "U", "V", "W", "K", "L"]
VARIETY_MAP = {
    "Red guava": ("Guava", "Red guava"),
    "White guava": ("Guava", "White guava"),
    "White": ("Guava", "White guava"),
    "Thai guava": ("Guava", "Thai guava"),
    "Thailand": ("Guava", "Thai guava"),
    "Thailand guava": ("Guava", "Thai guava"),
    "Indian": ("Guava", "Indian"),
    "Neelam": ("Mango", "Neelam"),
    "Totapuri": ("Mango", "Totapuri"),
    "Totapuri-3": ("Mango", "Totapuri"),
}

SEED, MAXC = 0, 10


def build_subsample_table(csv_path: Path) -> pd.DataFrame:
    """Load combined_fruits.csv, exclude Reference/Dark, and average per subsample."""
    raw_df = pd.read_csv(csv_path)

    # Extract averaged white reference scans for optional absorbance ("abs") features
    white_rows = raw_df[raw_df["sub_sample_notes"].isin(["White", "White ref"])].copy()
    white_scans = white_rows.groupby(
        ["sample_id", "sub_sample_number", "device_id", "channel_id"], as_index=False
    ).agg({"received_at": "min", **{ch: "mean" for ch in CHANNELS}})
    white_scans["dt"] = pd.to_datetime(white_scans["received_at"])

    # Keep only fruit rows (exclude Reference and Dark)
    fruit_df = raw_df[~raw_df["variant"].isin(["Reference", "Dark"])].copy()
    fruit_df["fruit"] = fruit_df["variant"].map(lambda v: VARIETY_MAP[v][0])
    fruit_df["variety"] = fruit_df["variant"].map(lambda v: VARIETY_MAP[v][1])

    # Average the ~30 spectral readings per subsample
    agg_dict = {
        "fruit": "first",
        "variety": "first",
        "variant": "first",
        "brix_value": "first",
        "received_at": "min",
        "device_id": "first",
        "channel_id": "first",
        **{ch: "mean" for ch in CHANNELS},
    }
    sub = fruit_df.groupby(["sample_id", "sub_sample_number"], as_index=False).agg(agg_dict)
    sub = sub.rename(columns={"sample_id": "fruit_id", "brix_value": "brix"})
    sub["dt"] = pd.to_datetime(sub["received_at"])

    for ch in CHANNELS:
        sub[f"raw_{ch}"] = sub[ch]
        sub[f"abs_{ch}"] = np.nan

    # Match each subsample to the latest preceding white scan with the same device_id & channel_id
    for idx, row in sub.iterrows():
        candidates = white_scans[
            (white_scans["device_id"] == row["device_id"])
            & (white_scans["channel_id"] == row["channel_id"])
            & (white_scans["dt"] <= row["dt"])
        ]
        if candidates.empty:
            continue
        matched_white = candidates.sort_values("dt").iloc[-1]
        for ch in CHANNELS:
            if row[ch] > 0 and matched_white[ch] > 0:
                sub.loc[idx, f"abs_{ch}"] = -np.log10(row[ch] / matched_white[ch])

    return sub


def metrics(d: pd.DataFrame, fruit: str, name: str) -> dict:
    return dict(
        fruit=fruit,
        group=name,
        n=len(d),
        fruits=d["fruit_id"].nunique(),
        **{
            f"{m}_{c}": f(d["actual"], d[c])
            for c in ["pred_fruit_mean", "pred_variety_mean", "pred_pls"]
            for m, f in [
                ("RMSE", root_mean_squared_error),
                ("MAE", mean_absolute_error),
                ("R2", r2_score),
            ]
        },
    )


def run_pls_for_fruit(sub_df: pd.DataFrame, fruit: str, feats: list[str], kind: str, out: Path):
    df = sub_df[sub_df["fruit"] == fruit].dropna(subset=feats + ["brix"]).reset_index(drop=True)
    X, y, g = df[feats].values, df["brix"].values, df["fruit_id"].values
    print(f"\n=== {fruit}: {len(df)} subsamples, {df['fruit_id'].nunique()} fruits, features={kind} ===")

    # Shuffle fruit order once so folds are not tied to file order (still grouped)
    rng = np.random.RandomState(SEED)
    ids = np.unique(g)
    perm = dict(zip(ids, rng.permutation(len(ids))))
    gg = np.array([perm[i] for i in g])
    outer = GroupKFold(n_splits=5)

    rows = []
    for fold, (tr, te) in enumerate(outer.split(X, y, gg), 1):
        # Baselines: training-fold means only (no spectra)
        base_all = y[tr].mean()
        vmean = df.iloc[tr].groupby("variety")["brix"].mean()

        pipe = Pipeline([("sc", StandardScaler()), ("pls", PLSRegression(scale=False))])
        ncomp = list(range(1, min(MAXC, len(feats), len(np.unique(g[tr]))) + 1))
        gs = GridSearchCV(
            pipe,
            {"pls__n_components": ncomp},
            cv=GroupKFold(n_splits=5),
            scoring="neg_root_mean_squared_error",
        )
        gs.fit(X[tr], y[tr], groups=gg[tr])
        pred = gs.predict(X[te]).ravel()

        for k, i in enumerate(te):
            rows.append(
                dict(
                    fruit=fruit,
                    fold=fold,
                    fruit_id=g[i],
                    sub_sample_number=df["sub_sample_number"].iloc[i],
                    variety=df["variety"].iloc[i],
                    device_id=df["device_id"].iloc[i],
                    received_at=df["received_at"].iloc[i],
                    actual=y[i],
                    pred_pls=pred[k],
                    pred_fruit_mean=base_all,
                    pred_variety_mean=vmean.get(df["variety"].iloc[i], base_all),
                    n_components=gs.best_params_["pls__n_components"],
                )
            )
        print(f"fold {fold}: test={len(te)} subsamples, components={gs.best_params_['pls__n_components']}")

    P = pd.DataFrame(rows)
    M = pd.DataFrame(
        [metrics(P, fruit, f"{fruit} (all)")] + [metrics(d, fruit, v) for v, d in P.groupby("variety")]
    ).round(3)
    print(M.T.to_string())

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for v, d in P.groupby("variety"):
        ax[0].scatter(d["actual"], d["pred_pls"], label=f"{v} (n={len(d)})", alpha=0.7)
        ax[1].scatter(d["pred_pls"], d["actual"] - d["pred_pls"], alpha=0.7)
    lim = [P["actual"].min() - 0.5, P["actual"].max() + 0.5]
    ax[0].plot(lim, lim, "k--")
    ax[0].set(xlabel="Actual Brix", ylabel="Predicted Brix (held-out fruit)", title=f"{fruit}: Actual vs predicted ({kind})")
    ax[0].legend()
    ax[1].axhline(0, color="k", ls="--")
    ax[1].set(xlabel="Predicted Brix", ylabel="Residual", title=f"{fruit}: Residuals ({kind})")
    fig.tight_layout()
    fig.savefig(out / f"pls_{kind}_{fruit.lower()}_diagnostics.png", dpi=150)
    plt.close(fig)

    return P, M


def main():
    base_dir = Path(__file__).resolve().parent
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else base_dir / "combined_fruits.csv"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else base_dir / "pls_output"
    kind = sys.argv[3] if len(sys.argv) > 3 else "raw"
    if kind not in ("raw", "abs"):
        raise ValueError(f"Unsupported feature mode '{kind}'. Use 'raw' or 'abs'.")

    out.mkdir(parents=True, exist_ok=True)
    sub_df = build_subsample_table(csv_path)
    feats = [f"{kind}_{ch}" for ch in CHANNELS]

    all_preds, all_metrics = [], []
    for fruit in ["Guava", "Mango"]:
        P, M = run_pls_for_fruit(sub_df, fruit, feats, kind, out)
        all_preds.append(P)
        all_metrics.append(M)

    pd.concat(all_preds, ignore_index=True).to_csv(out / f"predictions_pls_{kind}.csv", index=False)
    pd.concat(all_metrics, ignore_index=True).to_csv(out / f"metrics_pls_{kind}.csv", index=False)


if __name__ == "__main__":
    main()
