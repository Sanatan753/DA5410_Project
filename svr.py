"""Step 3: baselines + SVR (RBF) with nested fruit-grouped cross-validation.
Usage: python svr.py [combined_fruits.csv] [output_folder] [raw|abs]
- Reads combined_fruits.csv directly, excludes Reference/Dark scans, and averages readings per subsample.
- Evaluates Guava and Mango separately.
- Outer: 5 folds grouped by fruit_id (sample_id, so all sides of a fruit stay together).
- Inner: grouped 5-fold CV on the training part only picks the SVR C, epsilon and gamma.
- Scaling and SVR are fitted inside each training fold (sklearn Pipeline).
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.svm import SVR
from sklearn.compose import TransformedTargetRegressor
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
NORM = "none"


def normalise_rows(X: np.ndarray, how: str) -> np.ndarray:
    """Per-spectrum normalisation. Each row uses only its own values, so nothing is learned from other
    samples and there is no train/test leakage."""
    if how == "snv":   # standard normal variate: subtract the spectrum's mean, divide by its std
        return (X - X.mean(1, keepdims=True)) / X.std(1, keepdims=True)
    if how == "sum":   # divide by the spectrum's total (positive raw intensities only)
        return X / X.sum(1, keepdims=True)
    return X


def build_subsample_table(csv_path: Path) -> pd.DataFrame:
    """Load combined_fruits.csv, exclude Reference/Dark, and average per subsample."""
    raw_df = pd.read_csv(csv_path)

    # Reference scans live in rows whose variant is Reference/Dark; notes say White / White ref / Dark
    ref = raw_df[raw_df["variant"].isin(["Reference", "Dark"])]
    def scans(notes):
        r = ref[ref["sub_sample_notes"].isin(notes)]
        r = r.groupby(["sample_id", "sub_sample_number", "device_id", "channel_id"], as_index=False).agg(
            received_at=("received_at", "min"), **{ch: (ch, "mean") for ch in CHANNELS})
        r["dt"] = pd.to_datetime(r["received_at"])
        r["ref_name"] = r["sample_id"] + "#" + r["sub_sample_number"].astype(str)
        return r
    white_scans, dark_scans = scans(["White", "White ref"]), scans(["Dark"])
    print(f"Reference scans found: {len(white_scans)} white, {len(dark_scans)} dark")

    # Keep only fruit rows (exclude Reference and Dark)
    fruit_df = raw_df[~raw_df["variant"].isin(["Reference", "Dark"])].copy()
    fruit_df["fruit"] = fruit_df["variant"].map(lambda v: VARIETY_MAP[v][0])
    fruit_df["variety"] = fruit_df["variant"].map(lambda v: VARIETY_MAP[v][1])

    # Average the ~30 spectral readings per subsample
    agg_dict = {
        "fruit": "first", "variety": "first", "variant": "first", "brix_value": "first",
        "received_at": "min", "device_id": "first", "channel_id": "first", "reading_id": "count",
        **{ch: "mean" for ch in CHANNELS},
    }
    sub = fruit_df.groupby(["sample_id", "sub_sample_number"], as_index=False).agg(agg_dict)
    sub = sub.rename(columns={"sample_id": "fruit_id", "brix_value": "brix", "reading_id": "n_readings",
                              "variant": "variety_original"})
    sub["dt"] = pd.to_datetime(sub["received_at"])

    for ch in CHANNELS:
        sub[f"raw_{ch}"] = sub[ch]
        sub[f"abs_{ch}"] = np.nan    # eq. 2: -log10(I/W)
        sub[f"absd_{ch}"] = np.nan   # eq. 3: -log10((I-D)/(W-D)), optional
    sub["white_ref"], sub["white_gap_h"], sub["dark_ref"], sub["reference_status"] = "", np.nan, "", ""
    sub["n_neg_abs"] = 0

    def latest(scan_df, row):
        c = scan_df[(scan_df["device_id"] == row["device_id"]) & (scan_df["channel_id"] == row["channel_id"])
                    & (scan_df["dt"] <= row["dt"])]
        return None if c.empty else c.sort_values("dt").iloc[-1]

    # Match each subsample to the latest PRECEDING white (and dark) with the same device_id & channel_id.
    # If none exists, mark it explicitly; never fall back to another device's reference.
    for idx, row in sub.iterrows():
        w, d = latest(white_scans, row), latest(dark_scans, row)
        if w is None:
            sub.loc[idx, "reference_status"] = "no_preceding_white_same_device"
            continue
        sub.loc[idx, ["white_ref", "reference_status"]] = [w["ref_name"], "matched"]
        sub.loc[idx, "white_gap_h"] = (row["dt"] - w["dt"]).total_seconds() / 3600
        if d is not None:
            sub.loc[idx, "dark_ref"] = d["ref_name"]
        neg = 0
        for ch in CHANNELS:
            if row[ch] > 0 and w[ch] > 0:
                v = -np.log10(row[ch] / w[ch]); sub.loc[idx, f"abs_{ch}"] = v; neg += v < 0
            if d is not None and row[ch] - d[ch] > 0 and w[ch] - d[ch] > 0:
                sub.loc[idx, f"absd_{ch}"] = -np.log10((row[ch] - d[ch]) / (w[ch] - d[ch]))
        sub.loc[idx, "n_neg_abs"] = neg

    return sub


def metrics(d: pd.DataFrame, fruit: str, name: str) -> dict:
    return dict(
        fruit=fruit,
        group=name,
        n=len(d),
        fruits=d["fruit_id"].nunique(),
        **{
            f"{m}_{c}": f(d["actual"], d[c])
            for c in ["pred_fruit_mean", "pred_variety_mean", "pred_svr"]
            for m, f in [
                ("RMSE", root_mean_squared_error),
                ("MAE", mean_absolute_error),
                ("R2", r2_score),
            ]
        },
    )


def run_svr_for_fruit(sub_df: pd.DataFrame, fruit: str, feats: list[str], kind: str, out: Path):
    df = sub_df[sub_df["fruit"] == fruit].dropna(subset=feats + ["brix"]).reset_index(drop=True)
    X, y, g = normalise_rows(df[feats].values, NORM), df["brix"].values, df["fruit_id"].values
    print(f"\n=== {fruit}: {len(df)} subsamples, {df['fruit_id'].nunique()} fruits, features={kind}, norm={NORM} ===")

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

        # SVR (RBF): features and target standardised inside each training fold so C/epsilon/gamma are scale-free.
        pipe = Pipeline([("sc", StandardScaler()),
                         ("svr", TransformedTargetRegressor(regressor=SVR(kernel="rbf"), transformer=StandardScaler()))])
        grid = {"svr__regressor__C": [0.1, 1, 10],
                "svr__regressor__epsilon": [0.1, 0.3],
                "svr__regressor__gamma": ["scale", 0.01, 0.1]}
        gs = GridSearchCV(pipe, grid, cv=GroupKFold(n_splits=5), scoring="neg_root_mean_squared_error")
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
                    pred_svr=pred[k],
                    pred_fruit_mean=base_all,
                    pred_variety_mean=vmean.get(df["variety"].iloc[i], base_all),
                    best_params=str({k.split('__')[-1]: v for k, v in gs.best_params_.items()}),
                )
            )
        print(f"fold {fold}: test={len(te)} subsamples, params={ {k.split('__')[-1]: v for k, v in gs.best_params_.items()} }")

    P = pd.DataFrame(rows)
    M = pd.DataFrame(
        [metrics(P, fruit, f"{fruit} (all)")] + [metrics(d, fruit, v) for v, d in P.groupby("variety")]
    ).round(3)
    print(M.T.to_string())

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for v, d in P.groupby("variety"):
        ax[0].scatter(d["actual"], d["pred_svr"], label=f"{v} (n={len(d)})", alpha=0.7)
        ax[1].scatter(d["pred_svr"], d["actual"] - d["pred_svr"], alpha=0.7)
    lim = [P["actual"].min() - 0.5, P["actual"].max() + 0.5]
    ax[0].plot(lim, lim, "k--")
    ax[0].set(xlabel="Actual Brix", ylabel="Predicted Brix (held-out fruit)", title=f"{fruit}: Actual vs predicted ({kind})")
    ax[0].legend()
    ax[1].axhline(0, color="k", ls="--")
    ax[1].set(xlabel="Predicted Brix", ylabel="Residual", title=f"{fruit}: Residuals ({kind})")
    fig.tight_layout()
    fig.savefig(out / f"svr_{kind}_{fruit.lower()}_diagnostics.png", dpi=150)
    plt.close(fig)

    return P, M


def audit(sub):
    print("\n--- Reference audit ---")
    print(sub["reference_status"].value_counts().to_string())
    m = sub[sub["reference_status"] == "matched"]
    print(f"white gap (hours): median {m.white_gap_h.median():.1f}, max {m.white_gap_h.max():.1f}")
    print(f"channels with negative absorbance: {int(sub.n_neg_abs.sum())} in {int((sub.n_neg_abs > 0).sum())} subsamples")
    print(f"channels excluded from eq.3 (missing/non-positive): {int(sub[[f'absd_{c}' for c in CHANNELS]].isna()[sub.reference_status=='matched'].values.sum())}")
    print(pd.crosstab(sub.variety, sub.reference_status).to_string())


def main():
    base_dir = Path(__file__).resolve().parent
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else base_dir / "combined_fruits.csv"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else base_dir / "svr_output"
    kind = sys.argv[3] if len(sys.argv) > 3 else "raw"
    global NORM
    NORM = sys.argv[4] if len(sys.argv) > 4 else "none"
    tag = kind if NORM == "none" else f"{kind}_{NORM}"
    if kind not in ("raw", "abs", "absd"):
        raise ValueError(f"Unsupported feature mode '{kind}'. Use raw, abs or absd.")

    out.mkdir(parents=True, exist_ok=True)
    sub_df = build_subsample_table(csv_path)
    sub_df.drop(columns=CHANNELS + ["dt"]).to_csv(out / "sample_table.csv", index=False)
    audit(sub_df)
    feats = [f"{kind}_{ch}" for ch in CHANNELS]

    all_preds, all_metrics = [], []
    for fruit in ["Guava", "Mango"]:
        P, M = run_svr_for_fruit(sub_df, fruit, feats, kind, out)
        all_preds.append(P)
        all_metrics.append(M)

    pd.concat(all_preds, ignore_index=True).to_csv(out / f"predictions_svr_{kind}.csv", index=False)
    pd.concat(all_metrics, ignore_index=True).to_csv(out / f"metrics_svr_{kind}.csv", index=False)


if __name__ == "__main__":
    main()
