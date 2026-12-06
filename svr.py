"""Step 3: baselines + SVR (RBF) with nested fruit-grouped cross-validation.
Usage: python svr.py [combined_fruits.csv] [output_folder] [raw|abs|absd] [none|snv|sum]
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

# List of the 18 spectral channels in wavelength order (410 nm to 940 nm)
CHANNELS = ["A", "B", "C", "D", "E", "F", "G", "H", "R", "I", "S", "J", "T", "U", "V", "W", "K", "L"]

# Map every raw variant string to (fruit_type, clean_variety_name)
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

# Settings for random seed, max components (kept from PLS template), and row normalization
SEED = 0
MAXC = 10
NORM = "none"


def normalise_rows(X, how):
    # Normalize each spectrum row by row (uses only its own values so there is no leakage)
    if how == "snv":
        # Standard Normal Variate: subtract row mean and divide by row standard deviation
        row_mean = X.mean(axis=1, keepdims=True)
        row_std = X.std(axis=1, keepdims=True)
        return (X - row_mean) / row_std
    elif how == "sum":
        # Divide each row by the sum of all its channels
        row_sum = X.sum(axis=1, keepdims=True)
        return X / row_sum
    else:
        return X


def build_subsample_table(csv_path):
    # Read the full combined CSV file
    raw_df = pd.read_csv(csv_path)

    # Separate out the Reference and Dark calibration rows
    ref = raw_df[raw_df["variant"].isin(["Reference", "Dark"])]

    # Helper function to group and average reference scans (White or Dark)
    def scans(notes):
        r = ref[ref["sub_sample_notes"].isin(notes)]
        agg_rules = {"received_at": ("received_at", "min")}
        for ch in CHANNELS:
            agg_rules[ch] = (ch, "mean")
        r = r.groupby(["sample_id", "sub_sample_number", "device_id", "channel_id"], as_index=False).agg(**agg_rules)
        r["dt"] = pd.to_datetime(r["received_at"])
        r["ref_name"] = r["sample_id"] + "#" + r["sub_sample_number"].astype(str)
        return r

    white_scans = scans(["White", "White ref"])
    dark_scans = scans(["Dark"])
    print("Reference scans found:", len(white_scans), "white,", len(dark_scans), "dark")

    # Keep only the actual fruit rows (remove Reference and Dark)
    fruit_df = raw_df[~raw_df["variant"].isin(["Reference", "Dark"])].copy()

    # Add clean fruit and variety columns using VARIETY_MAP
    fruit_list = []
    variety_list = []
    for v in fruit_df["variant"]:
        fruit_name, clean_variety = VARIETY_MAP[v]
        fruit_list.append(fruit_name)
        variety_list.append(clean_variety)
    fruit_df["fruit"] = fruit_list
    fruit_df["variety"] = variety_list

    # Average the ~30 repeated readings for each fruit subsample
    agg_dict = {
        "fruit": "first",
        "variety": "first",
        "variant": "first",
        "brix_value": "first",
        "received_at": "min",
        "device_id": "first",
        "channel_id": "first",
        "reading_id": "count",
    }
    for ch in CHANNELS:
        agg_dict[ch] = "mean"

    sub = fruit_df.groupby(["sample_id", "sub_sample_number"], as_index=False).agg(agg_dict)
    sub = sub.rename(columns={
        "sample_id": "fruit_id",
        "brix_value": "brix",
        "reading_id": "n_readings",
        "variant": "variety_original",
    })
    sub["dt"] = pd.to_datetime(sub["received_at"])

    # Create columns for raw intensity, white-referenced absorbance (abs), and dark+white absorbance (absd)
    for ch in CHANNELS:
        sub["raw_" + ch] = sub[ch]
        sub["abs_" + ch] = np.nan
        sub["absd_" + ch] = np.nan

    # Create columns to track which reference scan was matched
    sub["white_ref"] = ""
    sub["white_gap_h"] = np.nan
    sub["dark_ref"] = ""
    sub["reference_status"] = ""
    sub["n_neg_abs"] = 0

    # Helper function to find the most recent scan before the fruit reading on the same device and channel
    def latest(scan_df, row):
        matches = scan_df[
            (scan_df["device_id"] == row["device_id"])
            & (scan_df["channel_id"] == row["channel_id"])
            & (scan_df["dt"] <= row["dt"])
        ]
        if matches.empty:
            return None
        return matches.sort_values("dt").iloc[-1]

    # Go through each subsample row and calculate absorbance values using its matching white/dark scan
    for idx, row in sub.iterrows():
        w = latest(white_scans, row)
        d = latest(dark_scans, row)

        # If no earlier white scan exists for this device, mark it explicitly
        if w is None:
            sub.loc[idx, "reference_status"] = "no_preceding_white_same_device"
            continue

        sub.loc[idx, "white_ref"] = w["ref_name"]
        sub.loc[idx, "reference_status"] = "matched"
        gap_seconds = (row["dt"] - w["dt"]).total_seconds()
        sub.loc[idx, "white_gap_h"] = gap_seconds / 3600.0

        if d is not None:
            sub.loc[idx, "dark_ref"] = d["ref_name"]

        neg_count = 0
        for ch in CHANNELS:
            # Equation 2: white-referenced absorbance -log10(I / W)
            if row[ch] > 0 and w[ch] > 0:
                val = -np.log10(row[ch] / w[ch])
                sub.loc[idx, "abs_" + ch] = val
                if val < 0:
                    neg_count = neg_count + 1

            # Equation 3: optional dark-and-white absorbance -log10((I - D) / (W - D))
            if d is not None:
                num = row[ch] - d[ch]
                den = w[ch] - d[ch]
                if num > 0 and den > 0:
                    sub.loc[idx, "absd_" + ch] = -np.log10(num / den)

        sub.loc[idx, "n_neg_abs"] = neg_count

    return sub


def metrics(d, fruit, name):
    # Calculate RMSE, MAE, and R2 for both baselines and the SVR model
    result = {
        "fruit": fruit,
        "group": name,
        "n": len(d),
        "fruits": d["fruit_id"].nunique(),
    }

    pred_columns = ["pred_fruit_mean", "pred_variety_mean", "pred_svr"]
    for col in pred_columns:
        result["RMSE_" + col] = root_mean_squared_error(d["actual"], d[col])
        result["MAE_" + col] = mean_absolute_error(d["actual"], d[col])
        result["R2_" + col] = r2_score(d["actual"], d[col])

    return result


def run_svr_for_fruit(sub_df, fruit, feats, kind, out):
    # Filter data for one fruit type and drop rows missing the chosen spectral features
    df = sub_df[sub_df["fruit"] == fruit].dropna(subset=feats + ["brix"]).reset_index(drop=True)

    # Prepare feature matrix X, target array y, and fruit group IDs g
    X_raw = df[feats].values
    X = normalise_rows(X_raw, NORM)
    y = df["brix"].values
    g = df["fruit_id"].values
    print(f"\n=== {fruit}: {len(df)} subsamples, {df['fruit_id'].nunique()} fruits, features={kind}, norm={NORM} ===")

    # Shuffle fruit IDs once so folds are not tied to file order (while keeping all sides of a fruit together)
    rng = np.random.RandomState(SEED)
    unique_ids = np.unique(g)
    shuffled_numbers = rng.permutation(len(unique_ids))
    id_map = {}
    for idx_num, fruit_name_id in enumerate(unique_ids):
        id_map[fruit_name_id] = shuffled_numbers[idx_num]

    shuffled_groups = []
    for fruit_name_id in g:
        shuffled_groups.append(id_map[fruit_name_id])
    gg = np.array(shuffled_groups)

    # Set up 5-fold cross-validation grouped by fruit
    outer = GroupKFold(n_splits=5)

    rows = []
    fold = 1
    for tr, te in outer.split(X, y, gg):
        # Baseline 1: average Brix of the training fold (no spectral data)
        base_all = y[tr].mean()
        # Baseline 2: average Brix for each variety in the training fold
        vmean = df.iloc[tr].groupby("variety")["brix"].mean()

        # Build SVR pipeline: scale X features and scale y target inside each training fold
        svr_model = TransformedTargetRegressor(
            regressor=SVR(kernel="rbf"),
            transformer=StandardScaler(),
        )
        pipe = Pipeline([
            ("sc", StandardScaler()),
            ("svr", svr_model),
        ])

        # Parameter grid to test inside inner cross-validation
        grid = {
            "svr__regressor__C": [0.1, 1, 10],
            "svr__regressor__epsilon": [0.1, 0.3],
            "svr__regressor__gamma": ["scale", 0.01, 0.1],
        }

        # Inner 5-fold CV on the training split to pick the best SVR hyperparameters
        gs = GridSearchCV(
            pipe,
            grid,
            cv=GroupKFold(n_splits=5),
            scoring="neg_root_mean_squared_error",
        )
        gs.fit(X[tr], y[tr], groups=gg[tr])

        # Predict on the held-out test fold
        pred = gs.predict(X[te]).ravel()

        # Save the best parameters in a shorter dictionary for printing
        clean_params = {}
        for param_name, param_val in gs.best_params_.items():
            short_name = param_name.split("__")[-1]
            clean_params[short_name] = param_val

        # Store predictions and baseline values for each test sample
        for k, i in enumerate(te):
            variety_name = df["variety"].iloc[i]
            variety_baseline = vmean.get(variety_name, base_all)
            rows.append({
                "fruit": fruit,
                "fold": fold,
                "fruit_id": g[i],
                "sub_sample_number": df["sub_sample_number"].iloc[i],
                "variety": variety_name,
                "device_id": df["device_id"].iloc[i],
                "received_at": df["received_at"].iloc[i],
                "actual": y[i],
                "pred_svr": pred[k],
                "pred_fruit_mean": base_all,
                "pred_variety_mean": variety_baseline,
                "best_params": str(clean_params),
            })

        print(f"fold {fold}: test={len(te)} subsamples, params={clean_params}")
        fold = fold + 1

    # Put all held-out predictions into a DataFrame and calculate metrics overall and per variety
    P = pd.DataFrame(rows)
    metric_rows = [metrics(P, fruit, fruit + " (all)")]
    for v, d in P.groupby("variety"):
        metric_rows.append(metrics(d, fruit, v))
    M = pd.DataFrame(metric_rows).round(3)
    print(M.T.to_string())

    # Plot Actual vs Predicted and Residuals
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for v, d in P.groupby("variety"):
        ax[0].scatter(d["actual"], d["pred_svr"], label=f"{v} (n={len(d)})", alpha=0.7)
        ax[1].scatter(d["pred_svr"], d["actual"] - d["pred_svr"], alpha=0.7)

    lim = [P["actual"].min() - 0.5, P["actual"].max() + 0.5]
    ax[0].plot(lim, lim, "k--")
    ax[0].set_xlabel("Actual Brix")
    ax[0].set_ylabel("Predicted Brix (held-out fruit)")
    ax[0].set_title(f"{fruit}: Actual vs predicted ({kind})")
    ax[0].legend()

    ax[1].axhline(0, color="k", ls="--")
    ax[1].set_xlabel("Predicted Brix")
    ax[1].set_ylabel("Residual")
    ax[1].set_title(f"{fruit}: Residuals ({kind})")

    fig.tight_layout()
    fig.savefig(out / f"svr_{kind}_{fruit.lower()}_diagnostics.png", dpi=150)
    plt.close(fig)

    return P, M


def audit(sub):
    # Print summary checks on reference scan matching, time gaps, and negative absorbances
    print("\n--- Reference audit ---")
    print(sub["reference_status"].value_counts().to_string())

    matched_rows = sub[sub["reference_status"] == "matched"]
    print(f"white gap (hours): median {matched_rows.white_gap_h.median():.1f}, max {matched_rows.white_gap_h.max():.1f}")
    print(f"channels with negative absorbance: {int(sub.n_neg_abs.sum())} in {int((sub.n_neg_abs > 0).sum())} subsamples")

    absd_cols = ["absd_" + c for c in CHANNELS]
    excluded_count = int(sub[absd_cols].isna()[sub.reference_status == "matched"].values.sum())
    print(f"channels excluded from eq.3 (missing/non-positive): {excluded_count}")
    print(pd.crosstab(sub.variety, sub.reference_status).to_string())


def main():
    # Read optional command-line arguments or use defaults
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

    # Step 1: Build one-row-per-subsample table and run reference audit checks
    sub_df = build_subsample_table(csv_path)
    sub_df.drop(columns=CHANNELS + ["dt"]).to_csv(out / "sample_table.csv", index=False)
    audit(sub_df)

    # Step 2: Run SVR separately for Guava and Mango
    feats = [f"{kind}_{ch}" for ch in CHANNELS]
    all_preds = []
    all_metrics = []
    for fruit in ["Guava", "Mango"]:
        P, M = run_svr_for_fruit(sub_df, fruit, feats, kind, out)
        all_preds.append(P)
        all_metrics.append(M)

    # Step 3: Save combined predictions and metrics tables
    pd.concat(all_preds, ignore_index=True).to_csv(out / f"predictions_svr_{kind}.csv", index=False)
    pd.concat(all_metrics, ignore_index=True).to_csv(out / f"metrics_svr_{kind}.csv", index=False)


if __name__ == "__main__":
    main()
