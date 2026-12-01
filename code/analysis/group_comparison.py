"""
Group comparison: high vs no depression, per device.

Input:  data/phq9.csv, outputs/features/<device>_features.csv
Output: outputs/analysis/<device>_group_comparison.csv
"""

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (  # noqa: E402
    ALPHA, DEVICES, DEVICE_LABELS, FEATURE_DIR, FEATURE_GROUPS, FEATURE_LABELS, FEATURES,
    OUTPUT_DIR, PHQ9_FILE, define_groups, feature_file, hedges_g,
    prepare_participant_data, primary_transform, report_welch, welch_test,
)

warnings.filterwarnings("ignore")

N_BOOT = 5000          # bootstrap resamples
CI_LEVEL = 0.95
BOOTSTRAP_SEED = 42

OUTPUT_COLUMNS = [
    "device", "feature", "group", "label", "n_high", "n_none",
    "high_mean_raw", "none_mean_raw", "hedges_g", "g_CI95_lo", "g_CI95_hi",
    "t_welch", "df_welch", "p_welch", "p_welch_fdr", "significant_(NHST)", "report",
]


def bootstrap_hedges_g_ci(x, y, n_boot=N_BOOT, ci=CI_LEVEL, seed=BOOTSTRAP_SEED):
    """Hedges' g, percentile bootstrap CI."""
    x = pd.Series(x).dropna().astype(float).to_numpy()
    y = pd.Series(y).dropna().astype(float).to_numpy()
    n1, n2 = len(x), len(y)
    if n1 < 2 or n2 < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    g_values = []
    for _ in range(n_boot):
        x_boot = rng.choice(x, size=n1, replace=True)
        y_boot = rng.choice(y, size=n2, replace=True)
        g_boot = hedges_g(x_boot, y_boot)
        if np.isfinite(g_boot):
            g_values.append(g_boot)
    if not g_values:
        return np.nan, np.nan
    alpha = (1 - ci) / 2
    lo, hi = np.quantile(g_values, [alpha, 1 - alpha])
    return lo, hi


def run_analysis(df_pid, features, device_label):
    rows = []
    for feature in features:
        high_raw_all = df_pid.loc[df_pid["__group__"] == "high", feature]
        none_raw_all = df_pid.loc[df_pid["__group__"] == "none", feature]

        # transformed scale
        high = primary_transform(high_raw_all, feature).dropna()
        none = primary_transform(none_raw_all, feature).dropna()
        # raw means
        high_raw = pd.to_numeric(high_raw_all, errors="coerce").dropna()
        none_raw = pd.to_numeric(none_raw_all, errors="coerce").dropna()

        t, p, df_welch = welch_test(high, none)
        g = hedges_g(high, none)
        g_lo, g_hi = bootstrap_hedges_g_ci(high, none)

        rows.append({
            "device": device_label,
            "feature": feature,
            "group": FEATURE_GROUPS.get(feature, ""),
            "label": FEATURE_LABELS.get(feature, feature),
            "n_high": len(high),
            "n_none": len(none),
            "high_mean_raw": high_raw.mean() if len(high_raw) else np.nan,
            "none_mean_raw": none_raw.mean() if len(none_raw) else np.nan,
            "hedges_g": g,
            "g_CI95_lo": g_lo,
            "g_CI95_hi": g_hi,
            "t_welch": t,
            "df_welch": df_welch,
            "p_welch": p,
        })

    result = pd.DataFrame(rows)
    valid = result["p_welch"].notna()
    if valid.any():
        result.loc[valid, "p_welch_fdr"] = multipletests(
            result.loc[valid, "p_welch"], method="fdr_bh"
        )[1]
    result["significant_(NHST)"] = result["p_welch_fdr"] < ALPHA
    result["report"] = [
        report_welch(r.t_welch, r.df_welch, r.p_welch, r.hedges_g, r.g_CI95_lo, r.g_CI95_hi,
                     p_fdr=r.p_welch_fdr)
        for r in result.itertuples()]
    return result[[c for c in OUTPUT_COLUMNS if c in result.columns]]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--phq9", type=Path, default=PHQ9_FILE)
    parser.add_argument("--features-dir", type=Path, default=FEATURE_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUTPUT_DIR / "analysis")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    high_pids, none_pids = define_groups(args.phq9)

    for device in DEVICES:
        label = DEVICE_LABELS[device]
        feat_raw = pd.read_csv(feature_file(device, args.features_dir))
        df_pid, available = prepare_participant_data(feat_raw, high_pids, none_pids)
        missing = [f for f in FEATURES if f not in available]
        if missing:
            print("missing features:", ", ".join(missing))

        result = run_analysis(df_pid, available, label)
        out = args.out_dir / f"{device}_group_comparison.csv"
        result.to_csv(out, index=False)

        sig = result["significant_(NHST)"]
        print(f"{label}: high n = {(df_pid['__group__'] == 'high').sum()}, "
              f"none n = {(df_pid['__group__'] == 'none').sum()}, "
              f"FDR < {ALPHA}: {sig.sum()}/{len(result)}")
        if sig.any():
            print(result.loc[sig, ["label", "hedges_g", "g_CI95_lo", "g_CI95_hi",
                                   "p_welch", "p_welch_fdr"]].to_string(index=False))


if __name__ == "__main__":
    main()
