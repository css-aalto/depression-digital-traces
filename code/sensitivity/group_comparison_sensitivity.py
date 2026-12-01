"""
Group comparison robustness: 4 preprocessing variants x Welch / Mann-Whitney.

Input:  data/phq9.csv, outputs/features/<device>_features.csv
Output: outputs/sensitivity/<device>_sensitivity_all_methods.csv, <device>_sensitivity_vs_primary.csv,
        sensitivity_summary.csv, sensitivity_test_agreement.csv
"""

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, norm
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (  # noqa: E402
    ALPHA, DEVICES, DEVICE_LABELS, FEATURE_GROUPS, FEATURE_LABELS, OUTPUT_DIR,
    PHQ9_FILE, as_numeric, define_groups, feature_file, hedges_g,
    fmt_p, log1p_transform, prepare_participant_data, primary_transform, welch_test,
)

warnings.filterwarnings("ignore")

Z_THRESHOLD = 3.0
WINSOR_LOWER = 0.01
WINSOR_UPPER = 0.99

METHODS = ["primary", "winsorization", "zscore_removal", "log_all"]



# Preprocessing


def winsorize_series(s):
    s = as_numeric(s)
    valid = s.dropna()
    if len(valid) < 3:
        return s
    return s.clip(lower=valid.quantile(WINSOR_LOWER), upper=valid.quantile(WINSOR_UPPER))


def zscore_remove_series(s):
    """|z| > Z_THRESHOLD -> NaN."""
    s = as_numeric(s)
    valid = s.dropna()
    if len(valid) < 3:
        return s
    sd = valid.std(ddof=1)
    if sd == 0 or np.isnan(sd):
        return s
    z = (s - valid.mean()) / sd
    cleaned = s.copy()
    cleaned.loc[z.abs() > Z_THRESHOLD] = np.nan
    return cleaned


def transform_for_method(s, feature, method):
    if method == "primary":
        return primary_transform(s, feature)
    if method == "winsorization":
        return winsorize_series(s)
    if method == "zscore_removal":
        return zscore_remove_series(s)
    if method == "log_all":
        return log1p_transform(s)
    raise ValueError(f"Unknown preprocessing method: {method}")


def mann_whitney_test(x, y):
    """Mann-Whitney U: U, p, signed z, r = z / sqrt(n)."""
    x = pd.Series(x).dropna().astype(float)
    y = pd.Series(y).dropna().astype(float)
    if len(x) < 2 or len(y) < 2:
        return np.nan, np.nan, np.nan, np.nan
    res = mannwhitneyu(x, y, alternative="two-sided", method="asymptotic")
    u, p = res.statistic, res.pvalue
    z = norm.isf(p / 2) * np.sign(u - len(x) * len(y) / 2)
    return u, p, z, z / np.sqrt(len(x) + len(y))




def run_method(df_pid, features, method, device_label):
    rows = []
    for feature in features:
        high = transform_for_method(
            df_pid.loc[df_pid["__group__"] == "high", feature], feature, method).dropna()
        none = transform_for_method(
            df_pid.loc[df_pid["__group__"] == "none", feature], feature, method).dropna()
        t, p_welch, df_welch = welch_test(high, none)
        u, p_mw, z_mw, r_mw = mann_whitney_test(high, none)
        rows.append({
            "device": device_label,
            "preprocessing": method,
            "feature": feature,
            "label": FEATURE_LABELS.get(feature, feature),
            "group": FEATURE_GROUPS.get(feature, ""),
            "n_high": len(high),
            "n_none": len(none),
            "high_mean": high.mean() if len(high) else np.nan,
            "none_mean": none.mean() if len(none) else np.nan,
            "hedges_g": hedges_g(high, none),
            "t_welch": t,
            "df_welch": df_welch,
            "p_welch": p_welch,
            "mw_u": u,
            "z_mw": z_mw,
            "r_mw": r_mw,
            "p_mw": p_mw,
        })
    result = pd.DataFrame(rows)
    for p_col, fdr_col in [("p_welch", "p_welch_fdr"), ("p_mw", "p_mw_fdr")]:
        valid = result[p_col].notna()
        if valid.any():
            result.loc[valid, fdr_col] = multipletests(
                result.loc[valid, p_col], method="fdr_bh")[1]
    result["welch_significant"] = result["p_welch_fdr"] < ALPHA
    result["mw_significant"] = result["p_mw_fdr"] < ALPHA
    result["test_agreement"] = result["welch_significant"] == result["mw_significant"]
    result["report_mw"] = [
        f"z = {r.z_mw:.2f}, {fmt_p(r.p_mw)}, {fmt_p(r.p_mw_fdr, 'P_FDR')}, r = {r.r_mw:.3f}"
        for r in result.itertuples()]
    return result



# Summaries

def compare_to_primary(all_results, device_label):
    primary = all_results[all_results["preprocessing"] == "primary"][[
        "feature", "hedges_g", "p_welch", "p_welch_fdr", "welch_significant",
        "p_mw", "p_mw_fdr", "mw_significant",
    ]].rename(columns={
        "hedges_g": "primary_g",
        "p_welch": "primary_p_welch",
        "p_welch_fdr": "primary_p_welch_fdr",
        "welch_significant": "primary_welch_significant",
        "p_mw": "primary_p_mw",
        "p_mw_fdr": "primary_p_mw_fdr",
        "mw_significant": "primary_mw_significant",
    })
    comparison = all_results[all_results["preprocessing"] != "primary"].merge(
        primary, on="feature", how="left")
    comparison["g_deviation"] = comparison["hedges_g"] - comparison["primary_g"]
    comparison["absolute_g_deviation"] = comparison["g_deviation"].abs()
    comparison["welch_significance_changed"] = (
        comparison["welch_significant"] != comparison["primary_welch_significant"])
    comparison["mw_significance_changed"] = (
        comparison["mw_significant"] != comparison["primary_mw_significant"])
    comparison["device"] = device_label
    return comparison


def make_test_agreement_summary(all_results, device_label):
    primary = all_results[all_results["preprocessing"] == "primary"]
    n = len(primary)
    if n == 0:
        return pd.DataFrame()
    agreement_n = int(primary["test_agreement"].sum())
    divergent = primary[~primary["test_agreement"]]["label"].tolist()
    return pd.DataFrame([{
        "device": device_label,
        "n_features": n,
        "agreement_n": agreement_n,
        "agreement_percent": 100 * agreement_n / n,
        "n_divergent": len(divergent),
        "divergent_features": "; ".join(divergent),
    }])


def make_sensitivity_summary(comparison):
    rows = []
    for method in METHODS[1:]:
        sub = comparison[comparison["preprocessing"] == method]
        if sub.empty:
            continue
        rows.append({
            "device": sub["device"].iloc[0],
            "preprocessing": method,
            "n_features": len(sub),
            "mean_absolute_g_deviation": sub["absolute_g_deviation"].mean(),
            "median_absolute_g_deviation": sub["absolute_g_deviation"].median(),
            "max_absolute_g_deviation": sub["absolute_g_deviation"].max(),
            "correlation_with_primary_g": sub[["hedges_g", "primary_g"]].corr().iloc[0, 1],
            "welch_significance_changes": int(sub["welch_significance_changed"].sum()),
            "mw_significance_changes": int(sub["mw_significance_changed"].sum()),
        })
    return pd.DataFrame(rows)




def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--phq9", type=Path, default=PHQ9_FILE)
    parser.add_argument("--out-dir", type=Path, default=OUTPUT_DIR / "sensitivity")
    args = parser.parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    high_pids, none_pids = define_groups(args.phq9)

    summaries, agreements = [], []

    for device in DEVICES:
        label = DEVICE_LABELS[device]
        df_pid, available = prepare_participant_data(
            pd.read_csv(feature_file(device)), high_pids, none_pids)

        all_results = pd.concat(
            [run_method(df_pid, available, m, label) for m in METHODS],
            ignore_index=True)
        for m in METHODS:
            r = all_results[all_results["preprocessing"] == m]
            print(f"{label} {m}: Welch {r['welch_significant'].sum()}, "
                  f"MWU {r['mw_significant'].sum()}")
        all_results.to_csv(out_dir / f"{device}_sensitivity_all_methods.csv", index=False)

        comparison = compare_to_primary(all_results, label)
        comparison.to_csv(out_dir / f"{device}_sensitivity_vs_primary.csv", index=False)

        agreements.append(make_test_agreement_summary(all_results, label))
        summaries.append(make_sensitivity_summary(comparison))

    pd.concat(summaries, ignore_index=True).to_csv(
        out_dir / "sensitivity_summary.csv", index=False)
    pd.concat(agreements, ignore_index=True).to_csv(
        out_dir / "sensitivity_test_agreement.csv", index=False)


if __name__ == "__main__":
    main()
