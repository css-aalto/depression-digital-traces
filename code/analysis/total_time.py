"""
Total daily use: high vs no depression, per device.

Input:  data/phq9.csv, outputs/features/<device>_features.csv
Output: outputs/analysis/total_time_comparison.csv
"""

import sys
import warnings
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  
    DEVICES, DEVICE_LABELS, OUTPUT_DIR, define_groups, feature_file, hedges_g,
    log1p_transform, report_welch, welch_test,
)
from group_comparison import bootstrap_hedges_g_ci  

warnings.filterwarnings("ignore")

FEATURE = "total_time_daily_hr"
OUT = OUTPUT_DIR / "analysis"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    high_pids, none_pids = define_groups()
    rows = []
    for device in DEVICES:
        feat = pd.read_csv(feature_file(device))
        feat = feat[feat["pid"].isin(high_pids) | feat["pid"].isin(none_pids)]
        per_pid = feat.groupby("pid")[FEATURE].mean()
        high_raw = per_pid[per_pid.index.isin(high_pids)].dropna()
        none_raw = per_pid[per_pid.index.isin(none_pids)].dropna()
        high, none = log1p_transform(high_raw), log1p_transform(none_raw)

        t, p, df = welch_test(high, none)
        g = hedges_g(high, none)
        lo, hi = bootstrap_hedges_g_ci(high, none)
        row = {"device": DEVICE_LABELS[device], "feature": FEATURE,
               "n_high": len(high), "n_none": len(none),
               "high_mean_raw": high_raw.mean(), "none_mean_raw": none_raw.mean(),
               "hedges_g": g, "g_CI95_lo": lo, "g_CI95_hi": hi,
               "t_welch": t, "df_welch": df, "p_welch": p}
        row["report"] = report_welch(t, df, p, g, lo, hi)
        rows.append(row)

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "total_time_comparison.csv", index=False)
    cols = ["device", "n_high", "n_none", "high_mean_raw", "none_mean_raw", "hedges_g",
            "g_CI95_lo", "g_CI95_hi", "p_welch"]
    print(res[cols].to_string(index=False))


if __name__ == "__main__":
    main()
