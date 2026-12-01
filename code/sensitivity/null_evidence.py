"""
Data for the Bayes factors (null_evidence_bf.R) and minimum detectable effects.

Input:  data/phq9.csv, outputs/features/<device>_features.csv
Output: outputs/sensitivity/null_evidence_data.csv, null_evidence_power.csv
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.power import TTestIndPower

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (  # noqa: E402
    DEVICES, FEATURE_LABELS, OUTPUT_DIR, define_groups, feature_file,
    log1p_transform, prepare_participant_data, primary_transform,
)

warnings.filterwarnings("ignore")

POWER = 0.80
TOTAL = "total_time_daily_hr"
TOTAL_LABEL = "Total daily use (hr/day)"
OUT = OUTPUT_DIR / "sensitivity"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    high_pids, none_pids = define_groups()
    long, power = [], []

    for device in DEVICES:
        feat = pd.read_csv(feature_file(device))
        df_pid, available = prepare_participant_data(feat, high_pids, none_pids)
        T = pd.DataFrame({f: primary_transform(df_pid[f], f) for f in available})
        T.insert(0, "pid", df_pid["pid"].values)
        T.insert(1, "group", df_pid["__group__"].values)

        # total daily use
        sub = feat[feat["pid"].isin(high_pids) | feat["pid"].isin(none_pids)]
        total = log1p_transform(sub.groupby("pid")[TOTAL].mean())
        T[TOTAL] = T["pid"].map(total)

        n_hi = int((T["group"] == "high").sum())
        n_no = int((T["group"] == "none").sum())
        power.append({"device": device, "n_high": n_hi, "n_none": n_no,
                      # scalar or 1-element array
                      "min_detectable_g": float(np.ravel(TTestIndPower().solve_power(
                          nobs1=n_hi, ratio=n_no / n_hi, alpha=0.05, power=POWER,
                          alternative="two-sided"))[0])})

        m = T.melt(id_vars=["pid", "group"], var_name="feature", value_name="value")
        m.insert(0, "device", device)
        m["label"] = m["feature"].map(lambda f: TOTAL_LABEL if f == TOTAL
                                      else FEATURE_LABELS.get(f, f))
        long.append(m.dropna(subset=["value"]))

    data = pd.concat(long, ignore_index=True)
    data = data[["device", "pid", "group", "feature", "label", "value"]]
    data.to_csv(OUT / "null_evidence_data.csv", index=False)
    pd.DataFrame(power).to_csv(OUT / "null_evidence_power.csv", index=False)
    print(pd.DataFrame(power).to_string(index=False))


if __name__ == "__main__":
    main()
