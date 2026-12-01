"""
Restrict features to the analytic sample and merge recoded controls.

Input:  data/socio_demo.csv, outputs/features/<device>_features_raw.csv
Output: outputs/features/<device>_features.csv
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DEVICES, FEATURE_DIR, SOCIO_DEMO_FILE, feature_file 

CONTROL_COLS = ["gender", "age_group", "income_group", "DMEQ_group"]

AGE_MAP = {0: "age0", 1: "age1", 2: "age2"}
INCOME_MAP = {0: "income0", 1: "income1"}
DMEQ_MAP = {
    "neutral": "DMEQ0",
    "def_morning": "DMEQ1", "mod_morning": "DMEQ1",
    "mod_evening": "DMEQ2", "def_evening": "DMEQ2",
}


def recode_controls(src):
    if src["pid"].duplicated().any():
        raise ValueError(f"{src['pid'].duplicated().sum()} duplicated pid(s) in {SOCIO_DEMO_FILE.name}")
    if not src["gender"].isin([0, 1]).all():
        raise ValueError("socio_demo.csv must only contain gender 0/1 (see README, 'Sample')")
    ctrl = pd.DataFrame({
        "pid": src["pid"],
        "gender": src["gender"],
        "age_group": src["age_category"].map(AGE_MAP),
        "income_group": src["income"].map(INCOME_MAP),
        "DMEQ_group": src["dmeq_type"].map(DMEQ_MAP),
    })
    return ctrl


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--controls", type=Path, default=SOCIO_DEMO_FILE)
    parser.add_argument("--features-dir", type=Path, default=FEATURE_DIR,
                        help="folder with <device>_features_raw.csv; output goes there too")
    args = parser.parse_args()

    ctrl = recode_controls(pd.read_csv(args.controls))

    for device in DEVICES:
        feat = pd.read_csv(args.features_dir / f"{device}_features_raw.csv")
        feat = feat.drop(columns=[c for c in CONTROL_COLS if c in feat.columns])
        merged = feat.merge(ctrl, on="pid", how="inner")
        other = [c for c in merged.columns if c not in ["pid", "wave"] + CONTROL_COLS]
        merged = merged[["pid", "wave"] + CONTROL_COLS + other]
        out = feature_file(device, args.features_dir)
        merged.to_csv(out, index=False)


if __name__ == "__main__":
    main()
