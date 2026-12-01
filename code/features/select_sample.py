"""
Analytic sample: data-quality thresholds -> selected participant-waves, sample flow.

Input:  outputs/features/<device>_features_all.csv, data/digital_traces/<device>_survey_share.csv,
        data/digital_traces/<device>_cleaning_log.csv, data/phq9.csv
Output: outputs/features/<device>_features_raw.csv, sample_flow.csv, records_per_wave.csv
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (  
    CLEAN_DIR, DEVICES, FEATURE_DIR, LENIENT_MIN_RECORDS, LENIENT_SURVEY_SHARE_MAX,
    PHQ9_FILE, PRIMARY_MIN_RECORDS, PRIMARY_SURVEY_SHARE_MAX,
)


def main():
    p = argparse.ArgumentParser(description="Select participant-waves by data-quality thresholds")
    p.add_argument("--min-records", type=int, default=PRIMARY_MIN_RECORDS)
    p.add_argument("--survey-share-max", type=float, default=PRIMARY_SURVEY_SHARE_MAX)
    p.add_argument("--clean-dir", type=Path, default=CLEAN_DIR)
    p.add_argument("--features-all-dir", type=Path, default=FEATURE_DIR)
    p.add_argument("--out-dir", type=Path, default=FEATURE_DIR)
    a = p.parse_args()
    if a.min_records < LENIENT_MIN_RECORDS or a.survey_share_max > LENIENT_SURVEY_SHARE_MAX:
        raise ValueError(
            f"Thresholds are less strict than the clean data (>= {LENIENT_MIN_RECORDS} records, "
            f"survey share <= {LENIENT_SURVEY_SHARE_MAX}); rebuild the clean data first.")
    a.out_dir.mkdir(parents=True, exist_ok=True)

    phq_pids = set(pd.read_csv(PHQ9_FILE, usecols=["pid"])["pid"])
    flow, per_wave, final_pids = [], [], {}

    def add(device, step, value):
        flow.append({"device": device, "step": step, "value": int(value)})

    for device in DEVICES:
        feat = pd.read_csv(a.features_all_dir / f"{device}_features_all.csv")
        share = pd.read_csv(a.clean_dir / f"{device}_survey_share.csv")
        clog = pd.read_csv(a.clean_dir / f"{device}_cleaning_log.csv")

        # consistency check
        kept_lenient = clog.loc[clog["kept_lenient"], ["pid", "wave"]]
        chk = kept_lenient.merge(feat[["pid", "wave"]], how="outer", indicator=True)
        if (chk["_merge"] != "both").any():
            raise ValueError(f"{device}: feature table and cleaning log disagree "
                             f"({(chk['_merge'] != 'both').sum()} participant-waves)")

        share_phq = share[share["pid"].isin(phq_pids)]
        heavy = set(share_phq.loc[share_phq["survey_share"] > a.survey_share_max, "pid"])
        add(device, "phq_participants_with_traces", share_phq["pid"].nunique())
        add(device, "heavy_survey_users_excluded", len(heavy))

        cl = clog[~clog["pid"].isin(heavy)]
        add(device, "participant_waves_in_windows", len(cl))
        add(device, "participants_in_windows", cl["pid"].nunique())
        below = cl["n_records"] < a.min_records
        add(device, f"participant_waves_below_{a.min_records}_records", below.sum())
        kept = cl[~below]
        add(device, "participant_waves_final", len(kept))
        add(device, "participants_final", kept["pid"].nunique())
        add(device, "records_final", kept["n_records"].sum())
        add(device, "records_idle_removed_before_min_records", cl["n_idle_removed"].sum())
        add(device, "records_capped_4h_before_min_records", cl["n_capped_4h"].sum())
        add(device, "records_idle_removed_final", kept["n_idle_removed"].sum())
        add(device, "records_capped_4h_final", kept["n_capped_4h"].sum())
        final_pids[device] = set(kept["pid"])

        rpw = kept.groupby("wave").agg(records=("n_records", "sum"),
                                       participants=("pid", "nunique")).reset_index()
        rpw.insert(0, "device", device)
        per_wave.append(rpw)

        sel = feat.merge(kept[["pid", "wave"]], on=["pid", "wave"], how="inner")
        sel.to_csv(a.out_dir / f"{device}_features_raw.csv", index=False)
        print(f"{device}: {sel['pid'].nunique():,} participants, {len(sel):,} participant-waves")

    union = set().union(*final_pids.values())
    both = set.intersection(*final_pids.values())
    add("overall", "participants_final_any_device", len(union))
    add("overall", "participants_final_both_devices", len(both))
    pd.DataFrame(flow).to_csv(a.out_dir / "sample_flow.csv", index=False)
    pd.concat(per_wave).to_csv(a.out_dir / "records_per_wave.csv", index=False)
    print(f"any device: {len(union):,}, both: {len(both):,}")


if __name__ == "__main__":
    main()
