"""
Features per participant and wave (13 analysed + total daily use), per device.

Input:  data/digital_traces/<device>/<device>_wave_<N>.csv
Output: outputs/features/<device>_features_all.csv
"""

import argparse
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "outputs" / "features"

sys.path.insert(0, str(REPO_ROOT / "code"))
from common import CLEAN_DIR, LENIENT_MIN_RECORDS  

DATASETS = {
    "mobile": {
        "subdir":       "mobile",
        "file_pattern": "mobile_wave_{w}.csv",
        "duration_col": "duration",
    },
    "desktop": {
        "subdir":       "desktop",
        "file_pattern": "desktop_wave_{w}.csv",
        "duration_col": "active_seconds",
    },
}

WAVES = list(range(1, 7))

SESSION_GAP_MIN  = 30   
MIN_RECORDS      = LENIENT_MIN_RECORDS   

SELECTED_CATEGORIES = [
    "work_related", "games", "messaging", "news",
    "adult", "social_media", "entertainment", "shopping",
]




def load_wave(folder, file_pattern, wave, duration_col):
    fpath = os.path.join(folder, file_pattern.format(w=wave))
    if not os.path.exists(fpath):
        print(f"missing: {fpath}")
        return None

    df = pd.read_csv(fpath, low_memory=False)
    if df.empty:
        print(f"no records: {fpath}")
        return None
    df["used_at"] = pd.to_datetime(df["used_at"], errors="coerce")
    df = df.dropna(subset=["used_at"])

    # duration
    if duration_col in df.columns:
        df["_duration"] = pd.to_numeric(df[duration_col], errors="coerce").fillna(0).clip(lower=0)
    else:
        print(f"warning: no '{duration_col}' column, durations set to 0")
        df["_duration"] = 0.0

    # end time
    if "End_Time_new" in df.columns:
        df["_end_time"] = pd.to_datetime(df["End_Time_new"], errors="coerce")
    elif "End_Time" in df.columns:
        df["_end_time"] = pd.to_datetime(df["End_Time"], errors="coerce")
    else:
        # fallback: start + duration
        df["_end_time"] = df["used_at"] + pd.to_timedelta(df["_duration"], unit="s")

    # time fields
    df["_hour"]    = df["used_at"].dt.hour
    df["_date"]    = df["used_at"].dt.date

    # category
    if "category" in df.columns:
        df["_category"] = df["category"].fillna("_unknown_")
    else:
        df["_category"] = "_unknown_"

    df["pid"]  = df["pid"].astype(int)
    df["wave"] = wave

    # minimum records
    rec_counts = df.groupby("pid").size()
    valid_pids = rec_counts[rec_counts >= MIN_RECORDS].index
    df = df[df["pid"].isin(valid_pids)]

    return df



# Volume features
def compute_volume_features(df):
    """Total and category time per pid."""

    active_days = (
        df.groupby("pid")["_date"].nunique()
          .reset_index(name="active_days")
    )

    totals = (
        df.groupby("pid")["_duration"].sum().rename("total_sec")
          .reset_index()
          .merge(active_days, on="pid", how="left")
    )
    # hours per active day
    totals["total_time_daily_hr"] = (
        totals["total_sec"] / totals["active_days"] / 3600.0
    )

    # per category
    df_cat = df[df["_category"].isin(SELECTED_CATEGORIES)].copy()
    cat_sum = (
        df_cat.groupby(["pid", "_category"])["_duration"]
              .sum()
              .rename("cat_sec")
              .reset_index()
              .merge(active_days, on="pid", how="left")
    )
    cat_sum["avg_daily_hr"] = cat_sum["cat_sec"] / cat_sum["active_days"] / 3600.0
    cat_sum["col_name"] = "cat_" + cat_sum["_category"] + "_daily_active_hr"

    cat_wide = (
        cat_sum.pivot(index="pid", columns="col_name", values="avg_daily_hr")
               .fillna(0.0)
               .reset_index()
    )

   
    for cat in SELECTED_CATEGORIES:
        col = f"cat_{cat}_daily_active_hr"
        if col not in cat_wide.columns:
            cat_wide[col] = 0.0

    vol = totals[["pid", "active_days",
                  "total_time_daily_hr"]].merge(cat_wide, on="pid", how="left")

    return vol



def build_sessions(df):
    """Session ids (30-min gap); session-level table."""
    df = df.sort_values(["pid", "wave", "used_at"]).copy()

    # gap: end -> next start
    df["_next_start"] = df.groupby(["pid", "wave"])["used_at"].shift(-1)
    df["_gap_min"] = (
        (df["_next_start"] - df["_end_time"]).dt.total_seconds() / 60.0
    )

    # break after record
    df["_break_after"] = df["_gap_min"] >= SESSION_GAP_MIN

    # new session
    df["_new_start"] = (
        df.groupby(["pid", "wave"])["_break_after"]
          .shift(1)
          .fillna(True)          # first record
          .astype(bool)
    )
    df["session_id"] = df.groupby(["pid", "wave"])["_new_start"].cumsum()

    # session level
    sessions = (
        df.groupby(["pid", "wave", "session_id"])
          .agg(
              session_start=("used_at",     "min"),
              session_end  =("_end_time",   "max"),
          )
          .reset_index()
    )

    # duration (min)
    sessions["_sess_dur_min"] = (
        (sessions["session_end"] - sessions["session_start"])
        .dt.total_seconds() / 60.0
    )

    return sessions



# Session features

def compute_session_features(sessions):
    """Three session features per pid-wave."""
    sessions["_date"] = sessions["session_start"].dt.date
    sessions = sessions.sort_values(["pid", "wave", "_date", "session_start"])

    # avg_session_duration_hr
    avg_dur = (
        sessions.groupby(["pid", "wave"])["_sess_dur_min"]
                .mean()
                .reset_index(name="avg_session_duration_hr")
    )
    avg_dur["avg_session_duration_hr"] = avg_dur["avg_session_duration_hr"] / 60.0

    # avg_time_between_sessions: end -> next start, same day
    sessions["_prev_end"] = (
        sessions.groupby(["pid", "wave", "_date"])["session_end"]
                .shift(1)
    )
    sessions["_gap_min"] = (
        (sessions["session_start"] - sessions["_prev_end"])
        .dt.total_seconds() / 60.0
    )
    avg_gap = (
        sessions.dropna(subset=["_gap_min"])
                .groupby(["pid", "wave"])["_gap_min"]
                .mean()
                .reset_index(name="avg_time_between_sessions_hr")
    )
    avg_gap["avg_time_between_sessions_hr"] = (
        avg_gap["avg_time_between_sessions_hr"] / 60.0
    )

    # avg_daily_num_sessions
    daily_counts = (
        sessions.groupby(["pid", "wave", "_date"])["session_id"]
                .nunique()
                .reset_index(name="n_sessions")
    )
    avg_daily = (
        daily_counts.groupby(["pid", "wave"])["n_sessions"]
                    .mean()
                    .reset_index(name="avg_daily_num_sessions")
    )

    sess_feat = (
        avg_dur
        .merge(avg_gap,   on=["pid", "wave"], how="left")
        .merge(avg_daily, on=["pid", "wave"], how="left")
    )

    return sess_feat



# Circadian features

def compute_circadian_features(df):
    """night_ratio, interdaily_stability; behavioural day 06:00-05:59."""
    df = df.copy()

    # behavioural date (06:00-05:59)
    dates_ts = pd.to_datetime(df["_date"].astype(str))
    df["_behav_date"] = np.where(
        df["_hour"] >= 6,
        df["_date"],
        (dates_ts - pd.Timedelta(days=1)).dt.date
    )

   
    bday_hr = (
        df.groupby(["pid", "_behav_date", "_hour"])["_duration"]
          .sum()
          .reset_index(name="dur_sum")
    )

    
    bday_hr["_bhour"] = (bday_hr["_hour"] - 6) % 24

    
    all_pids   = df["pid"].unique()
    all_bhours = np.arange(24)
    full_idx   = pd.MultiIndex.from_product(
        [all_pids, all_bhours], names=["pid", "_bhour"]
    )
    pid_hour = (
        bday_hr.groupby(["pid", "_bhour"])["dur_sum"]
               .mean()
               .reindex(full_idx, fill_value=0.0)
               .reset_index(name="mean_dur")
    )

    # night: 00:00-05:59
    NIGHT_BHOURS   = list(range(18, 24))

    results = []
    for pid, grp in pid_hour.groupby("pid"):
        grp   = grp.sort_values("_bhour")
        bh    = grp["_bhour"].values
        v     = grp["mean_dur"].values
        total = v.sum()

        # night_ratio
        night_act   = v[np.isin(bh, NIGHT_BHOURS)].sum()
        night_ratio = float(night_act / total) if total > 0 else 0.0

        results.append({"pid": pid, "night_ratio": night_ratio})

    circ = pd.DataFrame(results)

    
    is_results = []
    for pid, grp in bday_hr.groupby("pid"):
        days = grp["_behav_date"].unique()
        p    = 24

        
        full_idx = pd.MultiIndex.from_product(
            [days, np.arange(p)], names=["_behav_date", "_bhour"]
        )
        day_hr_ser = (
            grp.groupby(["_behav_date", "_bhour"])["dur_sum"]
               .sum()
               .reindex(full_idx, fill_value=0.0)
        )

        x     = day_hr_ser.values          
        n     = len(x)
        x_bar = x.mean()

        if n < p or x.var() == 0:
            is_results.append({"pid": pid, "interdaily_stability": np.nan})
            continue

        # mean per hour
        xh_bar = day_hr_ser.groupby(level="_bhour").mean().values

        numerator   = n * float(np.sum((xh_bar - x_bar) ** 2))
        denominator = p * float(np.sum((x      - x_bar) ** 2))

        IS = numerator / denominator if denominator > 0 else np.nan
        is_results.append({"pid": pid, "interdaily_stability": IS})

    is_df = pd.DataFrame(is_results)
    circ  = circ.merge(is_df, on="pid", how="left")

    return circ



def process_dataset(name, cfg):
    all_waves = []

    for w in WAVES:
        df = load_wave(
            folder       = cfg["folder"],
            file_pattern = cfg["file_pattern"],
            wave         = w,
            duration_col = cfg["duration_col"],
        )
        if df is None:
            continue

        vol = compute_volume_features(df)
        sessions  = build_sessions(df)
        sess_feat = compute_session_features(sessions)
        circ = compute_circadian_features(df)

        wave_feat = (
            vol
            .merge(sess_feat, on="pid", how="left")
            .merge(circ,      on="pid", how="left")
        )
        wave_feat["wave"] = w
        n_rec = df.groupby("pid").size().rename("n_records").reset_index()
        wave_feat = wave_feat.merge(n_rec, on="pid", how="left")
        all_waves.append(wave_feat)

    if not all_waves:
        print(f"{name}: no data")
        return None

    out = pd.concat(all_waves, ignore_index=True)

    
    cat_cols  = sorted([c for c in out.columns if c.startswith("cat_")])
    circ_cols = ["night_ratio", "interdaily_stability"]
    sess_cols = ["avg_session_duration_hr",
                 "avg_time_between_sessions_hr",
                 "avg_daily_num_sessions"]
    vol_cols  = ["active_days", "total_time_daily_hr"] + cat_cols

    ordered_cols = (["pid", "wave", "n_records"] + vol_cols + sess_cols + circ_cols)
    ordered_cols = [c for c in ordered_cols if c in out.columns]
    out = out[ordered_cols]

    outpath = os.path.join(OUT_DIR, f"{name}_features_all.csv")
    out.to_csv(outpath, index=False)

    return out


def main():
    parser = argparse.ArgumentParser(description="Participant-wave features")
    parser.add_argument("--clean-dir", type=Path, default=CLEAN_DIR)
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, cfg in DATASETS.items():
        cfg = dict(cfg, folder=args.clean_dir / cfg["subdir"])
        process_dataset(name, cfg)


if __name__ == "__main__":
    main()
