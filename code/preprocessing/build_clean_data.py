"""
Preprocessing: raw data -> digital trace data in two-week windows, per device (raw data not public).

Input:  data/raw/<device> parquet files, data/phq9.csv (with start_date)
Output: data/digital_traces/ (<device>/<device>_wave_<N>.csv,
        <device>_survey_share.csv, <device>_cleaning_log.csv, preprocessing_summary.csv)
"""

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (  # noqa: E402
    CLEAN_DIR, LENIENT_MIN_RECORDS, LENIENT_SURVEY_SHARE_MAX, PHQ9_FILE, RAW_DIR,
)

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

WINDOW_DAYS = 14                 # days before each survey
MAX_DURATION_SEC = 4 * 3600      # 4-h cap
SURVEY_CATEGORY = "survey"       # survey sites/apps
WAVES = list(range(1, 7))

DEVICES = {
    "mobile": {
        "raw_file": "mobile_data_final_16_01_v2.parquet",
        "duration_col": "duration",
    },
    "desktop": {
        "raw_file": "desktop_all_final_15_01_v2.parquet",
        "duration_col": "active_seconds",
    },
}


COMPUTED = ["End_Time", "Next_Start_Time", "End_Time_new"]


KEEP_COLUMNS = ["pid", "used_at", "category", "domain", "sub_domain", "app_n", "app_id"]


# Idle-artifact rules (records > 4 h)

MOBILE_IDLE_KEYWORDS = ["system", "settings", "launcher", "file", "audio",
                        "music", "background", "podcast"]
DESKTOP_IDLE_KEYWORDS_DOM = ["chrome-extension://", "about:blank", "newtab",
                             "chrome://", "file://"]
FLIGHT_KEYWORDS = ["flight", "radar", "adsbexchange"]


def _s(row, col):
    return str(row.get(col, "")).lower()


def is_idle_mobile(row):
    cat, app, dom = _s(row, "category"), _s(row, "app_n"), _s(row, "domain")
    if "google" in dom:                                   # Google page
        return True
    if any(k in cat for k in MOBILE_IDLE_KEYWORDS):       # system / tools / audio
        return True
    if any(k in app for k in MOBILE_IDLE_KEYWORDS):
        return True
    if any(k in dom for k in FLIGHT_KEYWORDS):            # flight-radar dashboards
        return True
    return False                                          # games count as use


def is_idle_desktop(row):
    dom = _s(row, "domain")
    if any(k in dom for k in DESKTOP_IDLE_KEYWORDS_DOM):  # browser-internal / blank
        return True
    if "google" in dom:
        return True
    if any(k in dom for k in FLIGHT_KEYWORDS):
        return True
    return False


IDLE_RULES = {"mobile": is_idle_mobile, "desktop": is_idle_desktop}



def parse_time(s, name):
    if pd.api.types.is_datetime64_any_dtype(s):
        out = s
    else:
        out = pd.to_datetime(s, errors="coerce", format="mixed")
    if getattr(out.dt, "tz", None) is not None:
        raise ValueError(
            f"{name} is timezone-aware ({out.dt.tz}); phq9.csv start_date is naive local "
            "time. Decide the conversion explicitly before running.")
    return out


def load_raw(path, duration_col, log):
    available = pq.read_schema(path).names
    wanted = KEEP_COLUMNS + [duration_col, f"{duration_col}_old"] + COMPUTED
    missing = [c for c in ["pid", "used_at", "category", duration_col] if c not in available]
    if missing:
        raise ValueError(f"{path.name}: required column(s) missing: {missing}")
    df = pd.read_parquet(path, columns=[c for c in wanted if c in available])
    log("raw_rows", len(df))
    log("raw_pids", df["pid"].nunique())

    # original duration: <col>_old if present
    orig_col = f"{duration_col}_old" if f"{duration_col}_old" in df.columns else duration_col
    df["_orig"] = pd.to_numeric(df[orig_col], errors="coerce")
    if orig_col != duration_col:
        df["_raw_corrected"] = pd.to_numeric(df[duration_col], errors="coerce")
    df["used_at"] = parse_time(df["used_at"], "used_at")
    for c in COMPUTED:
        if c in df.columns:
            df[f"_raw_{c}"] = parse_time(df[c], c)

    return df, orig_col


def drop_missing(df, log):
    bad = df["pid"].isna() | df["used_at"].isna() | df["_orig"].isna()
    log("dropped_missing_pid_time_duration", int(bad.sum()))
    df = df[~bad].copy()
    df["pid"] = df["pid"].astype("int64")
    log("negative_original_duration", int((df["_orig"] < 0).sum()))
    return df


def overlap_correct(df, log):
    # ties: shorter record first
    df = df.sort_values(["pid", "used_at", "_orig"], kind="stable").reset_index(drop=True)
    df["End_Time"] = df["used_at"] + pd.to_timedelta(df["_orig"], unit="s")
    df["Next_Start_Time"] = df.groupby("pid")["used_at"].shift(-1)
    gap = (df["Next_Start_Time"] - df["used_at"]).dt.total_seconds()
    df["_dur"] = np.where(gap.notna(), np.minimum(df["_orig"], gap), df["_orig"])
    df["End_Time_new"] = df["used_at"] + pd.to_timedelta(df["_dur"], unit="s")
    log("records_truncated_by_overlap", int((df["_dur"] < df["_orig"]).sum()))
    log("duplicate_pid_used_at", int(df.duplicated(["pid", "used_at"]).sum()))

    # agreement with raw columns
    if "_raw_corrected" in df.columns:
        log("agree_raw_corrected_duration",
            float((np.abs(df["_raw_corrected"] - df["_dur"]) <= 1).mean()))
    for c in COMPUTED:
        if f"_raw_{c}" in df.columns:
            diff = (df[f"_raw_{c}"] - df[c]).dt.total_seconds().abs()
            log(f"agree_raw_{c}", float(((diff <= 1) | (df[f"_raw_{c}"].isna() & df[c].isna())).mean()))
    return df


def drop_nonpositive(df, log):
    keep = df["_dur"] > 0
    log("dropped_nonpositive_duration", int((~keep).sum()))
    return df[keep].copy()


def survey_share(df, category_col="category"):
    """Survey share, original durations, whole period."""
    d = df[df["pid"].notna()]
    dur = d["_orig"].fillna(0).clip(lower=0)
    is_survey = d[category_col].astype(str).str.lower() == SURVEY_CATEGORY
    g = pd.DataFrame({
        "pid": d["pid"].astype("int64"),
        "total_sec": dur,
        "survey_sec": dur.where(is_survey, 0.0),
        "n_records": 1,
    }).groupby("pid").sum().reset_index()
    g["survey_share"] = g["survey_sec"] / g["total_sec"]
    span = d.assign(pid=d["pid"].astype("int64")).groupby("pid")["used_at"].agg(["min", "max"])
    g = g.merge(span.rename(columns={"min": "first_record", "max": "last_record"}),
                left_on="pid", right_index=True, how="left")
    return g


def windows(df, phq, log):
    parts = []
    for w, pw in phq.groupby("wave"):            # per wave (memory)
        mw = df.merge(pw, on="pid", how="inner")
        lo = mw["start_date"] - pd.Timedelta(days=WINDOW_DAYS)
        parts.append(mw[(mw["used_at"] >= lo) & (mw["used_at"] < mw["start_date"])])
    m = pd.concat(parts, ignore_index=True)
    log("pids_with_window_records", m["pid"].nunique())
    log("participant_waves_with_window_records", int(m.groupby(["pid", "wave"]).ngroups))
    log("records_in_windows", len(m))
    log("records_in_two_windows", int(m.duplicated(["pid", "used_at"]).sum()))
    return m.drop(columns=["start_date"])


def cap_and_remove_idle(m, idle_rule, log):
    long_mask = m["_dur"] > MAX_DURATION_SEC
    idle = pd.Series(False, index=m.index)
    if long_mask.any():
        idle.loc[long_mask] = m.loc[long_mask].apply(idle_rule, axis=1).astype(bool)
    cap = long_mask & ~idle
    log("records_over_4h", int(long_mask.sum()))
    log("records_idle_removed", int(idle.sum()))
    log("records_capped_4h", int(cap.sum()))
    m["_idle"] = idle
    m["capped_4h"] = cap
    m.loc[cap, "_dur"] = float(MAX_DURATION_SEC)
    m.loc[cap, "End_Time_new"] = m.loc[cap, "used_at"] + pd.Timedelta(seconds=MAX_DURATION_SEC)
    return m


def process_device(device, cfg, phq, out_dir, summary):
    def log(step, value):
        if isinstance(value, (int, np.integer)):
            value = int(value)
        summary.append({"device": device, "step": step, "value": value})

    df, orig_col = load_raw(RAW_DIR / cfg["raw_file"], cfg["duration_col"], log)

    share = survey_share(df)
    share.to_csv(out_dir / f"{device}_survey_share.csv", index=False)
    heavy = set(share.loc[share["survey_share"] > LENIENT_SURVEY_SHARE_MAX, "pid"])
    log(f"pids_survey_share_above_{LENIENT_SURVEY_SHARE_MAX}", len(heavy))
    df = df[~df["pid"].isin(heavy)]

    df = drop_missing(df, log)
    df = overlap_correct(df, log)
    df = drop_nonpositive(df, log)

    m = windows(df, phq, log)
    del df
    m = cap_and_remove_idle(m, IDLE_RULES[device], log)

    # participant-wave log
    grp = m.groupby(["pid", "wave"])
    clog = pd.DataFrame({
        "n_window_records": grp.size(),
        "n_idle_removed": grp["_idle"].sum(),
        "n_capped_4h": grp["capped_4h"].sum(),
    }).reset_index()
    m = m[~m["_idle"]]
    clog = clog.merge(m.groupby(["pid", "wave"]).size().rename("n_records").reset_index(),
                      on=["pid", "wave"], how="left").fillna({"n_records": 0})
    clog["n_records"] = clog["n_records"].astype(int)
    clog["kept_lenient"] = clog["n_records"] >= LENIENT_MIN_RECORDS
    clog = clog.merge(share[["pid", "survey_share"]], on="pid", how="left")
    clog.to_csv(out_dir / f"{device}_cleaning_log.csv", index=False)
    log(f"participant_waves_below_{LENIENT_MIN_RECORDS}_records", int((~clog["kept_lenient"]).sum()))

    keep = clog.loc[clog["kept_lenient"], ["pid", "wave"]]
    m = m.merge(keep, on=["pid", "wave"], how="inner")

    # output columns
    dc = cfg["duration_col"]
    m[f"{dc}_old"] = m["_orig"]
    m[dc] = m["_dur"]
    drop = [c for c in m.columns if c.startswith("_")]
    if orig_col != dc and orig_col != f"{dc}_old":
        drop.append(orig_col)
    m = m.drop(columns=drop)
    first = ["pid", "wave", "used_at", f"{dc}_old", dc, "End_Time", "Next_Start_Time",
             "End_Time_new", "category"]
    m = m[[c for c in first if c in m.columns] + [c for c in m.columns if c not in first]]

    dev_dir = out_dir / device
    dev_dir.mkdir(parents=True, exist_ok=True)
    for w in WAVES:
        mw = m[m["wave"] == w].sort_values(["pid", "used_at"], kind="stable")
        mw.to_csv(dev_dir / f"{device}_wave_{w}.csv", index=False)
        log(f"wave{w}_records", len(mw))
        log(f"wave{w}_pids", mw["pid"].nunique())


def main():
    parser = argparse.ArgumentParser(description="Raw web traces -> clean 2-week windows")
    parser.add_argument("--devices", nargs="+", default=list(DEVICES), choices=list(DEVICES))
    parser.add_argument("--out-dir", type=Path, default=CLEAN_DIR)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    phq = pd.read_csv(PHQ9_FILE, usecols=["pid", "wave", "start_date"])
    phq["start_date"] = parse_time(phq["start_date"], "start_date")
    if phq["start_date"].isna().any():
        raise ValueError("unparseable start_date in phq9.csv")

    summary = []
    for device in args.devices:
        process_device(device, DEVICES[device], phq, args.out_dir, summary)
    pd.DataFrame(summary).to_csv(args.out_dir / "preprocessing_summary.csv", index=False)


if __name__ == "__main__":
    main()
