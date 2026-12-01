"""
Shared settings and helpers: paths, thresholds, groups, features, statistics.

Input:  none (imported by the Python scripts)
Output: none
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind

# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
OUTPUT_DIR = REPO_ROOT / "outputs"
FEATURE_DIR = OUTPUT_DIR / "features"

DEVICES = ["mobile", "desktop"]
DEVICE_LABELS = {"mobile": "Mobile", "desktop": "Desktop"}

PHQ9_FILE = DATA_DIR / "phq9.csv"
PHQ9_TOTAL_COL = "phq_9"

# analytic sample
SOCIO_DEMO_FILE = DATA_DIR / "socio_demo.csv"

RAW_DIR = DATA_DIR / "raw"                 # raw data (not public)
CLEAN_DIR = DATA_DIR / "digital_traces"    



PRIMARY_MIN_RECORDS = 50          # records per participant-wave
PRIMARY_SURVEY_SHARE_MAX = 0.25   # survey-site share of time

THRESHOLD_VARIANTS = {
    "records25": (25, PRIMARY_SURVEY_SHARE_MAX),
    "records100": (100, PRIMARY_SURVEY_SHARE_MAX),
    "survey20": (PRIMARY_MIN_RECORDS, 0.20),
    "survey30": (PRIMARY_MIN_RECORDS, 0.30),
}

LENIENT_MIN_RECORDS = min([PRIMARY_MIN_RECORDS] + [v[0] for v in THRESHOLD_VARIANTS.values()])
LENIENT_SURVEY_SHARE_MAX = max([PRIMARY_SURVEY_SHARE_MAX] + [v[1] for v in THRESHOLD_VARIANTS.values()])


def sample_pids(socio_demo_file=SOCIO_DEMO_FILE):
    """Participant ids of the analytic sample."""
    return set(pd.read_csv(socio_demo_file, usecols=["pid"])["pid"])


def feature_file(device, features_dir=FEATURE_DIR):
    """Feature table (with controls)."""
    return Path(features_dir) / f"{device}_features.csv"




HIGH_CUTOFF = 10   # high: >= 10
NONE_LOWER = 0     # none: 0-5
NONE_UPPER = 5

ALPHA = 0.05       



LOG_FEATURES = [
    "cat_work_related_daily_active_hr",
    "cat_games_daily_active_hr",
    "cat_messaging_daily_active_hr",
    "cat_news_daily_active_hr",
    "cat_adult_daily_active_hr",
    "cat_social_media_daily_active_hr",
    "cat_entertainment_daily_active_hr",
    "cat_shopping_daily_active_hr",
    "avg_session_duration_hr",
    "avg_time_between_sessions_hr",
    "avg_daily_num_sessions",
]


ORIGINAL_SCALE_FEATURES = [
    "interdaily_stability",
    "night_ratio",
]

FEATURES = LOG_FEATURES + ORIGINAL_SCALE_FEATURES


FEATURE_LABELS = {
    "cat_work_related_daily_active_hr":  "Productivity (hr/day)",
    "cat_games_daily_active_hr":         "Gaming (hr/day)",
    "cat_messaging_daily_active_hr":     "Messaging (hr/day)",
    "cat_news_daily_active_hr":          "News (hr/day)",
    "cat_adult_daily_active_hr":         "Adult content (hr/day)",
    "cat_social_media_daily_active_hr":  "Social media (hr/day)",
    "cat_entertainment_daily_active_hr": "Entertainment (hr/day)",
    "cat_shopping_daily_active_hr":      "Shopping (hr/day)",
    "avg_session_duration_hr":           "Session duration (hr)",
    "avg_time_between_sessions_hr":      "Inter-session gap (hr)",
    "avg_daily_num_sessions":            "Daily sessions (n)",
    "interdaily_stability":              "Interdaily stability (0–1)",
    "night_ratio":                       "Nighttime ratio",
}

FEATURE_GROUPS = {f: "Category" for f in LOG_FEATURES[:8]}
FEATURE_GROUPS.update({f: "Session" for f in LOG_FEATURES[8:]})
FEATURE_GROUPS.update({f: "Circadian" for f in ORIGINAL_SCALE_FEATURES})



def as_numeric(s):
    return pd.to_numeric(s, errors="coerce").astype(float)


def log1p_transform(s):
    """log1p for non-negative behavioural variables."""
    s = as_numeric(s)
    if s.dropna().empty:
        return s
    minimum = s.min()
    if minimum < 0:
        # safeguard: shift to >= 0
        s = s - minimum
    return np.log1p(s)


def primary_transform(s, feature):
    """log1p (LOG_FEATURES) or original scale."""
    if feature in LOG_FEATURES:
        return log1p_transform(s)
    if feature in ORIGINAL_SCALE_FEATURES:
        return as_numeric(s)
    raise ValueError(f"Feature '{feature}' is not assigned to a preprocessing group.")


def hedges_g(x, y):
    """Hedges' g, x - y."""
    x = pd.Series(x).dropna().astype(float)
    y = pd.Series(y).dropna().astype(float)
    n1, n2 = len(x), len(y)
    if n1 < 2 or n2 < 2:
        return np.nan
    s1 = x.std(ddof=1)
    s2 = y.std(ddof=1)
    df = n1 + n2 - 2
    pooled_sd = np.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / df)
    if pooled_sd == 0 or np.isnan(pooled_sd):
        return np.nan
    d = (x.mean() - y.mean()) / pooled_sd
    J = 1 - (3 / (4 * df - 1))
    return d * J


def welch_test(x, y):
    """Welch t-test: t, p, df."""
    x = pd.Series(x).dropna().astype(float)
    y = pd.Series(y).dropna().astype(float)
    if len(x) < 2 or len(y) < 2:
        return np.nan, np.nan, np.nan
    res = ttest_ind(x, y, equal_var=False)
    return res.statistic, res.pvalue, res.df


def define_groups(phq9_file=PHQ9_FILE):
    """high_pids, none_pids (person-mean PHQ-9)."""
    scores = pd.read_csv(phq9_file)
    if PHQ9_TOTAL_COL not in scores.columns:
        raise ValueError(
            f"Column '{PHQ9_TOTAL_COL}' not found in {phq9_file}. "
            f"Available columns: {list(scores.columns)}"
        )
    scores = scores[scores["pid"].isin(sample_pids())]
    person_mean = scores.groupby("pid")[PHQ9_TOTAL_COL].mean()
    high_pids = person_mean.index[person_mean >= HIGH_CUTOFF].to_series()
    none_pids = person_mean.index[
        (person_mean >= NONE_LOWER) & (person_mean <= NONE_UPPER)
    ].to_series()
    return high_pids, none_pids


def prepare_participant_data(feat_raw, high_pids, none_pids):
    """Group members, features averaged over waves."""
    feat = feat_raw[
        feat_raw["pid"].isin(high_pids) | feat_raw["pid"].isin(none_pids)
    ].copy()
    feat["__group__"] = np.where(
        feat["pid"].isin(high_pids), "high",
        np.where(feat["pid"].isin(none_pids), "none", None),
    )
    available = [f for f in FEATURES if f in feat.columns]
    agg = {f: "mean" for f in available}
    agg["__group__"] = "first"
    df_pid = (
        feat.dropna(subset=["pid"])
        .groupby("pid")
        .agg(agg)
        .reset_index()
    )
    return df_pid, available




def fmt_p(p, label="P"):
    """P = 0.044 / P < 0.001"""
    if p is None or not np.isfinite(p):
        return f"{label} = NA"
    return f"{label} < 0.001" if p < 0.001 else f"{label} = {p:.3f}"


def fmt_ci(lo, hi, digits=3):
    return f"95% CI [{lo:.{digits}f}, {hi:.{digits}f}]"


def report_welch(t, df, p, g, lo, hi, p_fdr=None):
    """t(df) = t, P = p[, P_FDR = p], g = g, 95% CI [lo, hi]."""
    parts = [f"t({df:.1f}) = {t:.2f}", fmt_p(p)]
    if p_fdr is not None:
        parts.append(fmt_p(p_fdr, "P_FDR"))
    parts += [f"g = {g:.3f}", fmt_ci(lo, hi)]
    return ", ".join(parts)
