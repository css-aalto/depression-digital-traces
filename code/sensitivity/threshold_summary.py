"""
Threshold robustness: each threshold variant vs the primary analysis.

Input:  outputs/analysis/, outputs/features/sample_flow.csv, outputs/sensitivity/thresholds/<variant>/
Output: outputs/sensitivity/threshold_group_comparison.csv, threshold_lmm.csv, threshold_summary.csv
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DEVICES, FEATURE_DIR, FEATURES, OUTPUT_DIR, THRESHOLD_VARIANTS  

ANALYSIS = OUTPUT_DIR / "analysis"
VARIANT_ROOT = OUTPUT_DIR / "sensitivity" / "thresholds"
OUT = OUTPUT_DIR / "sensitivity"
LMM_P = 0.05


def load(variant):
    if variant == "primary":
        a_dir, f_dir = ANALYSIS, FEATURE_DIR
    else:
        a_dir, f_dir = VARIANT_ROOT / variant / "analysis", VARIANT_ROOT / variant / "features"
    gc = pd.concat([pd.read_csv(a_dir / f"{d}_group_comparison.csv").assign(device=d)
                    for d in DEVICES])
    lmm = pd.read_csv(a_dir / "lmm_coefficients.csv")
    lmm = lmm[lmm["term"].isin(FEATURES)]
    flow = pd.read_csv(f_dir / "sample_flow.csv")
    return gc, lmm, flow


def main():
    p_gc, p_lmm, _ = load("primary")
    gc_rows, lmm_rows, summary = [], [], []
    for variant, (min_rec, survey_max) in THRESHOLD_VARIANTS.items():
        gc, lmm, flow = load(variant)
        g = gc.merge(p_gc[["device", "feature", "hedges_g", "p_welch_fdr", "significant_(NHST)"]],
                     on=["device", "feature"], suffixes=("", "_primary"))
        g["g_diff"] = g["hedges_g"] - g["hedges_g_primary"]
        g["significance_changed"] = g["significant_(NHST)"] != g["significant_(NHST)_primary"]
        g.insert(0, "variant", variant)
        gc_rows.append(g)

        k = ["Dataset", "Outcome", "term"]
        m = lmm.merge(p_lmm[k + ["estimate", "p.value"]], on=k, suffixes=("", "_primary"))
        m["sig_changed"] = (m["p.value"] < LMM_P) != (m["p.value_primary"] < LMM_P)
        m.insert(0, "variant", variant)
        lmm_rows.append(m)

        for d in DEVICES:
            gd, md = g[g["device"] == d], m[m["Dataset"].str.lower() == d]
            fl = flow[flow["device"] == d].set_index("step")["value"]
            row = {"variant": variant, "min_records": min_rec, "survey_share_max": survey_max,
                   "device": d,
                   "participants": int(fl.get("participants_final", 0)),
                   "participant_waves": int(fl.get("participant_waves_final", 0)),
                   "n_high": int(gd["n_high"].max()), "n_none": int(gd["n_none"].max()),
                   "group_max_abs_g_diff": gd["g_diff"].abs().max(),
                   "group_sig_changes": int(gd["significance_changed"].sum()),
                   "group_sig_changed_features": "; ".join(gd.loc[gd["significance_changed"], "label"])}
            for oc, sub in md.groupby("Outcome"):
                row[f"lmm_{oc}_sig_changes"] = int(sub["sig_changed"].sum())
            summary.append(row)

    pd.concat(gc_rows).to_csv(OUT / "threshold_group_comparison.csv", index=False)
    pd.concat(lmm_rows).to_csv(OUT / "threshold_lmm.csv", index=False)
    s = pd.DataFrame(summary)
    s.to_csv(OUT / "threshold_summary.csv", index=False)
    print(s[["variant", "device", "participants", "group_max_abs_g_diff",
             "group_sig_changes"]].to_string(index=False))


if __name__ == "__main__":
    main()
