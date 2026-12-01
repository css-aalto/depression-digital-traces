#!/usr/bin/env bash
# Full pipeline: data/ -> outputs/
#
# Usage: bash run_all.sh
#   optional parts, in this order: prepare (Python), models (R), results (Python + R)
#   interpreters: PYTHON=python3, RSCRIPT=Rscript (environment variables)
set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-python3}"
RSCRIPT="${RSCRIPT:-Rscript}"
PART="${1:-all}"
VARIANTS=outputs/sensitivity/thresholds

stage() { echo "== $*"; }

prepare() {
    if [ ! -d data/digital_traces/mobile ] || [ ! -d data/digital_traces/desktop ]; then
        echo "No data in data/digital_traces. Download the dataset (see README, Data) into data/." >&2
        exit 1
    fi
    stage "features"
    "$PYTHON" code/features/extract_features.py
    stage "sample"
    "$PYTHON" code/features/select_sample.py
    "$PYTHON" code/features/merge_controls.py
    # threshold variants: name, min records, max survey share (code/common.py)
    "$PYTHON" -c "import sys; sys.path.insert(0, 'code'); from common import THRESHOLD_VARIANTS as V; [print(k, *v) for k, v in V.items()]" |
    while read -r name min_rec survey_max; do
        stage "sample, $name"
        "$PYTHON" code/features/select_sample.py --min-records "$min_rec" \
            --survey-share-max "$survey_max" --out-dir "$VARIANTS/$name/features"
        "$PYTHON" code/features/merge_controls.py --features-dir "$VARIANTS/$name/features"
    done
}

variants() {
    for d in "$VARIANTS"/*/features; do
        [ -d "$d" ] && basename "$(dirname "$d")"
    done
}

models() {
    stage "PHQ-9 descriptives"
    "$RSCRIPT" code/analysis/phq9_descriptives.R
    stage "LMMs"
    "$RSCRIPT" code/analysis/lmm.R
    stage "item-level GLMMs"
    "$RSCRIPT" code/analysis/glmm_items.R
    for name in $(variants); do
        stage "LMMs, $name"
        "$RSCRIPT" code/analysis/lmm.R --features-dir="$VARIANTS/$name/features" \
            --out-dir="$VARIANTS/$name/analysis"
    done
}

results() {
    stage "group comparison"
    "$PYTHON" code/analysis/group_comparison.py
    stage "total daily use"
    "$PYTHON" code/analysis/total_time.py
    stage "sensitivity"
    "$PYTHON" code/sensitivity/group_comparison_sensitivity.py
    stage "Bayes factors, minimum detectable effects"
    "$PYTHON" code/sensitivity/null_evidence.py
    "$RSCRIPT" code/sensitivity/null_evidence_bf.R
    for name in $(variants); do
        stage "group comparison, $name"
        "$PYTHON" code/analysis/group_comparison.py \
            --features-dir "$VARIANTS/$name/features" --out-dir "$VARIANTS/$name/analysis"
    done
    stage "threshold summary"
    "$PYTHON" code/sensitivity/threshold_summary.py
    stage "figure"
    "$PYTHON" code/figures/fig_group_comparison_forest.py
}

case "$PART" in
    all)     prepare; models; results ;;
    prepare) prepare ;;
    models)  models ;;
    results) results ;;
    *) echo "Unknown part '$PART' (use: all | prepare | models | results)" >&2; exit 1 ;;
esac
