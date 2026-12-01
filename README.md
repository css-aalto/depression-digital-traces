# Digital behaviour and depression: mobile and desktop

Longitudinal study of six waves. Each wave pairs a PHQ-9 survey
with two weeks of passively logged mobile and desktop web use. We test
whether digital behaviour features differ between participants with high and
minimal depressive symptoms (with Bayes factors for absent differences),
and whether they are associated with depression severity (PHQ-9 total
score) in linear mixed models at the population level. Item-level logistic mixed models show which PHQ-9 symptoms each behaviour
is associated with.

## Repository structure

```
run_all.sh                 one-command pipeline 
README.md
requirements.txt           Python packages
requirements.R             installs the R packages
code/
  common.py                shared paths, thresholds, cut-offs, feature list, labels, statistics
  preprocessing/
    build_clean_data.py    raw data -> digital trace data in two-week windows
  features/
    extract_features.py    digital trace records -> participant-wave features (all participant-waves)
    select_sample.py       data-quality thresholds -> analytic sample; records per wave
    merge_controls.py      merge recoded controls
  analysis/
    group_comparison.py    high vs no depression 
    total_time.py          total daily use, high vs no depression
    phq9_descriptives.R    PHQ-9 total score: N, mean, SD, ICC1
    lmm.R                  LMMs: features -> PHQ-9 total score (population level)
    glmm_items.R           item-level logistic GLMMs: features -> each PHQ-9 symptom (population level)
  sensitivity/
    group_comparison_sensitivity.py  preprocessing x test robustness of the group comparison
    threshold_summary.py   robustness to the data-quality thresholds
    null_evidence.py       data for the Bayes factors, minimum detectable effects
    null_evidence_bf.R     Bayes factors 
  figures/
    _plot_style.py         sizes, fonts, colours, display labels
    fig_group_comparison_forest.py  group comparison forest plot
data/                      input data from Zenodo 
outputs/                   everything generated
  features/  analysis/  sensitivity/  figures/
```

## Data

The data are archived on Zenodo with restricted access: **https://doi.org/10.5281/zenodo.24504361**.
Access can be requested on the Zenodo record. Put the files into `data/`
(unzip `digital_traces.zip` there):

```
data/
  phq9.csv
  socio_demo.csv
  digital_traces/
    mobile/mobile_wave_<N>.csv      N = 1..6
    desktop/desktop_wave_<N>.csv
    mobile_survey_share.csv   desktop_survey_share.csv
    mobile_cleaning_log.csv   desktop_cleaning_log.csv
    preprocessing_summary.csv
```

`bash run_all.sh` then starts from these data. 

Participant ids (`pid`) are 1 to 1,434 in all files. They were recoded from
the original panel ids, in the same order. 
Web domains, apps and URLs were removed, so each record is described by its activity category only.

**phq9.csv**: one row per completed PHQ-9 survey (participant x wave);
7,390 rows, 1,434 participants, waves 1-6.

| column | content |
|---|---|
| `pid` | participant id |
| `wave` | 1-6 |
| `r1` ... `r9` | the nine PHQ-9 items, 0-3, in item order (`r9` = item 9, thoughts of death or self-harm) |
| `phq_9` | sum of the nine items, 0-27 |

**socio_demo.csv**: one row per participant (1,434).

| column | coding | recoded to |
|---|---|---|
| `pid` | participant id | |
| `gender` | 0 = male, 1 = female | kept |
| `age_category` | 0 = 18-29, 1 = 30-59, 2 = 60+ | `age_group`: age0 / age1 / age2 |
| `income` | 0 = <= 3000 EUR, 1 = > 3000 EUR; missing for 52 | `income_group`: income0 / income1 |
| `dmeq_type` | def_morning, mod_morning, neutral, mod_evening, def_evening (D-MEQ) | `DMEQ_group`: DMEQ1 (morning) / DMEQ0 (neutral) / DMEQ2 (evening) |

**digital_traces/&lt;device&gt;/&lt;device&gt;_wave_&lt;N&gt;.csv**: one row per app
(mobile) or web-domain (desktop) visit in the two weeks before the PHQ-9
survey of wave N, after preprocessing,
with the lenient data-quality thresholds (survey share <= 30%, >= 25 records
per participant-wave); stricter thresholds are applied in
`select_sample.py`.

| column | content |
|---|---|
| `pid`, `wave` | participant id, wave |
| `used_at` | visit start (local time, no time zone) |
| `duration` (mobile) / `active_seconds` (desktop) | visit duration in seconds, after the overlap correction and the 4-h cap |
| `End_Time_new` | `used_at` + duration |
| `category` | functional category; the 8 analysed are `work_related` (productivity), `games`, `messaging`, `news`, `adult`, `social_media`, `entertainment`, `shopping`; the others (e.g. `survey`) count only towards total use |

**digital_traces/&lt;device&gt;_survey_share.csv**: `pid`, `survey_share` = time on survey
sites / total time over the whole observation period (original durations),
for every participant with records on that device, including those excluded
as heavy survey users.

**digital_traces/&lt;device&gt;_cleaning_log.csv**: one row per participant-wave with
records in a window: `n_window_records` (before idle removal),
`n_idle_removed`, `n_capped_4h`, `n_records` (after idle removal),
`kept_lenient` (`n_records` >= 25), `survey_share`.

**digital_traces/preprocessing_summary.csv**: record and participant counts after each
preprocessing step, per device.


| column | meaning |
|---|---|
| `pid` | participant id |
| `used_at` | visit start (timestamp, local time, timezone-naive) |
| `duration` (mobile) / `active_seconds` (desktop) | visit duration, seconds|
| `category` | functional category; the 8 analysed are `work_related` (productivity), `games`, `messaging`, `news`, `adult`, `social_media`, `entertainment`, `shopping`; `survey` = survey sites |
| `domain`, `app_n` | used by the idle-artifact rules |
| `sub_domain`, `app_id` | not in the public data |


## Sample

All analyses use the participants in `data/socio_demo.csv`, i.e. all
PHQ-9 participants in `phq9.csv` (1,434). Participants
with missing income (52) stay in the group comparison and drop out of the LMMs as incomplete cases.

## Installation

Requires Python 3 and R. Results in the paper: R 4.5.3 (lme4 1.1.38,
lmerTest 3.2.1, performance 0.19.0, broom.mixed 0.2.9.7, car 3.1.5,
BayesFactor 0.9.12-4.8, effectsize 1.0.3, dplyr 1.2.0) and Python 3.12
(pandas 2.3.3, scipy 1.16.1, statsmodels 0.14.5); also checked with R 4.3.3
and Python 3.13 (same results).

```bash
pip install -r requirements.txt
Rscript requirements.R        # optional argument: library folder
```

## Running

```bash
bash run_all.sh
```

All results go to `outputs/`. The pipeline can also be run in three parts,
in this order: `bash run_all.sh prepare` (Python), `models` (R), `results`
(Python and R). 

Runtime: about 20 min on one CPU core (prepare 2 min, models 13 min, results 4 min);
peak memory about 1.2 GB.

## Definitions

- **Waves and windows.** Six waves; behaviour is summarised over the two
  weeks of logging that belong to each wave.
- **Features** (13, in `code/common.py` and `code/analysis/lmm.R`):
  - activity engagement (hr/day): productivity, gaming, messaging, news,
    adult content, social media, entertainment, shopping
  - temporal patterns: nighttime ratio (share of use between 00:00 and
    05:59), interdaily stability (0-1)
  - session metrics: session duration (hr), inter-session gap (hr),
    daily sessions (n)
- **Data-quality thresholds** (`code/common.py`): primary = participants
  with survey share > 25% excluded; participant-waves with < 50 records
  excluded. Robustness variants: 20% and 30% survey share; 25 and 100
  records. The digital trace data are built once with the most lenient values
  (30%, 25 records); every sample is selected from them in
  `select_sample.py`. This is equivalent to filtering before feature
  extraction because the 13 features of a participant-wave depend only on
  that participant-wave's records.
- **Depression groups.** Person-mean PHQ-9 total over all completed waves:
  high depression >= 10; no depression 0-5; participants with means
  between 5 and 10 are not compared. Features are averaged over each
  participant's waves before the comparison.
- **Primary preprocessing (group comparison).** log1p for the 11
  non-negative time and count features; interdaily stability and night
  ratio on their original scale.


| analysis | script | outputs |
|---|---|---|
| Digital trace data (from the raw data, not public; included in the dataset) | `code/preprocessing/build_clean_data.py` | `data/digital_traces/` |
| Features and sample | `code/features/extract_features.py`, `select_sample.py`, `merge_controls.py` | `outputs/features/<device>_features_all.csv`, `<device>_features.csv`, `sample_flow.csv`, `records_per_wave.csv` |
| PHQ-9 descriptives | `code/analysis/phq9_descriptives.R` | `outputs/analysis/phq9_descriptives.csv` |
| Group comparison | `code/analysis/group_comparison.py` | `outputs/analysis/<device>_group_comparison.csv` |
| LMMs | `code/analysis/lmm.R` | `outputs/analysis/lmm_coefficients.csv`, `lmm_significant.csv`, `lmm_model_fit.csv`, `lmm_vif.csv`, `lmm_vif_with_total_time.csv` |
| Item-level logistic GLMMs | `code/analysis/glmm_items.R` | `outputs/analysis/glmm_items_coefficients.csv`, `glmm_items_model_fit.csv` |
| Sensitivity of group comparison | `code/sensitivity/group_comparison_sensitivity.py` | `outputs/sensitivity/<device>_sensitivity_all_methods.csv`, `<device>_sensitivity_vs_primary.csv`, `sensitivity_summary.csv`, `sensitivity_test_agreement.csv` |
| Evidence for absence | `code/sensitivity/null_evidence.py`, `null_evidence_bf.R` | `outputs/sensitivity/null_evidence.csv` (BF01 incl. total daily use), `null_evidence_power.csv`, `null_evidence_data.csv` |
| Total daily use | `code/analysis/total_time.py` | `outputs/analysis/total_time_comparison.csv` |
| Threshold robustness | `select_sample.py`, `group_comparison.py`, `lmm.R` per variant; `code/sensitivity/threshold_summary.py` | `outputs/sensitivity/thresholds/<variant>/`, `outputs/sensitivity/threshold_summary.csv`, `threshold_group_comparison.csv`, `threshold_lmm.csv` |
| Group comparison figure | `code/figures/fig_group_comparison_forest.py` | `outputs/figures/group_comparison_forest_single.{pdf,eps}`, `group_comparison_forest_two_panel.{pdf,eps}` |

## License and citation

Code: MIT License (`LICENSE`). Data: access conditions on the Zenodo record.
Please cite the paper.
