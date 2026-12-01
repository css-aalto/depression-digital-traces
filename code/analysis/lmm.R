# ============================================================
# LMMs: features -> PHQ-9 total score, per device (population level), plus VIF.
#
# Input:  outputs/features/<device>_features.csv, data/phq9.csv, data/socio_demo.csv
# Output: outputs/analysis/lmm_coefficients.csv, lmm_significant.csv,
#         lmm_model_fit.csv, lmm_vif.csv, lmm_vif_with_total_time.csv
# ============================================================


invisible(suppressWarnings(Sys.setlocale("LC_CTYPE", "C.UTF-8")))
suppressPackageStartupMessages({
  library(lme4)
  library(lmerTest)
  library(dplyr)
  library(performance)
  library(broom.mixed)
  library(car)
  library(effectsize)
})

get_repo_root <- function() {
  args <- commandArgs(trailingOnly = FALSE)
  f <- sub("^--file=", "", args[grep("^--file=", args)])
  if (length(f) == 0) stop("Run with: Rscript code/analysis/lmm.R")
  normalizePath(file.path(dirname(f), "..", ".."))
}
REPO_ROOT <- get_repo_root()

# optional: --features-dir=DIR --out-dir=DIR (threshold variants)
cli <- commandArgs(trailingOnly = TRUE)
get_arg <- function(name, default) {
  hit <- grep(paste0("^--", name, "="), cli, value = TRUE)
  if (length(hit)) sub(paste0("^--", name, "="), "", hit[1]) else default
}
FEATURE_DIR <- get_arg("features-dir", file.path(REPO_ROOT, "outputs", "features"))
OUT_DIR     <- get_arg("out-dir", file.path(REPO_ROOT, "outputs", "analysis"))
PHQ9_FILE   <- file.path(REPO_ROOT, "data", "phq9.csv")
SAMPLE_PIDS <- read.csv(file.path(REPO_ROOT, "data", "socio_demo.csv"))$pid
dir.create(OUT_DIR, recursive = TRUE, showWarnings = FALSE)

SIG_ALPHA <- 0.05

# report strings
fmt_p <- function(p, label = "P") {
  ifelse(is.na(p), paste(label, "= NA"),
         ifelse(p < 0.001, paste(label, "< 0.001"), sprintf("%s = %.3f", label, p)))
}


category_features <- c(
  "cat_work_related_daily_active_hr",
  "cat_games_daily_active_hr",
  "cat_messaging_daily_active_hr",
  "cat_news_daily_active_hr",
  "cat_adult_daily_active_hr",
  "cat_social_media_daily_active_hr",
  "cat_entertainment_daily_active_hr",
  "cat_shopping_daily_active_hr"
)
session_features <- c(
  "avg_session_duration_hr",
  "avg_time_between_sessions_hr",
  "avg_daily_num_sessions"
)
circadian_features <- c(
  "interdaily_stability",
  "night_ratio"
)
digital_features <- c(category_features, session_features, circadian_features)
outcomes         <- c("phq_9")


scores <- read.csv(PHQ9_FILE)[, c("pid", "wave", "phq_9")]

prepare <- function(device) {
  d <- read.csv(file.path(FEATURE_DIR, paste0(device, "_features.csv")))
  d <- merge(d, scores, by = c("pid", "wave"))
  stopifnot(all(d$pid %in% SAMPLE_PIDS))   # sample check
  d$wave_c <- d$wave - 1
  d$gender <- factor(d$gender)
  d$age_group    <- factor(d$age_group,    levels = c("age0", "age1", "age2"))
  d$income_group <- factor(d$income_group, levels = c("income0", "income1"))
  d$DMEQ_group   <- factor(d$DMEQ_group,   levels = c("DMEQ0", "DMEQ1", "DMEQ2"))
  d
}

datasets <- list(Mobile = prepare("mobile"), Desktop = prepare("desktop"))

control_str <- "gender + age_group + income_group + wave_c + DMEQ_group"
control_vars <- trimws(strsplit(control_str, "\\+")[[1]])


# VIF
check_vif <- function(data, features = digital_features) {
  f_vif <- as.formula(paste("phq_9 ~", paste(features, collapse = " + ")))
  v <- car::vif(lm(f_vif, data = data))
  data.frame(Feature = names(v), VIF = round(v, 2),
             Flag = ifelse(v > 10, "PROBLEM", ifelse(v > 5, "CHECK", "OK")),
             row.names = NULL)
}
vif_tbl <- bind_rows(lapply(names(datasets), function(nm)
  check_vif(datasets[[nm]]) %>% mutate(Dataset = nm))) %>%
  select(Dataset, Feature, VIF, Flag)
write.csv(vif_tbl, file.path(OUT_DIR, "lmm_vif.csv"), row.names = FALSE)

vif_total_tbl <- bind_rows(lapply(names(datasets), function(nm)
  check_vif(datasets[[nm]], c(digital_features, "total_time_daily_hr")) %>%
    mutate(Dataset = nm))) %>%
  select(Dataset, Feature, VIF, Flag)
write.csv(vif_total_tbl, file.path(OUT_DIR, "lmm_vif_with_total_time.csv"),
          row.names = FALSE)


get_complete_data <- function(data, outcome, predictors) {
  vars <- intersect(unique(c(outcome, predictors, control_vars)), names(data))
  data[complete.cases(data[, vars, drop = FALSE]), ]
}

fit_lmm <- function(outcome, predictors, data) {
  rhs <- paste(paste(predictors, collapse = " + "), "+", control_str, "+ (1 | pid)")
  lmer(as.formula(paste(outcome, "~", rhs)), data = data, REML = FALSE)
}

model_fit <- function(fit, outcome, dataset) {
  r2 <- performance::r2(fit)
  data.frame(Dataset = dataset, Outcome = outcome,
             R2m = round(r2$R2_marginal, 3), R2c = round(r2$R2_conditional, 3),
             AIC = round(AIC(fit), 1), stringsAsFactors = FALSE)
}

tidy_lmm <- function(fit, outcome, dataset, data) {
  # beta = b * SD(x) / SD(y)
  feats <- intersect(digital_features, names(data))
  std <- standardize_parameters(fit, method = "basic")
  std_beta <- setNames(std$Std_Coefficient, std$Parameter)[feats]
  tidy(fit, effects = "fixed", conf.int = TRUE) %>%
    filter(term != "(Intercept)") %>%
    mutate(
      Dataset = dataset, Outcome = outcome,
      sig = case_when(p.value < 0.001 ~ "***", p.value < 0.01 ~ "**",
                      p.value < 0.05 ~ "*", TRUE ~ ""),
      Direction = ifelse(estimate > 0, "positive", "negative"),
      beta_std = ifelse(term %in% feats, unname(std_beta[term]), NA),
      report = paste0(sprintf("t(%.1f) = %.2f, ", df, statistic), fmt_p(p.value),
                      sprintf(", b = %.3f", estimate),
                      ifelse(is.na(beta_std), "", sprintf(", \u03b2 = %.3f", beta_std)),
                      sprintf(", 95%% CI [%.3f, %.3f]", conf.low, conf.high)),
      across(c(estimate, std.error, statistic, df, conf.low, conf.high, beta_std), ~ round(.x, 4)),
      p.value = round(p.value, 4)
    ) %>%
    select(Dataset, Outcome, term, estimate, std.error, statistic, df,
           conf.low, conf.high, beta_std, p.value, sig, Direction, report)
}


fit_stats <- list()
coefs <- list()

for (ds in names(datasets)) {
  for (oc in outcomes) {
    d_oc <- get_complete_data(datasets[[ds]], oc, digital_features)
    fit <- fit_lmm(oc, digital_features, d_oc)
    key <- paste(ds, oc, sep = "_")
    fit_stats[[key]] <- model_fit(fit, oc, ds)
    coefs[[key]] <- tidy_lmm(fit, oc, ds, d_oc)
  }
}

fit_tbl <- bind_rows(fit_stats) %>% arrange(Dataset, Outcome)
write.csv(fit_tbl, file.path(OUT_DIR, "lmm_model_fit.csv"), row.names = FALSE)


feature_labels <- c(
  cat_work_related_daily_active_hr  = "Productivity (hr/day)",
  cat_games_daily_active_hr         = "Gaming (hr/day)",
  cat_messaging_daily_active_hr     = "Messaging (hr/day)",
  cat_news_daily_active_hr          = "News (hr/day)",
  cat_adult_daily_active_hr         = "Adult content (hr/day)",
  cat_social_media_daily_active_hr  = "Social media (hr/day)",
  cat_entertainment_daily_active_hr = "Entertainment (hr/day)",
  cat_shopping_daily_active_hr      = "Shopping (hr/day)",
  avg_session_duration_hr           = "Session duration (hr)",
  avg_time_between_sessions_hr      = "Inter-session gap (hr)",
  avg_daily_num_sessions            = "Daily sessions (n)",
  interdaily_stability              = "Interdaily stability (0–1)",
  night_ratio                       = "Nighttime ratio"
)
label_map <- c(
  feature_labels,
  gender1             = "Gender (female vs male)",
  age_groupage1       = "Age: 30-59 vs 18-29 (ref)",
  age_groupage2       = "Age: 60+ vs 18-29 (ref)",
  income_groupincome1 = "Income: >3000 vs <=3000 (ref)",
  DMEQ_groupDMEQ1     = "DMEQ: morning vs neutral (ref)",
  DMEQ_groupDMEQ2     = "DMEQ: evening vs neutral (ref)",
  wave_c              = "Wave (time)"
)

coef_tbl <- bind_rows(coefs) %>%
  mutate(
    Predictor = ifelse(term %in% names(label_map), label_map[term], term),
    `95% CI` = paste0("[", sprintf("%.4f", conf.low), ", ",
                      sprintf("%.4f", conf.high), "]"),
    p_fmt = ifelse(p.value < 0.001, "< .001", as.character(round(p.value, 3)))
  )
write.csv(coef_tbl, file.path(OUT_DIR, "lmm_coefficients.csv"), row.names = FALSE, fileEncoding = "UTF-8")

sig_tbl <- coef_tbl %>% filter(p.value < SIG_ALPHA)
write.csv(sig_tbl, file.path(OUT_DIR, "lmm_significant.csv"), row.names = FALSE, fileEncoding = "UTF-8")

cat(sprintf("p < %.2f: %d\n", SIG_ALPHA, nrow(sig_tbl)))
