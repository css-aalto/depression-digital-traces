# ============================================================
# Logistic GLMMs: features -> each PHQ-9 symptom (present/absent),
# per device, cut-offs >= 1 and >= 2.
#
# Input:  outputs/features/<device>_features.csv, data/phq9.csv, data/socio_demo.csv
# Output: outputs/analysis/glmm_items_coefficients.csv, glmm_items_model_fit.csv
# ============================================================

# UTF-8
invisible(suppressWarnings(Sys.setlocale("LC_CTYPE", "C.UTF-8")))
suppressPackageStartupMessages({
  library(lme4)
  library(dplyr)
})

get_repo_root <- function() {
  args <- commandArgs(trailingOnly = FALSE)
  f <- sub("^--file=", "", args[grep("^--file=", args)])
  if (length(f) == 0) stop("Run with: Rscript code/analysis/glmm_items.R")
  normalizePath(file.path(dirname(f), "..", ".."))
}
REPO_ROOT   <- get_repo_root()
FEATURE_DIR <- file.path(REPO_ROOT, "outputs", "features")
OUT_DIR     <- file.path(REPO_ROOT, "outputs", "analysis")
SAMPLE_PIDS <- read.csv(file.path(REPO_ROOT, "data", "socio_demo.csv"))$pid
dir.create(OUT_DIR, recursive = TRUE, showWarnings = FALSE)

fmt_p <- function(p, label = "P") {
  ifelse(is.na(p), paste(label, "= NA"),
         ifelse(p < 0.001, paste(label, "< 0.001"), sprintf("%s = %.3f", label, p)))
}

# PHQ-9 items r1-r9
ITEMS <- c(
  r1 = "1 Anhedonia",
  r2 = "2 Depressed mood / hopelessness",
  r3 = "3 Sleep problems",
  r4 = "4 Fatigue / low energy",
  r5 = "5 Appetite problems",
  r6 = "6 Worthlessness / failure",
  r7 = "7 Concentration problems",
  r8 = "8 Psychomotor changes",
  r9 = "9 Thoughts of death or self-harm"
)
SELF_HARM <- "r9"
CUTOFFS <- list(
  ge1 = function(item) 1,
  ge2 = function(item) if (item == SELF_HARM) 1 else 2
)


digital_features <- c(
  "cat_work_related_daily_active_hr", "cat_games_daily_active_hr",
  "cat_messaging_daily_active_hr", "cat_news_daily_active_hr",
  "cat_adult_daily_active_hr", "cat_social_media_daily_active_hr",
  "cat_entertainment_daily_active_hr", "cat_shopping_daily_active_hr",
  "avg_session_duration_hr", "avg_time_between_sessions_hr",
  "avg_daily_num_sessions",
  "interdaily_stability", "night_ratio"
)
control_vars <- c("gender", "age_group", "income_group", "wave_c", "DMEQ_group")
control_str  <- paste(control_vars, collapse = " + ")
OPTIMIZERS <- c("bobyqa", "Nelder_Mead", "nloptwrap")

fit_checked <- function(form, d) {
  for (opt in OPTIMIZERS) {
    msgs <- character(0)
    fit <- withCallingHandlers(
      glmer(form, data = d, family = binomial,
            control = glmerControl(optimizer = opt, optCtrl = list(maxfun = 2e5))),
      warning = function(w) { msgs <<- c(msgs, conditionMessage(w)); invokeRestart("muffleWarning") })
    conv <- c(msgs, fit@optinfo$conv$lme4$messages)
    vmsgs <- character(0)
    keep_v <- function(w) {
     
      if (!grepl("differ by", conditionMessage(w))) vmsgs <<- c(vmsgs, conditionMessage(w))
      invokeRestart("muffleWarning")
    }
    se_h  <- withCallingHandlers(sqrt(diag(as.matrix(vcov(fit, use.hessian = TRUE)))),
                                 warning = keep_v)[digital_features]
    se_rx <- withCallingHandlers(sqrt(diag(as.matrix(vcov(fit, use.hessian = FALSE)))),
                                 warning = keep_v)[digital_features]
    ratio <- se_h / se_rx
    se_ok <- all(is.finite(ratio)) && all(ratio > 0.2 & ratio < 5)
    ok <- length(conv) == 0 && !isSingular(fit) && se_ok
    if (ok || opt == tail(OPTIMIZERS, 1))
      return(list(fit = fit, optimizer = opt, conv = conv, se_ok = se_ok, ok = ok,
                  vcov_messages = paste(unique(vmsgs), collapse = "; "),
                  se_ratio_min = min(ratio), se_ratio_max = max(ratio)))
  }
}


phq <- read.csv(file.path(REPO_ROOT, "data", "phq9.csv"))
phq <- phq[phq$pid %in% SAMPLE_PIDS, c("pid", "wave", names(ITEMS))]

prepare <- function(device) {
  d <- read.csv(file.path(FEATURE_DIR, paste0(device, "_features.csv")))
  d <- merge(d, phq, by = c("pid", "wave"))
  stopifnot(all(d$pid %in% SAMPLE_PIDS))   # sample check
  d$wave_c <- d$wave - 1
  d$gender <- factor(d$gender)
  d$age_group    <- factor(d$age_group,    levels = c("age0", "age1", "age2"))
  d$income_group <- factor(d$income_group, levels = c("income0", "income1"))
  d$DMEQ_group   <- factor(d$DMEQ_group,   levels = c("DMEQ0", "DMEQ1", "DMEQ2"))
  d
}
datasets <- list(Mobile = prepare("mobile"), Desktop = prepare("desktop"))


z975  <- qnorm(0.975)
coefs <- list()
fits  <- list()
form  <- as.formula(paste("y ~", paste(digital_features, collapse = " + "),
                          "+", control_str, "+ (1 | pid)"))
for (cut_name in names(CUTOFFS)) {
  for (ds in names(datasets)) {
    for (item in names(ITEMS)) {
      item_id   <- item
      item_lab  <- ITEMS[[item]]
      threshold <- CUTOFFS[[cut_name]](item)
      vars <- c(item, digital_features, control_vars)
      d <- datasets[[ds]][complete.cases(datasets[[ds]][, vars]), ]
      d$y <- as.integer(d[[item]] >= threshold)
      sds <- sapply(digital_features, function(f) sd(d[[f]]))
      for (f in digital_features) d[[f]] <- (d[[f]] - mean(d[[f]])) / sds[[f]]

      res <- fit_checked(form, d)
      fit <- res$fit; conv <- res$conv; converged <- res$ok
      if (!converged)
        cat(sprintf("check failed: %s | %s | %s (SE ratio %s-%s; %s)\n", cut_name, ds, item,
                    signif(res$se_ratio_min, 2), signif(res$se_ratio_max, 2),
                    paste(unique(conv), collapse = "; ")))

      cf <- withCallingHandlers(summary(fit)$coefficients,
                                warning = function(w) invokeRestart("muffleWarning"))
      cf <- cf[rownames(cf) %in% digital_features, , drop = FALSE]
      est <- cf[, "Estimate"]; se <- cf[, "Std. Error"]
      coefs[[length(coefs) + 1]] <- data.frame(
        cutoff = cut_name, Dataset = ds, item = item_id, item_label = item_lab,
        threshold = threshold, term = rownames(cf), model_ok = converged,
        log_or = est, std.error = se, z = cf[, "z value"], p.value = cf[, "Pr(>|z|)"],
        OR = exp(est), OR_lo = exp(est - z975 * se), OR_hi = exp(est + z975 * se),
        sd_feature = unname(sds[rownames(cf)]), b_unit = est / unname(sds[rownames(cf)]),
        row.names = NULL)

      fits[[length(fits) + 1]] <- data.frame(
        cutoff = cut_name, Dataset = ds, item = item_id, item_label = item_lab,
        threshold = threshold, n_rows = nrow(d), n_pid = length(unique(d$pid)),
        n_present = sum(d$y), prevalence = round(mean(d$y), 3),
        AIC = round(AIC(fit), 1),
        sd_pid = round(as.numeric(sqrt(VarCorr(fit)$pid)), 3),
        optimizer = res$optimizer, converged = converged,
        se_ratio_min = signif(res$se_ratio_min, 3), se_ratio_max = signif(res$se_ratio_max, 3),
        messages = paste(unique(conv), collapse = "; "),
        vcov_messages = res$vcov_messages)
    }
  }
}

coef_df <- bind_rows(coefs) %>%
  mutate(
    sig = case_when(p.value < 0.001 ~ "***", p.value < 0.01 ~ "**",
                    p.value < 0.05 ~ "*", TRUE ~ ""),
    report = paste0(sprintf("z = %.2f, ", z), fmt_p(p.value),
                    sprintf(", OR = %.3f, 95%% CI [%.3f, %.3f]", OR, OR_lo, OR_hi)),
    across(c(log_or, std.error, z, OR, OR_lo, OR_hi, sd_feature, b_unit), ~ round(.x, 4)),
    p.value = round(p.value, 4)
  )
fit_df <- bind_rows(fits)
write.csv(coef_df, file.path(OUT_DIR, "glmm_items_coefficients.csv"),
          row.names = FALSE, fileEncoding = "UTF-8")
write.csv(fit_df, file.path(OUT_DIR, "glmm_items_model_fit.csv"), row.names = FALSE)

for (cut_name in names(CUTOFFS)) {
  sub <- coef_df[coef_df$cutoff == cut_name, ]
  cat(sprintf("%s: p < .05: %d/%d\n", cut_name, sum(sub$p.value < 0.05), nrow(sub)))
}
