# ============================================================
# PHQ-9 descriptives: N, waves, mean, SD, ICC1.
#
# Input:  data/phq9.csv
# Output: outputs/analysis/phq9_descriptives.csv
# ============================================================

suppressPackageStartupMessages({
  library(lme4)
  library(performance)
})

args <- commandArgs(trailingOnly = FALSE)
script <- sub("^--file=", "", args[grep("^--file=", args)])
REPO_ROOT <- normalizePath(file.path(dirname(script), "..", ".."))
OUT_DIR <- file.path(REPO_ROOT, "outputs", "analysis")
dir.create(OUT_DIR, recursive = TRUE, showWarnings = FALSE)

phq <- read.csv(file.path(REPO_ROOT, "data", "phq9.csv"))[, c("pid", "wave", "phq_9")]
phq <- phq[!is.na(phq$phq_9), ]

fit <- lmer(phq_9 ~ 1 + (1 | pid), data = phq, REML = TRUE)
icc1 <- performance::icc(fit)$ICC_adjusted

n_pid <- length(unique(phq$pid))
out <- data.frame(
  n_participants      = n_pid,
  n_participant_waves = nrow(phq),
  mean_waves          = nrow(phq) / n_pid,
  phq9_mean           = mean(phq$phq_9),
  phq9_sd             = sd(phq$phq_9),
  icc1                = icc1
)
write.csv(out, file.path(OUT_DIR, "phq9_descriptives.csv"), row.names = FALSE)

cat(sprintf("PHQ-9: n = %d, M = %.2f, SD = %.2f, ICC1 = %.3f\n",
            out$n_participants, out$phq9_mean, out$phq9_sd, out$icc1))
