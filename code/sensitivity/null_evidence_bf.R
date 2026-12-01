# ============================================================
# Bayes factors (BF01), high vs no depression, per device and feature.
#
# Input:  outputs/sensitivity/null_evidence_data.csv,
#         outputs/analysis/<device>_group_comparison.csv, total_time_comparison.csv
# Output: outputs/sensitivity/null_evidence.csv
# ============================================================

suppressPackageStartupMessages(library(BayesFactor))

get_repo_root <- function() {
  args <- commandArgs(trailingOnly = FALSE)
  f <- sub("^--file=", "", args[grep("^--file=", args)])
  if (length(f) == 0) stop("Run with: Rscript code/sensitivity/null_evidence_bf.R")
  normalizePath(file.path(dirname(f), "..", ".."))
}
REPO_ROOT <- get_repo_root()
OUT_DIR   <- file.path(REPO_ROOT, "outputs", "sensitivity")
ANA_DIR   <- file.path(REPO_ROOT, "outputs", "analysis")

PRIORS <- c(r0.707 = sqrt(2) / 2, r0.5 = 0.5, r1 = 1)   # Cauchy prior scales; first = primary
TOTAL  <- "total_time_daily_hr"

dat <- read.csv(file.path(OUT_DIR, "null_evidence_data.csv"), stringsAsFactors = FALSE)

# Hedges' g
g_tab <- do.call(rbind, lapply(unique(dat$device), function(d) {
  gc <- read.csv(file.path(ANA_DIR, paste0(d, "_group_comparison.csv")))
  data.frame(device = d, feature = gc$feature, hedges_g = gc$hedges_g)
}))
tt <- read.csv(file.path(ANA_DIR, "total_time_comparison.csv"))
g_tab <- rbind(g_tab, data.frame(device = tolower(tt$device), feature = TOTAL,
                                 hedges_g = tt$hedges_g))

combos <- unique(dat[c("device", "feature", "label")])
rows <- lapply(seq_len(nrow(combos)), function(i) {
  cb <- combos[i, ]
  s <- dat[dat$device == cb$device & dat$feature == cb$feature, ]
  x <- s$value[s$group == "high"]
  y <- s$value[s$group == "none"]
  bf01 <- sapply(PRIORS, function(r) 1 / extractBF(ttestBF(x = x, y = y, rscale = r))$bf)
  out <- data.frame(device = cb$device, feature = cb$feature, label = cb$label,
                    n_high = length(x), n_none = length(y))
  for (k in names(PRIORS)) out[[paste0("BF01_", k)]] <- bf01[[k]]
  out
})
res <- do.call(rbind, rows)
res <- merge(res, g_tab, by = c("device", "feature"), all.x = TRUE, sort = FALSE)
res$report <- sprintf("BF01 = %.2f", res$BF01_r0.707)
res <- res[c("device", "feature", "label", "n_high", "n_none", "hedges_g",
             paste0("BF01_", names(PRIORS)), "report")]
res <- res[order(match(res$device, unique(dat$device)),
                 match(res$feature, unique(dat$feature))), ]

write.csv(res, file.path(OUT_DIR, "null_evidence.csv"), row.names = FALSE)
for (d in unique(res$device)) {
  r <- res[res$device == d & res$feature != TOTAL, ]
  cat(sprintf("%s: BF01 > 3: %d/%d\n", d, sum(r$BF01_r0.707 > 3), nrow(r)))
}
