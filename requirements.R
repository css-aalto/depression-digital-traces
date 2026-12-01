# Install the R packages used by the R scripts in code/
# Usage: Rscript requirements.R [library folder]
args <- commandArgs(trailingOnly = TRUE)
lib  <- if (length(args) > 0) args[1] else .libPaths()[1]
dir.create(lib, showWarnings = FALSE, recursive = TRUE)
.libPaths(c(lib, .libPaths()))
repos <- "https://cloud.r-project.org"

pkgs <- c(
  "lme4",         # linear mixed models
  "lmerTest",     # Satterthwaite p-values
  "performance",  # R2 marginal / conditional
  "broom.mixed",  # tidy fixed effects
  "car",          # VIF
  "BayesFactor",  # Bayes factors (JZS t-test)
  "effectsize",   # standardized LMM coefficients
  "dplyr"
)
missing <- setdiff(pkgs, rownames(installed.packages()))
if (length(missing) > 0) install.packages(missing, lib = lib, repos = repos)

invisible(lapply(pkgs, function(p) cat(p, as.character(packageVersion(p)), "\n")))
