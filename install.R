# Install R packages needed for analysis.R
pkgs <- c("readr", "dplyr", "ggplot2", "scales")
new <- pkgs[!pkgs %in% installed.packages()[, "Package"]]
if (length(new)) install.packages(new, repos = "https://cloud.r-project.org")
cat("R packages ready\n")
