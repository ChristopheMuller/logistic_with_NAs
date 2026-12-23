local_renv_lib <- "renv/library/macos/R-4.5/aarch64-apple-darwin20"
if (dir.exists(local_renv_lib)) {
  .libPaths(c(local_renv_lib, .libPaths()))
}

suppressPackageStartupMessages({
  library(readr)
  library(dplyr)
  library(tidyr)
})

args <- commandArgs(trailingOnly = TRUE)
option <- function(name, default) {
  hit <- args[startsWith(args, paste0("--", name, "="))]
  if (length(hit)) sub(paste0("^--", name, "="), "", tail(hit, 1L)) else default
}

hybrid_method <- option("hybrid-method", "PbP.Hybrid.k5")
out_dir <- option("out-dir", file.path("tables_and_figures", "tables"))
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

sims <- c("SimMCAR", "SimMAR", "SimMNAR", "SimNL", "SimNLMNAR")
sim_names <- c("MCAR", "MAR", "MNAR", "NL", "NLMNAR")
train_sizes <- c(100, 50000)

methods_map <- c(
  "PbP.Fixed" = "PbP",
  "SAEM.NoReg" = "SAEM",
  "Mean.IMP" = "Mean.IMP",
  "Mean.IMP.M" = "Mean.IMP.M",
  setNames("PbP.Hybrid", hybrid_method),
  "MICE.1.IMP" = "MICE.1.IMP",
  "MICE.1.Y.IMP" = "MICE.1.Y.IMP",
  "MICE.1.Y.M.IMP.M" = "MICE.1.Y.M.IMP.M",
  "MICE.100.IMP" = "MICE.100.IMP",
  "MICE.100.Y.IMP" = "MICE.100.Y.IMP",
  "MICE.100.Y.M.IMP.M" = "MICE.100.Y.M.IMP.M",
  "MICE.RF.10.IMP" = "MICE.RF.10.IMP",
  "MICE.RF.10.Y.IMP" = "MICE.RF.10.Y.IMP",
  "MICE.RF.10.Y.M.IMP.M" = "MICE.RF.10.Y.M.IMP.M"
)

methods_map_mse <- c(
  "CC" = "CC",
  "SAEM.NoReg" = "SAEM",
  "Mean.IMP" = "Mean.IMP",
  "Mean.IMP.M" = "Mean.IMP.M",
  "MICE.1.IMP" = "MICE.1.IMP",
  "MICE.1.Y.IMP" = "MICE.1.Y.IMP",
  "MICE.1.Y.M.IMP.M" = "MICE.1.Y.M.IMP.M",
  "MICE.100.IMP" = "MICE.100.IMP",
  "MICE.100.Y.IMP" = "MICE.100.Y.IMP",
  "MICE.100.Y.M.IMP.M" = "MICE.100.Y.M.IMP.M",
  "MICE.RF.10.IMP" = "MICE.RF.10.IMP",
  "MICE.RF.10.Y.IMP" = "MICE.RF.10.Y.IMP",
  "MICE.RF.10.Y.M.IMP.M" = "MICE.RF.10.Y.M.IMP.M"
)

build_rows <- function(metric_name, bayes_diff, digits_vec, m_map = methods_map, cap_over_1000 = FALSE) {
  all_rows <- list()
  for (i in seq_along(sims)) {
    fp <- file.path("data", sims[i], "score_matrix.csv")
    raw <- read_csv(fp, show_col_types = FALSE)
    if (hybrid_method %in% names(m_map) && !(hybrid_method %in% unique(raw$method))) {
      stop("Method '", hybrid_method, "' not found in ", fp)
    }
    sc <- raw %>%
      filter(
        filter == "all",
        method %in% names(m_map),
        metric == metric_name,
        bayes_adj == bayes_diff,
        n_train %in% train_sizes
      ) %>%
      mutate(score = as.numeric(score)) %>%
      group_by(method, n_train, metric) %>%
      summarise(mean_score = mean(score, na.rm = TRUE), sd_score = sd(score, na.rm = TRUE), .groups = "drop") %>%
      mutate(exp_name = sim_names[i])

    tm <- raw %>%
      filter(
        filter == "all",
        method %in% names(m_map),
        metric == "running_time_train",
        n_train %in% train_sizes
      ) %>%
      mutate(score = ifelse(grepl("^PbP\\.Hybrid", method), NA_real_, as.numeric(score))) %>%
      group_by(method, n_train, metric) %>%
      summarise(mean_score = mean(score, na.rm = TRUE), sd_score = sd(score, na.rm = TRUE), .groups = "drop") %>%
      mutate(exp_name = sim_names[i])

    all_rows[[sims[i]]] <- rbind(sc, tm)
  }

  comb <- bind_rows(all_rows)
  scores_wide <- comb %>%
    filter(metric == metric_name) %>%
    pivot_wider(id_cols = method, names_from = c(exp_name, n_train), names_sep = "_", values_from = c(mean_score, sd_score))

  times_wide <- comb %>%
    filter(metric == "running_time_train") %>%
    group_by(method, n_train) %>%
    summarise(sd_score = sd(mean_score, na.rm = TRUE), mean_score = mean(mean_score, na.rm = TRUE), .groups = "drop") %>%
    mutate(metric = "Time") %>%
    pivot_wider(id_cols = method, names_from = c(metric, n_train), names_sep = "_", values_from = c(mean_score, sd_score))

  tbl <- full_join(scores_wide, times_wide, by = "method")
  tbl <- tbl[match(names(m_map), tbl$method), ]

  mean_cols <- c()
  for (ns in train_sizes) {
    for (sn in sim_names) mean_cols <- c(mean_cols, paste("mean_score", sn, ns, sep = "_"))
    mean_cols <- c(mean_cols, paste("mean_score_Time", ns, sep = "_"))
  }

  out_cols <- list(method = paste0("{\\tiny \\texttt{", unname(m_map[tbl$method]), "}}"))
  for (idx in seq_along(mean_cols)) {
    mc <- mean_cols[idx]
    sc_col <- sub("^mean_score", "sd_score", mc)
    mv <- as.numeric(tbl[[mc]])
    sv <- as.numeric(tbl[[sc_col]])
    res <- rep("---", nrow(tbl))
    ok <- which(is.finite(mv))
    if (length(ok) > 0L) {
      d <- digits_vec[idx]
      fmt <- formatC(mv[ok], format = "f", digits = d, preserve.width = "individual")
      mi <- which.min(mv[ok])
      min_v <- mv[ok][mi]
      sd_min <- sv[ok][mi]
      if (is.finite(min_v) && is.finite(sd_min)) {
        b_idx <- which(mv[ok] <= min_v + sd_min)
        u_idx <- which(mv[ok] > min_v + sd_min & mv[ok] <= min_v + 2 * sd_min)
        if (length(b_idx)) fmt[b_idx] <- paste0("\\textbf{", fmt[b_idx], "}")
        if (length(u_idx)) fmt[u_idx] <- paste0("\\underline{", fmt[u_idx], "}")
      }
      if (cap_over_1000) {
        over_idx <- which(mv[ok] > 1000)
        if (length(over_idx)) fmt[over_idx] <- "+1000"
      }
      res[ok] <- fmt
    }
    out_cols[[sub("^mean_score_", "", mc)]] <- res
  }
  df_out <- as.data.frame(out_cols, stringsAsFactors = FALSE)
  apply(df_out, 1L, function(r) paste0(paste(r, collapse = " & "), " \\\\"))
}

wrap_latex_table <- function(rows, caption_text, label_text) {
  c(
    "\\begin{table}[h!]",
    "\\centering",
    "\\scriptsize",
    "\\setlength{\\tabcolsep}{0pt}",
    paste0("\\caption{", caption_text, "}"),
    "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}} l ccccc c ccccc c @{}}",
    "\\toprule",
    "\\multirow{2}{*}{Methods}",
    "& \\multicolumn{6}{c}{Low sample size ($N=100$)} & \\multicolumn{6}{c}{High sample size ($N=50,000$)} \\\\",
    "\\cmidrule(r){2-7} \\cmidrule(l){8-13}",
    "& \\shortstack{GPMM\\\\MCAR} & \\shortstack{GPMM\\\\MAR} & \\shortstack{GPMM\\\\MNAR} & \\shortstack{NL\\\\MCAR} & \\shortstack{NL\\\\MNAR} & Time & \\shortstack{GPMM\\\\MCAR} & \\shortstack{GPMM\\\\MAR} & \\shortstack{GPMM\\\\MNAR} & \\shortstack{NL\\\\MCAR} & \\shortstack{NL\\\\MNAR} & Time \\\\",
    "\\midrule",
    rows,
    "\\bottomrule",
    "\\end{tabular*}",
    paste0("\\label{", label_text, "}"),
    "\\end{table}"
  )
}

specs <- list(
  list(
    file = "misclassification_summary.tex",
    metric = "misclassification",
    bayes_diff = TRUE,
    digits = c(2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 1),
    m_map = methods_map,
    cap_over_1000 = FALSE,
    caption = "Average misclassification rates and training times for selected methods across five simulations. Scores within one standard deviation of the best (minimum) mean are in \\textbf{bold}, and those within two standard deviations are \\underline{underlined}.",
    label = "tab:misclassification_summary"
  ),
  list(
    file = "mae_bayes_summary.tex",
    metric = "mae_bayes",
    bayes_diff = FALSE,
    digits = c(2, 2, 1, 2, 1, 2, 2, 3, 2, 2, 2, 1),
    m_map = methods_map,
    cap_over_1000 = FALSE,
    caption = "Average probability estimation MAEs and training times for selected methods across five simulations. Scores within one standard deviation of the best (minimum) mean are in \\textbf{bold}, and those within two standard deviations are \\underline{underlined}.",
    label = "tab:mae_bayes_summary"
  ),
  list(
    file = "calibration_summary.tex",
    metric = "calibration",
    bayes_diff = TRUE,
    digits = c(3, 3, 3, 3, 3, 2, 3, 3, 3, 3, 3, 1),
    m_map = methods_map,
    cap_over_1000 = FALSE,
    caption = "Average calibration scores and training times for selected methods across five simulations. Scores within one standard deviation of the best (minimum) mean are in \\textbf{bold}, and those within two standard deviations are \\underline{underlined}.",
    label = "tab:calibration_summary"
  ),
  list(
    file = "mse_error_summary.tex",
    metric = "mse_error",
    bayes_diff = FALSE,
    digits = c(2, 2, 2, 2, 2, 3, 3, 3, 2, 3, 2, 1),
    m_map = methods_map_mse,
    cap_over_1000 = TRUE,
    caption = "Average MSEs from $\\beta^\\star$ and training times for selected methods across five simulations. Scores within one standard deviation of the best (minimum) mean are in \\textbf{bold}, and those within two standard deviations are \\underline{underlined}.",
    label = "tab:mse_error_summary"
  )
)

for (sp in specs) {
  rows <- build_rows(sp$metric, sp$bayes_diff, sp$digits, sp$m_map, sp$cap_over_1000)
  tex_lines <- wrap_latex_table(rows, sp$caption, sp$label)
  out_path <- file.path(out_dir, sp$file)
  writeLines(tex_lines, out_path)
  cat(sprintf("Wrote %s\n", out_path))
}
