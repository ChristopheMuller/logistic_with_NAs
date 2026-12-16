local_renv_lib <- "renv/library/macos/R-4.5/aarch64-apple-darwin20"
if (dir.exists(local_renv_lib)) {
  .libPaths(c(local_renv_lib, .libPaths()))
}
suppressPackageStartupMessages({
  library(reliabilitydiag)
  source("methods_in_R.R")
})

args <- commandArgs(trailingOnly = TRUE)
option <- function(name, default) {
  hit <- args[startsWith(args, paste0("--", name, "="))]
  if (length(hit)) sub(paste0("^--", name, "="), "", tail(hit, 1L)) else default
}

exp <- option("exp", "SimMCAR")
k_val <- as.numeric(option("k", "3"))
method_name <- option("name", "PbP.Hybrid")
apply_append <- identical(tolower(option("apply", "false")), "true")
backup_root <- option("backup_dir", file.path(tempdir(), "synthetic_hybrid_backups"))
training_sizes <- c(100L, 500L, 1000L, 5000L, 10000L, 50000L)

read_npy <- function(path) {
  con <- file(path, "rb")
  on.exit(close(con))
  magic <- readBin(con, "raw", 6L)
  stopifnot(identical(magic[1:6], as.raw(c(0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59))))
  ver <- readBin(con, "integer", 2L, size = 1L, signed = FALSE)
  hlen <- if (ver[1L] == 1L) {
    readBin(con, "integer", 1L, size = 2L, signed = FALSE, endian = "little")
  } else {
    readBin(con, "integer", 1L, size = 4L, signed = TRUE, endian = "little")
  }
  hdr <- rawToChar(readBin(con, "raw", hlen))
  descr <- sub(".*'descr':[[:space:]]*'([^']+)'.*", "\\1", hdr)
  fortran <- grepl("'fortran_order':[[:space:]]*True", hdr)
  shape_str <- sub(".*'shape':[[:space:]]*\\(([^)]*)\\).*", "\\1", hdr)
  parts <- strsplit(gsub("[[:space:]]+", "", shape_str), ",", fixed = TRUE)[[1L]]
  parts <- parts[nzchar(parts)]
  dims <- as.integer(parts)
  n <- if (length(dims)) prod(dims) else 1L
  if (grepl("f8$", descr)) {
    vals <- readBin(con, "double", n, size = 8L, endian = "little")
  } else if (grepl("f4$", descr)) {
    vals <- readBin(con, "double", n, size = 4L, endian = "little")
  } else if (grepl("i8$", descr)) {
    vals <- readBin(con, "integer", n, size = 8L, endian = "little")
  } else if (grepl("i4$", descr)) {
    vals <- readBin(con, "integer", n, size = 4L, endian = "little")
  } else if (grepl("b1$", descr)) {
    vals <- as.logical(readBin(con, "integer", n, size = 1L, signed = FALSE))
  } else {
    stop("Unsupported npy descr: ", descr)
  }
  if (length(dims) == 2L) {
    if (fortran) {
      matrix(vals, nrow = dims[1L], ncol = dims[2L])
    } else {
      matrix(vals, nrow = dims[1L], ncol = dims[2L], byrow = TRUE)
    }
  } else {
    vals
  }
}

read_npz <- function(path) {
  td <- tempfile("npz_in_")
  dir.create(td)
  on.exit(unlink(td, recursive = TRUE))
  unzip(path, exdir = td)
  files <- list.files(td, pattern = "\\.npy$", full.names = TRUE)
  out <- lapply(files, read_npy)
  names(out) <- sub("\\.npy$", "", basename(files))
  out
}

write_npy_double_1d <- function(vec, path) {
  v <- as.double(vec)
  header_dict <- sprintf("{'descr': '<f8', 'fortran_order': False, 'shape': (%d,), }", length(v))
  prefix_len <- 10L
  pad_len <- (64L - ((prefix_len + nchar(header_dict, type = "bytes") + 1L) %% 64L)) %% 64L
  header_str <- paste0(header_dict, strrep(" ", pad_len), "\n")
  header_raw <- charToRaw(header_str)
  con <- file(path, "wb")
  on.exit(close(con))
  writeBin(as.raw(c(0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, 0x01, 0x00)), con)
  writeBin(as.integer(length(header_raw)), con, size = 2L, endian = "little")
  writeBin(header_raw, con)
  writeBin(v, con, size = 8L, endian = "little")
}

write_npz_1d <- function(vec, name, out_path) {
  td <- tempfile("npz_out_")
  dir.create(td)
  on.exit(unlink(td, recursive = TRUE))
  npy_file <- file.path(td, paste0(name, ".npy"))
  write_npy_double_1d(vec, npy_file)
  if (file.exists(out_path)) unlink(out_path)
  old_wd <- getwd()
  on.exit(setwd(old_wd), add = TRUE)
  abs_out <- if (startsWith(out_path, "/")) out_path else file.path(old_wd, out_path)
  setwd(td)
  status <- suppressWarnings(zip(abs_out, files = paste0(name, ".npy"), flags = "-q"))
  if (!identical(as.integer(status), 0L)) stop("Failed to write npz: ", out_path)
}

sha256_prefix <- function(path, n_bytes) {
  tmp <- tempfile("sha_prefix_")
  on.exit(unlink(tmp))
  con_in <- file(path, "rb")
  on.exit(close(con_in), add = TRUE)
  raw_bytes <- readBin(con_in, "raw", n_bytes)
  stopifnot(length(raw_bytes) == n_bytes)
  con_out <- file(tmp, "wb")
  writeBin(raw_bytes, con_out)
  close(con_out)
  sub("[[:space:]].*$", "", system2("shasum", c("-a", "256", tmp), stdout = TRUE))
}

sha256_file <- function(path) {
  sub("[[:space:]].*$", "", system2("shasum", c("-a", "256", path), stdout = TRUE))
}

format_csv_row <- function(values) {
  vapply(values, function(x) {
    if (is.na(x)) return("")
    s <- as.character(x)
    if (grepl("[\",\\n\\r]", s)) {
      paste0("\"", gsub("\"", "\"\"", s, fixed = TRUE), "\"")
    } else {
      s
    }
  }, character(1L))
}

append_rows_verified <- function(csv_path, df_new, backup_dir) {
  orig_size <- as.integer(file.info(csv_path)$size)
  orig_sha <- sha256_file(csv_path)
  dir.create(backup_dir, recursive = TRUE, showWarnings = FALSE)
  backup_file <- file.path(backup_dir, paste0(basename(csv_path), ".bak"))
  if (!file.exists(backup_file)) {
    ok_cp <- file.copy(csv_path, backup_file, overwrite = FALSE)
    stopifnot(ok_cp)
  }

  hdr <- names(read.csv(csv_path, nrows = 1L, check.names = FALSE, stringsAsFactors = FALSE))
  stopifnot(identical(hdr, names(df_new)))

  con_check <- file(csv_path, "rb")
  seek(con_check, where = orig_size - 1L, origin = "start")
  last_byte <- readBin(con_check, "raw", 1L)
  close(con_check)
  needs_leading_nl <- !identical(last_byte, as.raw(0x0a))

  lines <- apply(df_new, 1L, function(r) paste(format_csv_row(r), collapse = ","))
  payload <- paste0(if (needs_leading_nl) "\n" else "", paste(lines, collapse = "\n"), "\n")

  con_app <- file(csv_path, "ab")
  writeBin(charToRaw(payload), con_app)
  close(con_app)

  after_prefix_sha <- sha256_prefix(csv_path, orig_size)
  if (!identical(orig_sha, after_prefix_sha)) {
    stop("INTEGRITY FAILURE on ", csv_path, ": prefix SHA-256 mismatch!")
  }
  list(orig_size = orig_size, orig_sha = orig_sha, new_size = as.integer(file.info(csv_path)$size), added_rows = nrow(df_new))
}

base_dir <- file.path("data", exp)
sim_csv <- file.path(base_dir, "simulation.csv")
sim_setup_csv <- file.path(base_dir, "simulation_set_up.csv")
score_csv <- file.path(base_dir, "score_matrix.csv")
pred_dir <- file.path(base_dir, "pred_data")
dir.create(pred_dir, recursive = TRUE, showWarnings = FALSE)

df_set_up <- read.csv(file.path(base_dir, "set_up.csv"), stringsAsFactors = FALSE, check.names = FALSE)
existing_sim <- read.csv(sim_csv, stringsAsFactors = FALSE, check.names = FALSE)
existing_score <- read.csv(score_csv, stringsAsFactors = FALSE, check.names = FALSE)

if (method_name %in% existing_sim$method || method_name %in% existing_score$method) {
  stop("Method '", method_name, "' already exists in ", base_dir, "; aborting to keep append strictly idempotent.")
}

existing_preds_before <- sort(list.files(pred_dir, pattern = "\\.npz$"))
pattern_filters <- setdiff(unique(existing_score$filter), "all")
parse_pattern_filter <- function(s) {
  nums <- gsub("[^0-9,]", "", s)
  as.integer(strsplit(nums, ",", fixed = TRUE)[[1L]])
}

sim_rows <- list()
sim_setup_rows <- list()
score_rows <- list()
cov_rows <- list()
new_pred_files <- character()

for (i in seq_len(nrow(df_set_up))) {
  setup_row <- df_set_up[i, , drop = FALSE]
  setup <- setup_row$set_up[1L]
  orig <- read_npz(file.path(base_dir, "original_data", paste0(setup, ".npz")))
  test <- read_npz(file.path(base_dir, "test_data", paste0(setup, ".npz")))
  bayes <- read_npz(file.path(base_dir, "bayes_data", paste0(setup, ".npz")))

  X_obs <- orig$X_obs
  M_obs <- orig$M
  y_obs <- as.numeric(orig$y)

  X_test <- test$X_obs
  M_test <- test$M
  y_test <- as.numeric(test$y)
  bayes_probs <- as.numeric(bayes$y_probs_bayes)

  brier_bayes <- mean((y_test - bayes_probs)^2)
  miscl_bayes <- 1 - mean(y_test == as.numeric(bayes_probs >= 0.5))
  mae_bayes_ref <- 0

  for (n_train in training_sizes) {
    run_time_stamp <- format(Sys.time(), "%Y-%m-%d %H:%M:%S")
    X_tr <- X_obs[seq_len(n_train), , drop = FALSE]
    M_tr <- M_obs[seq_len(n_train), , drop = FALSE]
    y_tr <- y_obs[seq_len(n_train)]

    mod <- RegLogPatByPatHybrid$new(name = method_name, k = k_val)
    t0 <- proc.time()[["elapsed"]]
    mod$fit(X_tr, M_tr, y_tr)
    t_train <- proc.time()[["elapsed"]] - t0

    t1 <- proc.time()[["elapsed"]]
    pred_probs <- as.numeric(mod$predict_probs(X_test, M_test))
    t_pred <- proc.time()[["elapsed"]] - t1
    cov <- mod$last_coverage

    stopifnot(length(pred_probs) == length(y_test), all(is.finite(pred_probs)))

    save_name <- paste0(setup, "_", method_name, "_", n_train)
    pred_path <- file.path(pred_dir, paste0(save_name, ".npz"))
    if (apply_append) {
      stopifnot(!file.exists(pred_path))
      write_npz_1d(pred_probs, "y_probs_pred", pred_path)
      new_pred_files <- c(new_pred_files, basename(pred_path))
    }

    brier_val <- mean((y_test - pred_probs)^2)
    miscl_val <- 1 - mean(y_test == as.numeric(pred_probs >= 0.5))
    mae_val <- mean(abs(bayes_probs - pred_probs))
    diag <- reliabilitydiag(preds = pred_probs, bayes = bayes_probs, y = as.integer(y_test), region.level = NA)
    cali <- summary(diag)$miscalibration
    mcb_val <- as.numeric(cali[1L])
    mcb_bayes <- as.numeric(cali[2L])

    sim_rows[[length(sim_rows) + 1L]] <- data.frame(
      set_up = setup,
      method = method_name,
      n_train = n_train,
      estimated_beta = NA_character_,
      file_name = save_name,
      running_time_train = t_train,
      running_time_pred = t_pred,
      running_datetime = run_time_stamp,
      stringsAsFactors = FALSE
    )

    sim_setup_rows[[length(sim_setup_rows) + 1L]] <- data.frame(
      set_up = setup,
      method = method_name,
      n_train = n_train,
      estimated_beta = NA_character_,
      file_name = save_name,
      running_time_train = t_train,
      running_time_pred = t_pred,
      running_datetime = run_time_stamp,
      sim = setup_row$sim[1L],
      replicate = setup_row$replicate[1L],
      n = setup_row$n[1L],
      d = setup_row$d[1L],
      corr = if ("corr" %in% names(setup_row)) setup_row$corr[1L] else NA,
      prop_NA = setup_row$prop_NA[1L],
      true_beta = setup_row$true_beta[1L],
      true_intercept = if ("true_intercept" %in% names(setup_row)) setup_row$true_intercept[1L] else 0.0,
      center_X = if ("center_X" %in% names(setup_row)) setup_row$center_X[1L] else NA,
      pred_beta = NA_character_,
      pred_intercept = NA_real_,
      angular_error = NA_real_,
      mse_error = NA_real_,
      angular_error_with_intercept = NA_real_,
      mse_error_with_intercept = NA_real_,
      stringsAsFactors = FALSE
    )

    add_score <- function(metric, score, bayes_adj, filt = "all") {
      score_rows[[length(score_rows) + 1L]] <<- data.frame(
        exp = exp,
        set_up = setup,
        method = method_name,
        n_train = n_train,
        bayes_adj = if (bayes_adj) "True" else "False",
        metric = metric,
        score = score,
        filter = filt,
        stringsAsFactors = FALSE
      )
    }

    add_score("brier", brier_val, FALSE)
    add_score("brier", brier_val - brier_bayes, TRUE)
    add_score("misclassification", miscl_val, FALSE)
    add_score("misclassification", miscl_val - miscl_bayes, TRUE)
    add_score("mae_bayes", mae_val, FALSE)
    add_score("mae_bayes", mae_val - mae_bayes_ref, TRUE)
    add_score("calibration", mcb_val, FALSE)
    add_score("calibration", mcb_val - mcb_bayes, TRUE)
    add_score("running_time_train", t_train, FALSE)
    add_score("running_time_pred", t_pred, FALSE)

    for (pf in pattern_filters) {
      pat <- parse_pattern_filter(pf)
      idx <- which(apply(M_test, 1L, function(r) all(as.integer(r) == pat)))
      if (length(idx) > 0L) {
        mae_p <- mean(abs(bayes_probs[idx] - pred_probs[idx]))
        add_score("mae_bayes", mae_p, FALSE, pf)
        add_score("mae_bayes", mae_p, TRUE, pf)
      }
    }

    cov_rows[[length(cov_rows) + 1L]] <- data.frame(
      exp = exp,
      set_up = setup,
      method = method_name,
      k = k_val,
      n_train = n_train,
      coverage = cov,
      miscl_adj = miscl_val - miscl_bayes,
      mae_bayes = mae_val,
      mcb_adj = mcb_val - mcb_bayes,
      brier_adj = brier_val - brier_bayes,
      t_train = t_train,
      t_pred = t_pred,
      stringsAsFactors = FALSE
    )
  }
}

df_sim_new <- do.call(rbind, sim_rows)
df_sim_setup_new <- do.call(rbind, sim_setup_rows)
df_score_new <- do.call(rbind, score_rows)
df_cov <- do.call(rbind, cov_rows)

sim_setup_cols <- names(read.csv(sim_setup_csv, nrows = 1L, check.names = FALSE, stringsAsFactors = FALSE))
df_sim_setup_new <- df_sim_setup_new[, sim_setup_cols, drop = FALSE]

audit_dir <- file.path(backup_root, exp)
dir.create(audit_dir, recursive = TRUE, showWarnings = FALSE)
write.csv(df_cov, file.path(audit_dir, paste0(method_name, "_coverage_and_scores.csv")), row.names = FALSE)

cat(sprintf("\n=== %s: %s (k=%g) summary across 10 replicates ===\n", exp, method_name, k_val))
summary_tbl <- aggregate(cbind(coverage, miscl_adj, mae_bayes, mcb_adj, brier_adj, t_train) ~ n_train, data = df_cov, FUN = mean)
print(summary_tbl, digits = 4, row.names = FALSE)

if (apply_append) {
  cat("\nAppending strictly to CSVs with byte-for-byte SHA-256 prefix verification...\n")
  r1 <- append_rows_verified(sim_csv, df_sim_new, audit_dir)
  r2 <- append_rows_verified(sim_setup_csv, df_sim_setup_new, audit_dir)
  r3 <- append_rows_verified(score_csv, df_score_new, audit_dir)

  existing_preds_after <- sort(list.files(pred_dir, pattern = "\\.npz$"))
  stopifnot(all(existing_preds_before %in% existing_preds_after))
  stopifnot(identical(setdiff(existing_preds_after, existing_preds_before), sort(new_pred_files)))

  cat(sprintf("  simulation.csv        : prefix SHA-256 VERIFIED (%s), +%d rows (%d -> %d bytes)\n", r1$orig_sha, r1$added_rows, r1$orig_size, r1$new_size))
  cat(sprintf("  simulation_set_up.csv : prefix SHA-256 VERIFIED (%s), +%d rows (%d -> %d bytes)\n", r2$orig_sha, r2$added_rows, r2$orig_size, r2$new_size))
  cat(sprintf("  score_matrix.csv      : prefix SHA-256 VERIFIED (%s), +%d rows (%d -> %d bytes)\n", r3$orig_sha, r3$added_rows, r3$orig_size, r3$new_size))
  cat(sprintf("  pred_data/            : %d pre-existing files UNTOUCHED, +%d new %s files written\n", length(existing_preds_before), length(new_pred_files), method_name))
} else {
  cat("\nDRY-RUN ONLY (--apply=false): no files in data/", exp, " were modified.\n", sep = "")
}
