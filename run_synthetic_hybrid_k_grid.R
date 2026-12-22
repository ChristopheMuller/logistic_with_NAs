local_renv_lib <- "renv/library/macos/R-4.5/aarch64-apple-darwin20"
if (dir.exists(local_renv_lib)) {
  .libPaths(c(local_renv_lib, .libPaths()))
}

args <- commandArgs(trailingOnly = TRUE)
option <- function(name, default) {
  hit <- args[startsWith(args, paste0("--", name, "="))]
  if (length(hit)) sub(paste0("^--", name, "="), "", tail(hit, 1L)) else default
}

out_dir <- option("out-dir", file.path("tables_and_figures", "synthetic_hybrid"))
out_csv <- file.path(out_dir, "synthetic_hybrid_k_grid.csv")
verify_k3 <- identical(tolower(option("verify", "true")), "true")

exps <- c("SimMCAR", "SimMAR", "SimMNAR", "SimNL", "SimNLMNAR")
training_sizes <- c(100L, 500L, 1000L, 5000L, 10000L, 50000L)
k_grid <- c(0, 0.5, 1, 2, 3, 4, 5, 7, 10, 15, 20, 30, 50, Inf)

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

auc_fast <- function(y, p) {
  r <- rank(p)
  n1 <- sum(y == 1)
  n0 <- sum(y == 0)
  (sum(r[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}

out_rows <- list()

for (exp in exps) {
  base_dir <- file.path("data", exp)
  df_set_up <- read.csv(file.path(base_dir, "set_up.csv"), stringsAsFactors = FALSE, check.names = FALSE)
  for (i in seq_len(nrow(df_set_up))) {
    setup <- df_set_up$set_up[i]
    rep_id <- as.integer(round(as.numeric(df_set_up$replicate[i])))
    orig <- read_npz(file.path(base_dir, "original_data", paste0(setup, ".npz")))
    test <- read_npz(file.path(base_dir, "test_data", paste0(setup, ".npz")))
    bayes <- read_npz(file.path(base_dir, "bayes_data", paste0(setup, ".npz")))

    X_obs <- orig$X_obs
    M_obs <- matrix(as.logical(orig$M), nrow = nrow(orig$X_obs), ncol = ncol(orig$X_obs))
    y_obs <- as.numeric(orig$y)

    X_test <- test$X_obs
    M_test <- matrix(as.logical(test$M), nrow = nrow(test$X_obs), ncol = ncol(test$X_obs))
    y_test <- as.numeric(test$y)
    bayes_probs <- as.numeric(bayes$y_probs_bayes)

    X_te_df <- as.data.frame(X_test)
    names(X_te_df) <- paste0("feature_", seq_len(ncol(X_te_df)))
    for (j in seq_len(ncol(X_te_df))) {
      if (any(M_test[, j])) X_te_df[[j]][M_test[, j]] <- NA_real_
    }
    te_keys <- apply(M_test, 1L, function(r) paste(as.integer(r), collapse = "_"))

    for (n_train in training_sizes) {
      X_tr <- X_obs[seq_len(n_train), , drop = FALSE]
      M_tr <- M_obs[seq_len(n_train), , drop = FALSE]
      y_tr <- y_obs[seq_len(n_train)]
      def_prob <- mean(y_tr, na.rm = TRUE)

      X_tr_df <- as.data.frame(X_tr)
      names(X_tr_df) <- paste0("feature_", seq_len(ncol(X_tr_df)))
      for (j in seq_len(ncol(X_tr_df))) {
        if (any(M_tr[, j])) X_tr_df[[j]][M_tr[, j]] <- NA_real_
      }

      X_pool_tr <- X_tr_df
      X_pool_te <- X_te_df
      keep_pool <- logical(ncol(X_pool_tr))
      for (j in seq_len(ncol(X_pool_tr))) {
        known <- X_pool_tr[[j]][!is.na(X_pool_tr[[j]])]
        if (length(known) > 0L) {
          mu <- mean(known)
          if (any(is.na(X_pool_tr[[j]]))) X_pool_tr[[j]][is.na(X_pool_tr[[j]])] <- mu
          if (any(is.na(X_pool_te[[j]]))) X_pool_te[[j]][is.na(X_pool_te[[j]])] <- mu
          keep_pool[j] <- length(unique(X_pool_tr[[j]])) > 1L
        }
      }
      pool_cols <- names(X_pool_tr)[keep_pool]
      pool_fit <- tryCatch(
        suppressWarnings(
          if (length(pool_cols)) {
            glm(.outcome ~ ., data = cbind(X_pool_tr[, pool_cols, drop = FALSE], .outcome = y_tr), family = binomial())
          } else {
            glm(.outcome ~ 1, data = data.frame(.outcome = y_tr), family = binomial())
          }
        ),
        error = function(e) NULL
      )
      pooled_probs <- if (is.null(pool_fit)) {
        rep(def_prob, length(y_test))
      } else {
        tryCatch(
          as.numeric(suppressWarnings(predict(pool_fit, newdata = X_pool_te[, pool_cols, drop = FALSE], type = "response", na.action = na.pass))),
          error = function(e) rep(def_prob, length(y_test))
        )
      }
      pooled_probs[!is.finite(pooled_probs)] <- def_prob

      tr_keys <- apply(M_tr, 1L, function(r) paste(as.integer(r), collapse = "_"))
      n_pat_tr <- length(unique(tr_keys))

      spec_probs <- rep(NA_real_, length(y_test))
      spec_ratio <- rep(NA_real_, length(y_test))

      for (key in unique(tr_keys)) {
        tr_idx <- which(tr_keys == key)
        te_idx <- which(te_keys == key)
        if (!length(te_idx)) next
        obs <- !M_tr[tr_idx[1L], ]
        if (!any(obs)) next
        yp <- y_tr[tr_idx]
        if (length(unique(yp)) < 2L) next
        xp <- X_tr_df[tr_idx, obs, drop = FALSE]
        keep_c <- vapply(xp, function(z) length(unique(z[!is.na(z)])) > 1L, logical(1))
        xp <- droplevels(xp[, keep_c, drop = FALSE])
        p_m <- tryCatch(
          if (ncol(xp)) ncol(model.matrix(~ ., xp)) else 1L,
          error = function(e) NA_integer_
        )
        if (is.na(p_m)) next
        ratio <- length(tr_idx) / p_m
        fit_m <- tryCatch(
          suppressWarnings(
            if (ncol(xp)) {
              glm(.outcome ~ ., data = cbind(xp, .outcome = yp), family = binomial())
            } else {
              glm(.outcome ~ 1, data = data.frame(.outcome = yp), family = binomial())
            }
          ),
          error = function(e) NULL
        )
        if (!is.null(fit_m)) {
          xt <- X_te_df[te_idx, names(xp), drop = FALSE]
          pr <- tryCatch(
            as.numeric(suppressWarnings(predict(fit_m, newdata = xt, type = "response", na.action = na.pass))),
            error = function(e) rep(NA_real_, length(te_idx))
          )
          ok <- is.finite(pr)
          if (any(ok)) {
            spec_probs[te_idx[ok]] <- pr[ok]
            spec_ratio[te_idx[ok]] <- ratio
          }
        }
      }

      auc_base <- auc_fast(y_test, pooled_probs)
      brier_base <- mean((y_test - pooled_probs)^2)
      miscl_base <- 1 - mean(y_test == as.numeric(pooled_probs >= 0.5))
      mae_base <- mean(abs(bayes_probs - pooled_probs))

      for (kv in k_grid) {
        use_spec <- !is.infinite(kv) & is.finite(spec_probs) & (spec_ratio >= kv)
        p <- pooled_probs
        if (any(use_spec)) p[use_spec] <- spec_probs[use_spec]
        auc_v <- auc_fast(y_test, p)
        brier_v <- mean((y_test - p)^2)
        miscl_v <- 1 - mean(y_test == as.numeric(p >= 0.5))
        mae_v <- mean(abs(bayes_probs - p))
        out_rows[[length(out_rows) + 1L]] <- data.frame(
          exp = exp,
          rep = rep_id,
          set_up = setup,
          n_train = n_train,
          n_patterns_train = n_pat_tr,
          k = kv,
          AUC = auc_v,
          AUC_base = auc_base,
          dAUC = auc_v - auc_base,
          Brier = brier_v,
          Brier_base = brier_base,
          dBrier = brier_v - brier_base,
          Misclass = miscl_v,
          Misclass_base = miscl_base,
          dMisclass = miscl_v - miscl_base,
          MAE_bayes = mae_v,
          MAE_bayes_base = mae_base,
          dMAE_bayes = mae_v - mae_base,
          Coverage = mean(use_spec),
          stringsAsFactors = FALSE
        )
      }
    }
  }
}

res <- do.call(rbind, out_rows)
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
write.csv(res, out_csv, row.names = FALSE)
cat(sprintf("Wrote %d rows to %s\n", nrow(res), out_csv))

if (verify_k3) {
  saved_targets <- list(
    list(k = 3, method = "PbP.Hybrid"),
    list(k = 5, method = "PbP.Hybrid.k5")
  )
  for (tgt in saved_targets) {
    sub_all <- res[res$k == tgt$k, ]
    max_brier_diff <- 0
    max_miscl_diff <- 0
    max_mae_diff <- 0
    n_checked <- 0L
    for (exp in exps) {
      sm_path <- file.path("data", exp, "score_matrix.csv")
      if (!file.exists(sm_path)) next
      sm <- read.csv(sm_path, stringsAsFactors = FALSE, check.names = FALSE)
      sm_h <- sm[sm$method == tgt$method & sm$filter == "all" & tolower(as.character(sm$bayes_adj)) == "false", ]
      if (!nrow(sm_h)) next
      sub_exp <- sub_all[sub_all$exp == exp, ]
      for (metric_col in c("brier", "misclassification", "mae_bayes")) {
        m_df <- sm_h[sm_h$metric == metric_col, c("set_up", "n_train", "score")]
        m_df$n_train <- as.integer(round(as.numeric(m_df$n_train)))
        m_df$score <- as.numeric(m_df$score)
        local_col <- switch(metric_col, brier = "Brier", misclassification = "Misclass", mae_bayes = "MAE_bayes")
        mg <- merge(sub_exp[, c("set_up", "n_train", local_col)], m_df, by = c("set_up", "n_train"))
        diff_v <- max(abs(mg[[local_col]] - mg$score))
        if (metric_col == "brier") max_brier_diff <- max(max_brier_diff, diff_v)
        if (metric_col == "misclassification") max_miscl_diff <- max(max_miscl_diff, diff_v)
        if (metric_col == "mae_bayes") max_mae_diff <- max(max_mae_diff, diff_v)
        n_checked <- n_checked + nrow(mg)
      }
    }
    if (n_checked > 0L) {
      cat(sprintf("Verification vs saved %s (k=%g) across %d cells: max_diff Brier=%.2e, Misclass=%.2e, MAE_bayes=%.2e\n",
                  tgt$method, tgt$k, n_checked, max_brier_diff, max_miscl_diff, max_mae_diff))
      stopifnot(max_brier_diff < 1e-7, max_miscl_diff < 1e-7, max_mae_diff < 1e-7)
    }
  }
}
