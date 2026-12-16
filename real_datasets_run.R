local_renv_lib <- "renv/library/macos/R-4.5/aarch64-apple-darwin20"
if (dir.exists(local_renv_lib)) {
  .libPaths(c(local_renv_lib, .libPaths()))
}

parse_cli_args <- function(args) {
  opts <- list(
    datasets = "all",
    methods = "all",
    folds = 15L,
    workers = max(1L, min(8L, parallel::detectCores() - 2L)),
    k = 3,
    out = "real_datasets_results",
    overwrite = FALSE,
    aggregate_only = FALSE
  )
  for (a in args) {
    if (!startsWith(a, "--") || !grepl("=", a, fixed = TRUE)) next
    kv <- strsplit(sub("^--", "", a), "=", fixed = TRUE)[[1]]
    key <- gsub("-", "_", kv[1], fixed = TRUE)
    val <- paste(kv[-1], collapse = "=")
    if (key %in% c("folds", "workers")) {
      opts[[key]] <- as.integer(val)
    } else if (key == "k") {
      opts[[key]] <- as.numeric(val)
    } else if (key %in% c("overwrite", "aggregate_only")) {
      opts[[key]] <- tolower(val) %in% c("true", "1", "yes", "t")
    } else if (key %in% names(opts)) {
      opts[[key]] <- val
    } else {
      stop(sprintf("Unknown argument: --%s", kv[1]))
    }
  }
  stopifnot(opts$folds >= 1L, opts$workers >= 1L)
  opts
}

get_dataset_registry <- function() {
  list(
    sleep           = list(source = "real",     file = "real_datasets/benchmark/sleep.RDS",                               var = "Danger",     value = 2),
    labor           = list(source = "tabzilla", file = "real_datasets/tabzilla/openml__labor__4.rds",                     var = "target",     value = 0),
    airquality      = list(source = "real",     file = "real_datasets/benchmark/airquality.RDS",                          var = "Wind",       value = 9.7),
    hepatitis       = list(source = "tabzilla", file = "real_datasets/tabzilla/openml__hepatitis__54.rds",                var = "target",     value = 0),
    autos           = list(source = "tabzilla", file = "real_datasets/tabzilla/openml__autos__9.rds",                     var = "target",     value = 0),
    SBS5242         = list(source = "real",     file = "real_datasets/benchmark/SBS5242.RDS",                             var = "USB",        value = 4.779415),
    `heart-h`       = list(source = "tabzilla", file = "real_datasets/tabzilla/openml__heart-h__50.rds",                  var = "target",     value = 0),
    colic           = list(source = "real",     file = "real_datasets/benchmark/colic.RDS",                               var = "outcome",    value = 2),
    pulplignin      = list(source = "real",     file = "real_datasets/benchmark/pulplignin.RDS",                          var = "Y.Kappa",    value = 20.74),
    `heart-c`       = list(source = "tabzilla", file = "real_datasets/tabzilla/openml__heart-c__48.rds",                  var = "target",     value = 0),
    Ozone           = list(source = "real",     file = "real_datasets/benchmark/Ozone.RDS",                               var = "V13",        value = 110),
    dermatology     = list(source = "tabzilla", file = "real_datasets/tabzilla/openml__dermatology__35.rds",              var = "target",     value = 0),
    pbc             = list(source = "tabzilla", file = "real_datasets/tabzilla/openml__pbc__4850.rds",                    var = "target",     value = 0),
    debt            = list(source = "real",     file = "real_datasets/benchmark/debt.RDS",                                var = "prodebt",    value = 3.24),
    housevotes84    = list(source = "real",     file = "real_datasets/benchmark/housevotes84.RDS",                        var = "Class",      value = 1),
    irish           = list(source = "tabzilla", file = "real_datasets/tabzilla/openml__irish__3543.rds",                  var = "target",     value = 0),
    meta            = list(source = "tabzilla", file = "real_datasets/tabzilla/openml__meta__4729.rds",                   var = "target",     value = 0),
    `cylinder-bands`= list(source = "tabzilla", file = "real_datasets/tabzilla/openml__cylinder-bands__14954.rds",        var = "target",     value = 0),
    soybean         = list(source = "real",     file = "real_datasets/benchmark/soybean.RDS",                             var = "Class",      value = 7),
    `credit-approval` = list(source = "tabzilla", file = "real_datasets/tabzilla/openml__credit-approval__29.rds",        var = "target",     value = 0),
    `breast-w`      = list(source = "tabzilla", file = "real_datasets/tabzilla/openml__breast-w__15.rds",                 var = "target",     value = 0),
    oceanbuoys      = list(source = "real",     file = "real_datasets/benchmark/oceanbuoys.RDS",                          var = "wind_ns",    value = 2.9),
    eucalyptus      = list(source = "tabzilla", file = "real_datasets/tabzilla/openml__eucalyptus__2079.rds",             var = "target",     value = 0),
    boys            = list(source = "real",     file = "real_datasets/benchmark/boys.RDS",                                var = "age",        value = 10.5045),
    diabetes        = list(source = "real",     file = "real_datasets/benchmark/diabetes.RDS",                            var = "Class",      value = 0),
    walking         = list(source = "real",     file = "real_datasets/benchmark/walking.RDS",                             var = "sex",        value = 1),
    globwarm        = list(source = "real",     file = "real_datasets/benchmark/globwarm.RDS",                            var = "chesapeake", value = -0.48),
    MiceProtein     = list(source = "tabzilla", file = "real_datasets/tabzilla/openml__MiceProtein__146800.rds",          var = "target",     value = 0),
    vnf             = list(source = "real",     file = "real_datasets/benchmark/vnf.RDS",                                 var = "Q8.1",       value = 1),
    popmis          = list(source = "real",     file = "real_datasets/benchmark/popmis.RDS",                              var = "teachpop",   value = 4),
    selfreport      = list(source = "real",     file = "real_datasets/benchmark/selfreport.RDS",                          var = "sex",        value = 1.5),
    cjs             = list(source = "tabzilla", file = "real_datasets/tabzilla/openml__cjs__14967.rds",                   var = "target",     value = 0),
    sick            = list(source = "tabzilla", file = "real_datasets/tabzilla/openml__sick__3021.rds",                   var = "target",     value = 0),
    tbc             = list(source = "real",     file = "real_datasets/benchmark/tbc.RDS",                                 var = "sex",        value = 1),
    pedestrian      = list(source = "real",     file = "real_datasets/benchmark/pedestrian.RDS",                          var = "sensor_id",  value = 10)
  )
}

resolve_datasets <- function(spec_str, registry) {
  all_names <- names(registry)
  small10 <- c("sleep", "labor", "airquality", "hepatitis", "autos",
               "SBS5242", "heart-h", "heart-c", "housevotes84", "irish")
  large9 <- c("globwarm", "MiceProtein", "vnf", "popmis", "selfreport",
              "cjs", "sick", "tbc", "pedestrian")
  medium16 <- setdiff(all_names, c(small10, large9))
  presets <- list(
    all = all_names,
    small10 = small10,
    medium16 = medium16,
    large9 = large9,
    remaining25 = setdiff(all_names, small10),
    real19 = all_names[vapply(registry, function(x) x$source == "real", logical(1))],
    tabzilla16 = all_names[vapply(registry, function(x) x$source == "tabzilla", logical(1))]
  )
  tokens <- trimws(strsplit(spec_str, ",", fixed = TRUE)[[1]])
  tokens <- tokens[nzchar(tokens)]
  selected <- character()
  for (tok in tokens) {
    if (tok %in% names(presets)) {
      selected <- c(selected, presets[[tok]])
    } else if (tok %in% all_names) {
      selected <- c(selected, tok)
    } else {
      stop(sprintf("Unknown dataset or group: '%s'. Available groups: %s",
                   tok, paste(names(presets), collapse = ", ")))
    }
  }
  unique(selected)
}

resolve_methods <- function(spec_str) {
  fast <- c("Mean.IMP", "Mean.IMP.M", "05.IMP", "05.IMP.M", "PbP", "PbP.Hybrid")
  mice_pmm <- c("MICE.10.IMP", "MICE.10.IMP.M", "MICE.10.Y.M.IMP", "MICE.10.Y.M.IMP.M")
  mice_rf <- c("MICE.RF.10.IMP", "MICE.RF.10.IMP.M", "MICE.RF.10.Y.M.IMP", "MICE.RF.10.Y.M.IMP.M")
  all_methods <- c("Mean.IMP", "Mean.IMP.M", "05.IMP", "05.IMP.M", "SAEM",
                   "PbP", "PbP.Hybrid", mice_pmm, mice_rf)
  presets <- list(
    all = all_methods,
    fast = fast,
    saem = "SAEM",
    non_mice = c("Mean.IMP", "Mean.IMP.M", "05.IMP", "05.IMP.M", "SAEM", "PbP", "PbP.Hybrid"),
    mice_pmm = mice_pmm,
    mice_rf = mice_rf,
    mice = c(mice_pmm, mice_rf)
  )
  tokens <- trimws(strsplit(spec_str, ",", fixed = TRUE)[[1]])
  tokens <- tokens[nzchar(tokens)]
  selected <- character()
  for (tok in tokens) {
    if (tok %in% names(presets)) {
      selected <- c(selected, presets[[tok]])
    } else if (tok %in% all_methods) {
      selected <- c(selected, tok)
    } else {
      stop(sprintf("Unknown method or group: '%s'. Available groups: %s",
                   tok, paste(names(presets), collapse = ", ")))
    }
  }
  unique(selected)
}

load_clean_dataset <- function(name, spec) {
  raw <- as.data.frame(readRDS(spec$file))
  y_raw <- raw[[spec$var]]
  keep_rows <- !is.na(y_raw)
  df <- raw[keep_rows, , drop = FALSE]
  rownames(df) <- NULL
  y <- as.integer(as.numeric(df[[spec$var]]) <= spec$value)
  X <- df[, setdiff(names(df), spec$var), drop = FALSE]
  orig_names <- names(X)
  for (j in seq_along(X)) {
    col <- X[[j]]
    if (is.logical(col)) {
      X[[j]] <- as.numeric(col)
    } else if (is.character(col) || is.factor(col)) {
      vals <- as.character(col)
      levs <- sort(unique(vals[!is.na(vals)]))
      X[[j]] <- factor(vals, levels = levs, ordered = FALSE)
    } else {
      X[[j]] <- as.numeric(col)
    }
  }
  names(X) <- paste0("f", seq_along(X))
  M <- is.na(X)
  pat_keys <- apply(M, 1L, function(r) paste0(as.integer(r), collapse = ""))
  list(
    name = name,
    source = spec$source,
    file = spec$file,
    md5 = unname(tools::md5sum(spec$file)),
    X = X,
    y = y,
    orig_names = orig_names,
    N = nrow(X),
    d = ncol(X),
    n_num = sum(vapply(X, is.numeric, logical(1))),
    n_fac = sum(vapply(X, is.factor, logical(1))),
    n_patterns = length(unique(pat_keys)),
    pct_missing = mean(M) * 100,
    pos_rate = mean(y)
  )
}

get_or_create_splits <- function(ds, n_folds, splits_dir) {
  dir.create(splits_dir, recursive = TRUE, showWarnings = FALSE)
  sp_path <- file.path(splits_dir, paste0(ds$name, ".rds"))
  if (file.exists(sp_path)) {
    sp <- readRDS(sp_path)
    if (identical(sp$md5, ds$md5) && sp$N == ds$N && length(sp$folds) >= n_folds) {
      return(sp)
    }
  }
  seed_base <- sum(utf8ToInt(ds$name)) * 1009L + 17L
  n <- ds$N
  n_test <- max(2L, as.integer(floor(0.2 * n)))
  folds <- vector("list", n_folds)
  for (fold in seq_len(n_folds)) {
    attempt <- 0L
    repeat {
      attempt <- attempt + 1L
      set.seed(seed_base + fold * 100L + attempt)
      test_idx <- sort(sample.int(n, size = n_test, replace = FALSE))
      train_idx <- setdiff(seq_len(n), test_idx)
      if (length(unique(ds$y[train_idx])) == 2L && length(unique(ds$y[test_idx])) == 2L) {
        break
      }
      if (attempt >= 200L) {
        stop(sprintf("Failed to sample valid 2-class split for %s fold %d", ds$name, fold))
      }
    }
    folds[[fold]] <- list(fold = fold, train_idx = train_idx, test_idx = test_idx)
  }
  sp <- list(name = ds$name, md5 = ds$md5, N = ds$N, seed_base = seed_base, folds = folds)
  saveRDS(sp, sp_path)
  sp
}

prepare_fold_data <- function(X, y, train_idx, test_idx) {
  x_tr <- X[train_idx, , drop = FALSE]
  x_te <- X[test_idx, , drop = FALSE]
  rownames(x_tr) <- NULL
  rownames(x_te) <- NULL
  for (j in seq_along(x_tr)) {
    if (is.factor(x_tr[[j]])) {
      tr_vals <- as.character(x_tr[[j]])
      te_vals <- as.character(x_te[[j]])
      levs <- sort(unique(tr_vals[!is.na(tr_vals)]))
      x_tr[[j]] <- factor(tr_vals, levels = levs, ordered = FALSE)
      x_te[[j]] <- factor(te_vals, levels = levs, ordered = FALSE)
    }
  }
  list(
    x_train = x_tr,
    x_test = x_te,
    y_train = y[train_idx],
    y_test = y[test_idx],
    m_train = is.na(x_tr),
    m_test = is.na(x_te),
    cat_var = vapply(x_tr, is.factor, logical(1))
  )
}

pattern_keys <- function(m_mat) {
  apply(m_mat, 1L, function(r) paste0(as.integer(r), collapse = ""))
}

auc_fixed <- function(y, prob) {
  n1 <- sum(y == 1L)
  n0 <- sum(y == 0L)
  if (!n1 || !n0 || any(!is.finite(prob))) return(NA_real_)
  (sum(rank(prob, ties.method = "average")[y == 1L]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}

compute_metrics <- function(y_true, prob) {
  prob <- pmin(pmax(as.numeric(prob), 0), 1)
  auc_val <- auc_fixed(y_true, prob)
  brier_val <- mean((prob - y_true)^2)
  mis_val <- mean((prob >= 0.5) != (y_true == 1L))
  mcb_val <- tryCatch({
    rd <- suppressWarnings(reliabilitydiag::reliabilitydiag(x = prob, y = y_true, region.level = NA))
    as.numeric(summary(rd)$miscalibration[1L])
  }, error = function(e) NA_real_)
  list(AUC = auc_val, Brier = brier_val, Misclass = mis_val, Calibration = mcb_val)
}

fit_glm_safe <- function(x_df, y_vec) {
  warnings_vec <- character()
  fit <- tryCatch(withCallingHandlers({
    if (ncol(x_df) > 0L) {
      glm(.outcome ~ ., data = cbind(x_df, .outcome = as.numeric(y_vec)), family = binomial())
    } else {
      glm(.outcome ~ 1, data = data.frame(.outcome = as.numeric(y_vec)), family = binomial())
    }
  }, warning = function(w) {
    warnings_vec <<- c(warnings_vec, conditionMessage(w))
    invokeRestart("muffleWarning")
  }), error = function(e) e)
  list(fit = fit, warnings = paste(unique(warnings_vec), collapse = " | "))
}

predict_glm_safe <- function(fit, x_df) {
  warnings_vec <- character()
  prob <- tryCatch(withCallingHandlers(
    as.numeric(predict(fit, newdata = x_df, type = "response")),
    warning = function(w) {
      warnings_vec <<- c(warnings_vec, conditionMessage(w))
      invokeRestart("muffleWarning")
    }), error = function(e) e)
  list(prob = prob, warnings = paste(unique(warnings_vec), collapse = " | "))
}

impute_train_mean_mode <- function(x_tr, x_te) {
  dropped <- character()
  for (nm in names(x_tr)) {
    col_tr <- x_tr[[nm]]
    known <- col_tr[!is.na(col_tr)]
    if (!length(known)) {
      dropped <- c(dropped, nm)
      next
    }
    if (is.numeric(col_tr)) {
      val <- mean(known)
      x_tr[[nm]][is.na(col_tr)] <- val
      x_te[[nm]][is.na(x_te[[nm]])] <- val
      if (length(unique(x_tr[[nm]])) <= 1L) dropped <- c(dropped, nm)
    } else {
      levs <- sort(unique(as.character(known)))
      mode_val <- levs[which.max(tabulate(match(as.character(known), levs)))]
      tr_chr <- as.character(col_tr)
      te_chr <- as.character(x_te[[nm]])
      tr_chr[is.na(tr_chr)] <- mode_val
      te_chr[is.na(te_chr) | !(te_chr %in% levs)] <- mode_val
      x_tr[[nm]] <- factor(tr_chr, levels = levs, ordered = FALSE)
      x_te[[nm]] <- factor(te_chr, levels = levs, ordered = FALSE)
      if (length(unique(tr_chr)) <= 1L) dropped <- c(dropped, nm)
    }
  }
  keep <- setdiff(names(x_tr), dropped)
  list(
    train = droplevels(x_tr[, keep, drop = FALSE]),
    test = x_te[, keep, drop = FALSE],
    dropped = dropped
  )
}

build_mask_df <- function(m_tr, m_te) {
  if (ncol(m_tr) == 0L) {
    return(list(train = data.frame(row.names = seq_len(nrow(m_tr))),
                test = data.frame(row.names = seq_len(nrow(m_te)))))
  }
  keep <- apply(m_tr, 2L, function(z) any(z) && any(!z))
  if (!any(keep)) {
    return(list(train = data.frame(row.names = seq_len(nrow(m_tr))),
                test = data.frame(row.names = seq_len(nrow(m_te)))))
  }
  idx <- which(keep)
  tr_mat <- matrix(as.numeric(m_tr[, idx, drop = FALSE]), nrow = nrow(m_tr), ncol = length(idx))
  col_keys <- apply(tr_mat, 2L, paste0, collapse = "")
  uniq <- !duplicated(col_keys)
  idx <- idx[uniq]
  tr_df <- as.data.frame(tr_mat[, uniq, drop = FALSE])
  te_df <- as.data.frame(matrix(as.numeric(m_te[, idx, drop = FALSE]), nrow = nrow(m_te), ncol = length(idx)))
  names(tr_df) <- names(te_df) <- paste0("M", idx)
  list(train = tr_df, test = te_df)
}

run_mean_imp <- function(fd, use_mask = FALSE) {
  base_prob <- mean(fd$y_train)
  imp <- impute_train_mean_mode(fd$x_train, fd$x_test)
  tr_df <- imp$train
  te_df <- imp$test
  if (use_mask) {
    md <- build_mask_df(fd$m_train, fd$m_test)
    if (ncol(md$train) > 0L) {
      tr_df <- cbind(tr_df, md$train)
      te_df <- cbind(te_df, md$test)
    }
  }
  res <- fit_glm_safe(tr_df, fd$y_train)
  if (inherits(res$fit, "error")) {
    return(list(probs = rep(base_prob, nrow(fd$x_test)), status = "fit_error",
                message = conditionMessage(res$fit), fallback_frac = 1))
  }
  pr <- predict_glm_safe(res$fit, te_df)
  if (inherits(pr$prob, "error")) {
    return(list(probs = rep(base_prob, nrow(fd$x_test)), status = "predict_error",
                message = conditionMessage(pr$prob), fallback_frac = 1))
  }
  probs <- pr$prob
  bad <- !is.finite(probs) | probs < 0 | probs > 1
  if (any(bad)) probs[bad] <- base_prob
  all_miss <- rowSums(fd$m_test) == ncol(fd$m_test)
  if (any(all_miss)) probs[all_miss] <- base_prob
  list(probs = probs, status = if (any(bad)) "partial_fallback" else "ok",
       message = "", fallback_frac = mean(bad | all_miss))
}

run_const_imp <- function(fd, fill_value = 0.5, use_mask = FALSE) {
  base_prob <- mean(fd$y_train)
  num_cols <- which(!fd$cat_var)
  if (!length(num_cols)) {
    return(list(probs = rep(base_prob, nrow(fd$x_test)), status = "no_numeric_features",
                message = "", fallback_frac = 1))
  }
  x_tr <- fd$x_train[, num_cols, drop = FALSE]
  x_te <- fd$x_test[, num_cols, drop = FALSE]
  m_tr <- fd$m_train[, num_cols, drop = FALSE]
  m_te <- fd$m_test[, num_cols, drop = FALSE]
  for (nm in names(x_tr)) {
    x_tr[[nm]][is.na(x_tr[[nm]])] <- fill_value
    x_te[[nm]][is.na(x_te[[nm]])] <- fill_value
  }
  keep <- vapply(x_tr, function(z) length(unique(z)) > 1L, logical(1))
  tr_df <- x_tr[, keep, drop = FALSE]
  te_df <- x_te[, keep, drop = FALSE]
  if (use_mask) {
    md <- build_mask_df(m_tr, m_te)
    if (ncol(md$train) > 0L) {
      tr_df <- cbind(tr_df, md$train)
      te_df <- cbind(te_df, md$test)
    }
  }
  res <- fit_glm_safe(tr_df, fd$y_train)
  if (inherits(res$fit, "error")) {
    return(list(probs = rep(base_prob, nrow(x_te)), status = "fit_error",
                message = conditionMessage(res$fit), fallback_frac = 1))
  }
  pr <- predict_glm_safe(res$fit, te_df)
  if (inherits(pr$prob, "error")) {
    return(list(probs = rep(base_prob, nrow(x_te)), status = "predict_error",
                message = conditionMessage(pr$prob), fallback_frac = 1))
  }
  probs <- pr$prob
  bad <- !is.finite(probs) | probs < 0 | probs > 1
  if (any(bad)) probs[bad] <- base_prob
  all_miss <- rowSums(m_te) == ncol(m_te)
  if (any(all_miss)) probs[all_miss] <- base_prob
  list(probs = probs, status = if (any(bad)) "partial_fallback" else "ok",
       message = "", fallback_frac = mean(bad | all_miss))
}

run_saem <- function(fd, seed) {
  base_prob <- mean(fd$y_train)
  num_cols <- which(!fd$cat_var)
  if (!length(num_cols)) {
    return(list(probs = rep(base_prob, nrow(fd$x_test)), status = "no_numeric_features",
                message = "", fallback_frac = 1))
  }
  x_tr <- fd$x_train[, num_cols, drop = FALSE]
  x_te <- fd$x_test[, num_cols, drop = FALSE]
  keep <- vapply(x_tr, function(z) length(unique(z[!is.na(z)])) > 1L, logical(1))
  x_tr <- x_tr[, keep, drop = FALSE]
  x_te <- x_te[, keep, drop = FALSE]
  if (ncol(x_tr) == 0L) {
    return(list(probs = rep(base_prob, nrow(fd$x_test)), status = "no_varying_numeric",
                message = "", fallback_frac = 1))
  }
  all_miss <- rowSums(is.na(x_te)) == ncol(x_te)
  probs <- rep(base_prob, nrow(x_te))
  valid_idx <- which(!all_miss)
  if (!length(valid_idx)) {
    return(list(probs = probs, status = "all_test_missing", message = "", fallback_frac = 1))
  }
  set.seed(seed)
  if (!any(is.na(x_tr)) && !any(is.na(x_te[valid_idx, , drop = FALSE]))) {
    res <- fit_glm_safe(x_tr, fd$y_train)
    if (inherits(res$fit, "error")) {
      return(list(probs = probs, status = "fit_error",
                  message = conditionMessage(res$fit), fallback_frac = 1))
    }
    pr <- predict_glm_safe(res$fit, x_te[valid_idx, , drop = FALSE])
    if (inherits(pr$prob, "error")) {
      return(list(probs = probs, status = "predict_error",
                  message = conditionMessage(pr$prob), fallback_frac = 1))
    }
    p_valid <- pr$prob
  } else {
    names(x_tr) <- paste0("X", seq_len(ncol(x_tr)))
    names(x_te) <- paste0("X", seq_len(ncol(x_te)))
    dat_tr <- cbind(x_tr, y = fd$y_train)
    fml <- as.formula(paste("y ~", paste(names(x_tr), collapse = " + ")))
    fit <- tryCatch(
      suppressWarnings(misaem::miss.glm(fml, data = dat_tr, print_iter = FALSE, alpha = 0, lambda = 0)),
      error = function(e) e
    )
    if (inherits(fit, "error")) {
      return(list(probs = probs, status = "fit_error",
                  message = conditionMessage(fit), fallback_frac = 1))
    }
    p_valid <- tryCatch(
      as.numeric(suppressWarnings(predict(fit, newdata = x_te[valid_idx, , drop = FALSE],
                                          type = "response", mc.size = 100))),
      error = function(e) e
    )
    if (inherits(p_valid, "error")) {
      return(list(probs = probs, status = "predict_error",
                  message = conditionMessage(p_valid), fallback_frac = 1))
    }
  }
  bad <- !is.finite(p_valid) | p_valid < 0 | p_valid > 1
  p_valid[bad] <- base_prob
  probs[valid_idx] <- p_valid
  list(probs = probs, status = if (any(bad)) "partial_fallback" else "ok",
       message = "", fallback_frac = mean(all_miss) + mean(bad) * mean(!all_miss))
}

run_mice_variant <- function(fd, use_rf = FALSE, n_imp = 10L, maxit = 5L,
                             add_y = FALSE, mask_before = FALSE, mask_after = FALSE, seed = 1L) {
  base_prob <- mean(fd$y_train)
  all_miss <- rowSums(fd$m_test) == ncol(fd$m_test)
  probs <- rep(base_prob, nrow(fd$x_test))
  valid_idx <- which(!all_miss)
  if (!length(valid_idx)) {
    return(list(probs = probs, status = "all_test_missing", message = "", fallback_frac = 1))
  }
  keep_x <- vapply(fd$x_train, function(z) length(unique(z[!is.na(z)])) > 1L, logical(1))
  x_tr <- droplevels(fd$x_train[, keep_x, drop = FALSE])
  x_te <- fd$x_test[valid_idx, keep_x, drop = FALSE]
  for (nm in names(x_tr)) {
    if (is.factor(x_tr[[nm]])) {
      x_te[[nm]] <- factor(as.character(x_te[[nm]]), levels = levels(x_tr[[nm]]), ordered = FALSE)
    }
  }
  if (ncol(x_tr) == 0L) {
    return(list(probs = probs, status = "no_varying_features", message = "", fallback_frac = 1))
  }
  md_all <- build_mask_df(fd$m_train, fd$m_test[valid_idx, , drop = FALSE])
  dat_tr <- x_tr
  dat_te <- x_te
  if (add_y) {
    dat_tr$.y_imp <- factor(fd$y_train, levels = c(0L, 1L))
    dat_te$.y_imp <- factor(rep(NA_integer_, nrow(dat_te)), levels = c(0L, 1L))
  }
  if (mask_before && ncol(md_all$train) > 0L) {
    dat_tr <- cbind(dat_tr, md_all$train)
    dat_te <- cbind(dat_te, md_all$test)
  }
  n_tr <- nrow(dat_tr)
  n_te <- nrow(dat_te)
  dat_full <- rbind(dat_tr, dat_te)
  rownames(dat_full) <- NULL
  ignore_vec <- c(rep(FALSE, n_tr), rep(TRUE, n_te))

  set.seed(seed)
  imp_obj <- tryCatch({
    if (use_rf) {
      suppressWarnings(mice::mice(dat_full, m = n_imp, maxit = maxit,
                                  printFlag = FALSE, ignore = ignore_vec, method = "rf"))
    } else {
      suppressWarnings(mice::mice(dat_full, m = n_imp, maxit = maxit,
                                  printFlag = FALSE, ignore = ignore_vec))
    }
  }, error = function(e) e)

  if (inherits(imp_obj, "error")) {
    return(list(probs = probs, status = "mice_error",
                message = conditionMessage(imp_obj), fallback_frac = 1))
  }

  drop_aux <- c(if (add_y) ".y_imp" else character(),
                if (mask_before) names(md_all$train) else character())
  pred_mat <- matrix(NA_real_, nrow = n_te, ncol = n_imp)
  n_ok <- 0L
  for (m_idx in seq_len(n_imp)) {
    comp_full <- mice::complete(imp_obj, m_idx)
    tr_c <- comp_full[seq_len(n_tr), setdiff(names(comp_full), drop_aux), drop = FALSE]
    te_c <- comp_full[n_tr + seq_len(n_te), setdiff(names(comp_full), drop_aux), drop = FALSE]
    cleaned <- impute_train_mean_mode(tr_c, te_c)
    tr_fit <- cleaned$train
    te_fit <- cleaned$test
    if (mask_after && ncol(md_all$train) > 0L) {
      tr_fit <- cbind(tr_fit, md_all$train)
      te_fit <- cbind(te_fit, md_all$test)
    }
    res <- fit_glm_safe(tr_fit, fd$y_train)
    if (inherits(res$fit, "error")) next
    pr <- predict_glm_safe(res$fit, te_fit)
    if (inherits(pr$prob, "error")) next
    p_m <- pr$prob
    p_m[!is.finite(p_m) | p_m < 0 | p_m > 1] <- NA_real_
    pred_mat[, m_idx] <- p_m
    n_ok <- n_ok + 1L
  }
  if (n_ok == 0L) {
    return(list(probs = probs, status = "all_imputations_failed",
                message = "", fallback_frac = 1))
  }
  p_valid <- rowMeans(pred_mat, na.rm = TRUE)
  bad <- !is.finite(p_valid)
  p_valid[bad] <- base_prob
  probs[valid_idx] <- p_valid
  list(probs = probs, status = if (any(bad) || n_ok < n_imp) "partial_fallback" else "ok",
       message = sprintf("imputations_ok=%d/%d", n_ok, n_imp),
       fallback_frac = mean(all_miss) + mean(bad) * mean(!all_miss))
}

fit_pbp_specialists <- function(fd) {
  tr_keys <- pattern_keys(fd$m_train)
  te_keys <- pattern_keys(fd$m_test)
  n_te <- nrow(fd$x_test)
  spec_prob <- rep(NA_real_, n_te)
  ratio <- rep(NA_real_, n_te)
  audit_rows <- list()

  for (key in unique(tr_keys)) {
    tr <- which(tr_keys == key)
    te <- which(te_keys == key)
    obs <- !fd$m_train[tr[1L], ]
    xp <- fd$x_train[tr, obs, drop = FALSE]
    keep <- vapply(xp, function(z) length(unique(z)) > 1L, logical(1))
    xp <- droplevels(xp[, keep, drop = FALSE])
    p_nom <- tryCatch(if (ncol(xp) > 0L) ncol(model.matrix(~ ., data = xp)) else 1L,
                      error = function(e) NA_integer_)
    status <- "fitted"
    msg <- ""
    converged <- NA
    if (!any(obs)) {
      status <- "no_observed_covariates"
    } else if (length(unique(fd$y_train[tr])) < 2L) {
      status <- "single_class"
    } else if (is.na(p_nom)) {
      status <- "design_error"
    } else {
      res <- fit_glm_safe(xp, fd$y_train[tr])
      if (inherits(res$fit, "error")) {
        status <- "fit_error"
        msg <- conditionMessage(res$fit)
      } else {
        converged <- isTRUE(res$fit$converged)
        if (length(te) > 0L) {
          xt <- fd$x_test[te, names(xp), drop = FALSE]
          for (nm in names(res$fit$xlevels)) {
            xt[[nm]] <- factor(as.character(xt[[nm]]), levels = res$fit$xlevels[[nm]], ordered = FALSE)
          }
          pr <- predict_glm_safe(res$fit, xt)
          if (inherits(pr$prob, "error")) {
            status <- "prediction_error"
            msg <- conditionMessage(pr$prob)
          } else {
            ok <- is.finite(pr$prob) & pr$prob >= 0 & pr$prob <= 1
            spec_prob[te[ok]] <- pr$prob[ok]
            if (any(!ok)) status <- "partial_prediction"
          }
        }
      }
    }
    if (length(te) > 0L && !is.na(p_nom)) {
      ratio[te] <- length(tr) / p_nom
    }
    audit_rows[[length(audit_rows) + 1L]] <- data.frame(
      Pattern = key,
      TrainN = length(tr),
      TestN = length(te),
      Coefficients = p_nom,
      SupportRatio = if (is.na(p_nom)) NA_real_ else length(tr) / p_nom,
      Status = status,
      Converged = converged,
      PredictionsAvailable = sum(is.finite(spec_prob[te])),
      Message = msg,
      stringsAsFactors = FALSE
    )
  }
  for (key in setdiff(unique(te_keys), unique(tr_keys))) {
    audit_rows[[length(audit_rows) + 1L]] <- data.frame(
      Pattern = key,
      TrainN = 0L,
      TestN = sum(te_keys == key),
      Coefficients = NA_integer_,
      SupportRatio = 0,
      Status = "unseen_pattern",
      Converged = NA,
      PredictionsAvailable = 0L,
      Message = "",
      stringsAsFactors = FALSE
    )
  }
  list(prob = spec_prob, ratio = ratio, audit = do.call(rbind, audit_rows))
}

run_pbp_pure <- function(fd) {
  base_prob <- mean(fd$y_train)
  sp <- fit_pbp_specialists(fd)
  probs <- sp$prob
  bad <- !is.finite(probs)
  probs[bad] <- base_prob
  list(probs = probs, status = "ok", message = "", fallback_frac = mean(bad))
}

run_pbp_hybrid <- function(fd, k_grid = c(0, 0.5, 1, 2, 3, 4, 5, 7, 10, 30, Inf)) {
  pooled <- run_mean_imp(fd, use_mask = FALSE)
  sp <- fit_pbp_specialists(fd)
  list(
    pooled_prob = pooled$probs,
    specialist_prob = sp$prob,
    support_ratio = sp$ratio,
    audit = sp$audit,
    status = pooled$status,
    message = pooled$message,
    k_grid = k_grid
  )
}

hybrid_combine <- function(pooled_prob, specialist_prob, support_ratio, k) {
  use <- is.finite(specialist_prob) & is.finite(support_ratio) & (support_ratio >= k)
  if (is.infinite(k)) use[] <- FALSE
  probs <- pooled_prob
  probs[use] <- specialist_prob[use]
  list(probs = probs, use = use)
}

run_one_fold_method <- function(fold_obj, ds, method_name, k_grid, seed_base) {
  t0 <- proc.time()[["elapsed"]]
  fd <- prepare_fold_data(ds$X, ds$y, fold_obj$train_idx, fold_obj$test_idx)
  method_seed <- seed_base + fold_obj$fold * 1000L + sum(utf8ToInt(method_name))

  if (method_name == "PbP.Hybrid") {
    hyb <- run_pbp_hybrid(fd, k_grid = k_grid)
    elapsed <- proc.time()[["elapsed"]] - t0
    k_rows <- vector("list", length(k_grid))
    cache <- new.env(parent = emptyenv())
    for (idx in seq_along(k_grid)) {
      kv <- k_grid[idx]
      comb <- hybrid_combine(hyb$pooled_prob, hyb$specialist_prob, hyb$support_ratio, kv)
      key <- paste0("N", sum(comb$use))
      if (exists(key, envir = cache, inherits = FALSE)) {
        met <- get(key, envir = cache, inherits = FALSE)
      } else {
        met <- compute_metrics(fd$y_test, comb$probs)
        assign(key, met, envir = cache)
      }
      k_rows[[idx]] <- data.frame(
        Dataset = ds$name,
        Fold = fold_obj$fold,
        k = kv,
        AUC = met$AUC,
        Brier = met$Brier,
        Misclass = met$Misclass,
        Calibration = met$Calibration,
        Coverage = mean(comb$use),
        TrainN = length(fold_obj$train_idx),
        TestN = length(fold_obj$test_idx),
        stringsAsFactors = FALSE
      )
    }
    return(list(
      fold = fold_obj$fold,
      method = method_name,
      test_idx = fold_obj$test_idx,
      y_test = fd$y_test,
      pooled_prob = hyb$pooled_prob,
      specialist_prob = hyb$specialist_prob,
      support_ratio = hyb$support_ratio,
      audit = cbind(Dataset = ds$name, Fold = fold_obj$fold, hyb$audit),
      k_metrics = do.call(rbind, k_rows),
      runtime_sec = elapsed,
      status = hyb$status,
      message = hyb$message
    ))
  }

  out <- switch(
    method_name,
    "Mean.IMP" = run_mean_imp(fd, use_mask = FALSE),
    "Mean.IMP.M" = run_mean_imp(fd, use_mask = TRUE),
    "05.IMP" = run_const_imp(fd, fill_value = 0.5, use_mask = FALSE),
    "05.IMP.M" = run_const_imp(fd, fill_value = 0.5, use_mask = TRUE),
    "SAEM" = run_saem(fd, seed = method_seed),
    "PbP" = run_pbp_pure(fd),
    "MICE.10.IMP" = run_mice_variant(fd, use_rf = FALSE, add_y = FALSE, mask_before = FALSE, mask_after = FALSE, seed = method_seed),
    "MICE.10.IMP.M" = run_mice_variant(fd, use_rf = FALSE, add_y = FALSE, mask_before = FALSE, mask_after = TRUE, seed = method_seed),
    "MICE.10.Y.M.IMP" = run_mice_variant(fd, use_rf = FALSE, add_y = TRUE, mask_before = TRUE, mask_after = FALSE, seed = method_seed),
    "MICE.10.Y.M.IMP.M" = run_mice_variant(fd, use_rf = FALSE, add_y = TRUE, mask_before = TRUE, mask_after = TRUE, seed = method_seed),
    "MICE.RF.10.IMP" = run_mice_variant(fd, use_rf = TRUE, add_y = FALSE, mask_before = FALSE, mask_after = FALSE, seed = method_seed),
    "MICE.RF.10.IMP.M" = run_mice_variant(fd, use_rf = TRUE, add_y = FALSE, mask_before = FALSE, mask_after = TRUE, seed = method_seed),
    "MICE.RF.10.Y.M.IMP" = run_mice_variant(fd, use_rf = TRUE, add_y = TRUE, mask_before = TRUE, mask_after = FALSE, seed = method_seed),
    "MICE.RF.10.Y.M.IMP.M" = run_mice_variant(fd, use_rf = TRUE, add_y = TRUE, mask_before = TRUE, mask_after = TRUE, seed = method_seed),
    stop(sprintf("Unsupported method: %s", method_name))
  )
  elapsed <- proc.time()[["elapsed"]] - t0
  met <- compute_metrics(fd$y_test, out$probs)
  list(
    fold = fold_obj$fold,
    method = method_name,
    test_idx = fold_obj$test_idx,
    y_test = fd$y_test,
    probs = out$probs,
    metrics = data.frame(
      Dataset = ds$name,
      Method = method_name,
      Fold = fold_obj$fold,
      AUC = met$AUC,
      Brier = met$Brier,
      Misclass = met$Misclass,
      Calibration = met$Calibration,
      FallbackFrac = out$fallback_frac,
      Coverage = NA_real_,
      RuntimeSec = elapsed,
      Status = out$status,
      Message = out$message,
      stringsAsFactors = FALSE
    )
  )
}

run_dataset_method <- function(ds, sp, method_name, n_folds, workers, k_grid, out_dir, overwrite) {
  ckpt_dir <- file.path(out_dir, "checkpoints", ds$name)
  dir.create(ckpt_dir, recursive = TRUE, showWarnings = FALSE)
  ckpt_path <- file.path(ckpt_dir, paste0(method_name, ".rds"))
  if (!overwrite && file.exists(ckpt_path)) {
    existing <- readRDS(ckpt_path)
    if (identical(existing$md5, ds$md5) && existing$n_folds == n_folds) {
      return(list(skipped = TRUE, path = ckpt_path, elapsed = 0))
    }
  }
  t0 <- proc.time()[["elapsed"]]
  fold_list <- sp$folds[seq_len(n_folds)]
  worker_fn <- function(fobj) {
    run_one_fold_method(fobj, ds, method_name, k_grid, sp$seed_base)
  }
  if (workers > 1L && n_folds > 1L) {
    fold_res <- parallel::mclapply(fold_list, worker_fn, mc.cores = min(workers, n_folds))
    is_err <- vapply(fold_res, inherits, logical(1), "try-error")
    if (any(is_err)) {
      stop(sprintf("Worker error in %s / %s: %s", ds$name, method_name,
                   paste(as.character(fold_res[is_err]), collapse = " | ")))
    }
  } else {
    fold_res <- lapply(fold_list, worker_fn)
  }
  total_elapsed <- proc.time()[["elapsed"]] - t0
  ckpt <- list(
    dataset = ds$name,
    method = method_name,
    md5 = ds$md5,
    n_folds = n_folds,
    k_grid = k_grid,
    wall_sec = total_elapsed,
    folds = fold_res
  )
  saveRDS(ckpt, ckpt_path)
  list(skipped = FALSE, path = ckpt_path, elapsed = total_elapsed)
}

aggregate_results <- function(out_dir, registry, primary_k = 3) {
  ckpt_root <- file.path(out_dir, "checkpoints")
  if (!dir.exists(ckpt_root)) {
    cat("No checkpoints found under", ckpt_root, "\n")
    return(invisible(NULL))
  }
  ds_dirs <- sort(list.dirs(ckpt_root, full.names = TRUE, recursive = FALSE))
  metric_rows <- list()
  k_rows <- list()
  audit_rows <- list()
  status_rows <- list()

  for (dd in ds_dirs) {
    ds_name <- basename(dd)
    files <- sort(list.files(dd, pattern = "[.]rds$", full.names = TRUE))
    for (fp in files) {
      ck <- readRDS(fp)
      if (ck$method == "PbP.Hybrid") {
        k_df <- do.call(rbind, lapply(ck$folds, function(f) f$k_metrics))
        k_rows[[length(k_rows) + 1L]] <- k_df
        a_df <- do.call(rbind, lapply(ck$folds, function(f) f$audit))
        audit_rows[[length(audit_rows) + 1L]] <- a_df

        hyb_primary <- lapply(ck$folds, function(f) {
          comb <- hybrid_combine(f$pooled_prob, f$specialist_prob, f$support_ratio, primary_k)
          if (primary_k %in% f$k_metrics$k) {
            row_k <- f$k_metrics[f$k_metrics$k == primary_k, , drop = FALSE][1L, ]
            met <- list(AUC = row_k$AUC, Brier = row_k$Brier,
                        Misclass = row_k$Misclass, Calibration = row_k$Calibration)
          } else {
            met <- compute_metrics(f$y_test, comb$probs)
          }
          data.frame(
            Dataset = ds_name,
            Method = "PbP.Hybrid",
            Fold = f$fold,
            AUC = met$AUC,
            Brier = met$Brier,
            Misclass = met$Misclass,
            Calibration = met$Calibration,
            FallbackFrac = 0,
            Coverage = mean(comb$use),
            RuntimeSec = f$runtime_sec,
            Status = f$status,
            Message = f$message,
            stringsAsFactors = FALSE
          )
        })
        m_df <- do.call(rbind, hyb_primary)
        metric_rows[[length(metric_rows) + 1L]] <- m_df
        status_rows[[length(status_rows) + 1L]] <- data.frame(
          Dataset = ds_name,
          Method = ck$method,
          Folds = ck$n_folds,
          OKFolds = sum(m_df$Status == "ok"),
          MeanAUC = mean(m_df$AUC, na.rm = TRUE),
          MeanBrier = mean(m_df$Brier, na.rm = TRUE),
          MeanCoverage = mean(m_df$Coverage, na.rm = TRUE),
          MeanFallback = 0,
          WallSec = ck$wall_sec,
          stringsAsFactors = FALSE
        )
      } else {
        m_df <- do.call(rbind, lapply(ck$folds, function(f) f$metrics))
        metric_rows[[length(metric_rows) + 1L]] <- m_df
        status_rows[[length(status_rows) + 1L]] <- data.frame(
          Dataset = ds_name,
          Method = ck$method,
          Folds = ck$n_folds,
          OKFolds = sum(m_df$Status == "ok"),
          MeanAUC = mean(m_df$AUC, na.rm = TRUE),
          MeanBrier = mean(m_df$Brier, na.rm = TRUE),
          MeanCoverage = NA_real_,
          MeanFallback = mean(m_df$FallbackFrac, na.rm = TRUE),
          WallSec = ck$wall_sec,
          stringsAsFactors = FALSE
        )
      }
    }
  }

  if (length(metric_rows) > 0L) {
    all_m <- do.call(rbind, metric_rows)
    write.csv(all_m, file.path(out_dir, "metrics_all_methods.csv"), row.names = FALSE)
  }
  if (length(k_rows) > 0L) {
    all_k <- do.call(rbind, k_rows)
    write.csv(all_k, file.path(out_dir, "hybrid_k_grid.csv"), row.names = FALSE)
  }
  if (length(audit_rows) > 0L) {
    all_a <- do.call(rbind, audit_rows)
    write.csv(all_a, file.path(out_dir, "hybrid_pattern_audit.csv"), row.names = FALSE)
  }
  if (length(status_rows) > 0L) {
    all_s <- do.call(rbind, status_rows)
    write.csv(all_s, file.path(out_dir, "run_status.csv"), row.names = FALSE)
  }

  manifest_rows <- lapply(names(registry), function(nm) {
    ds <- load_clean_dataset(nm, registry[[nm]])
    data.frame(
      Dataset = ds$name,
      Source = ds$source,
      File = ds$file,
      N = ds$N,
      d = ds$d,
      n_num = ds$n_num,
      n_fac = ds$n_fac,
      n_patterns = ds$n_patterns,
      pct_missing = round(ds$pct_missing, 3),
      pos_rate = round(ds$pos_rate, 4),
      md5 = ds$md5,
      stringsAsFactors = FALSE
    )
  })
  write.csv(do.call(rbind, manifest_rows), file.path(out_dir, "dataset_manifest.csv"), row.names = FALSE)
  writeLines(c(
    paste0("primary_k=", primary_k),
    paste0("n_registry_datasets=", length(registry)),
    paste0("updated_at=", format(Sys.time(), "%Y-%m-%d %H:%M:%S"))
  ), file.path(out_dir, "run_config.txt"))
}

main <- function() {
  opts <- parse_cli_args(commandArgs(trailingOnly = TRUE))
  registry <- get_dataset_registry()
  stopifnot(length(registry) == 35L)
  dir.create(opts$out, recursive = TRUE, showWarnings = FALSE)

  if (opts$aggregate_only) {
    cat(sprintf("Aggregating checkpoints in %s (primary k = %g)...\n", opts$out, opts$k))
    aggregate_results(opts$out, registry, primary_k = opts$k)
    cat("Aggregation complete.\n")
    return(invisible(NULL))
  }

  selected_datasets <- resolve_datasets(opts$datasets, registry)
  selected_methods <- resolve_methods(opts$methods)
  k_grid <- c(0, 0.5, 1, 2, 3, 4, 5, 7, 10, 30, Inf)

  if (any(grepl("^MICE", selected_methods))) {
    suppressPackageStartupMessages(library(mice))
  }
  if ("SAEM" %in% selected_methods) {
    suppressPackageStartupMessages(library(misaem))
  }
  suppressPackageStartupMessages(library(reliabilitydiag))

  cat(sprintf("Real-dataset benchmark | datasets=%d | methods=%d | folds=%d | workers=%d | k=%g | out=%s\n",
              length(selected_datasets), length(selected_methods), opts$folds, opts$workers, opts$k, opts$out))
  flush.console()

  splits_dir <- file.path(opts$out, "splits")
  t_start <- proc.time()[["elapsed"]]

  for (i in seq_along(selected_datasets)) {
    ds_name <- selected_datasets[i]
    ds <- load_clean_dataset(ds_name, registry[[ds_name]])
    sp <- get_or_create_splits(ds, opts$folds, splits_dir)
    cat(sprintf("\n[%d/%d] %s (N=%d, d=%d [%d num, %d fac], pat=%d, miss=%.2f%%)\n",
                i, length(selected_datasets), ds$name, ds$N, ds$d, ds$n_num, ds$n_fac,
                ds$n_patterns, ds$pct_missing))
    flush.console()

    for (m_name in selected_methods) {
      res <- run_dataset_method(ds, sp, m_name, opts$folds, opts$workers, k_grid, opts$out, opts$overwrite)
      if (res$skipped) {
        cat(sprintf("  %-22s [cached]\n", m_name))
      } else {
        cat(sprintf("  %-22s [done in %.2fs]\n", m_name, res$elapsed))
      }
      flush.console()
    }
  }

  cat("\nAggregating summary CSVs...\n")
  aggregate_results(opts$out, registry, primary_k = opts$k)
  cat(sprintf("All done in %.2f minutes. Outputs in %s\n",
              (proc.time()[["elapsed"]] - t_start) / 60, opts$out))
}

if (sys.nframe() == 0L) {
  main()
}
