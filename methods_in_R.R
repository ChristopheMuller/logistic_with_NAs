library(mice, quietly=TRUE)
library(dplyr, quietly=TRUE)
library(stringr, quietly=TRUE)
library(misaem, quietly=TRUE)

# Base class for imputation methods
ImputationMethod <- R6::R6Class("ImputationMethod",
  public = list(
      name = NULL,
      can_predict = TRUE,
      return_beta = TRUE,
      model = NULL,
    imputation_model = NULL,
      
      initialize = function(name) {
        self$name <- name
      },
      
      fit = function(X, M, y) {
        stop("Method not implemented")
      },
      
      predict_probs = function(X_new, M_new) {
        stop("Method not implemented")
      },
      
      return_params = function() {
        if (!self$return_beta) return(NULL)
        return(coef(self$model))
      }
    )
)

MICELogisticRegression <- R6::R6Class("MICELogisticRegression",
  inherit = ImputationMethod,
  public = list(
    n_imputations = 5,
    maxit = 5,
    mask.after = FALSE,
    add.y = FALSE,
    mask.before = FALSE,
    
    initialize = function(name, n_imputations = 5, maxit = 5, mask.before = FALSE, add.y = FALSE, mask.after = FALSE) {
      super$initialize(name)
      self$n_imputations <- n_imputations
      self$maxit <- maxit
      self$add.y <- add.y
      self$mask.before <- mask.before
      self$mask.after <- mask.after
    },
    
    fit = function(X_train, M_train, y_train, X_test = NULL, M_test = NULL) {
      
      # change the col names of M-train: M1, .., Md
      colnames(M_train) <- paste0("M", seq_len(ncol(M_train)))
      M_train <- as.data.frame(M_train)

      # Combine training data for imputation
      data_train <- as.data.frame(X_train)
      
      # Add y to data if add.y is TRUE
      if (self$add.y) {
        data_train$y <- y_train
      }
      
      # Add mask before imputation if mask.before is TRUE
      if (self$mask.before) {
        data_train <- cbind(data_train, as.data.frame(M_train))
      }
      
      # Create ignore vector for MICE
      ignore_vec <- rep(FALSE, nrow(data_train))
      
      # If test set is provided
      if (!is.null(X_test)) {
        colnames(M_test) <- paste0("M", seq_len(ncol(M_test)))
        data_test <- as.data.frame(X_test)
        
        # Add y (as NA) to test data if add.y is TRUE
        if (self$add.y) {
          data_test$y <- NA
        }

        # Add mask before imputation if mask.before is TRUE
        if (self$mask.before) {
          data_test <- cbind(data_test, as.data.frame(M_test))
        }
        
        # Combine train and test data
        data_full <- rbind(data_train, data_test)
        
        # Update ignore vector
        ignore_vec <- c(ignore_vec, rep(TRUE, nrow(data_test)))
        
        # Run MICE on full dataset
        self$imputation_model <- mice(data_full, m = self$n_imputations, 
                                      maxit = self$maxit, 
                                      printFlag = FALSE, 
                                      ignore = ignore_vec)
      } else {
        # Run MICE only on training data
        self$imputation_model <- mice(data_train, m = self$n_imputations, 
                                      maxit = self$maxit, 
                                      printFlag = FALSE)
      }
      
      # print(self$imputation_model$loggedEvents)
      
      # Fit logistic regression on each imputed training dataset
      models <- list()
      for(i in 1:self$n_imputations) {
        # Complete only the training data
        imp_train_data <- complete(self$imputation_model, i)[!ignore_vec, ]

        # Remove y if it was added during imputation
        if (self$add.y) {
          imp_train_data <- imp_train_data[, !names(imp_train_data) %in% "y"]
        }

        if (self$mask.before) {
          imp_train_data <- imp_train_data[, !(names(imp_train_data) %in% names(M_train))]
        }

        # Add mask before logistic regression if mask is TRUE
        if (self$mask.after) {
          imp_train_data <- cbind(imp_train_data, as.data.frame(M_train))
        }

        # Fit logistic regression
        rhs <- names(imp_train_data)
        rhs <- rhs[rhs != "y"]
        if (length(rhs) == 0){
          formula <- as.formula("y ~ 1")
        } else {
          formula <- as.formula(paste("y ~", paste(rhs, collapse = " + ")))
        }
        models[[i]] <- glm(formula, family = binomial(), data = cbind(imp_train_data, y = y_train))
      }
      
      # Store models
      self$model <- models
      TRUE
    },
    
    predict_probs = function(X_new, M_new) {

      # change the col names of M_new: M1, .., Md
      colnames(M_new) <- paste0("M", seq_len(ncol(M_new)))

      # Predict for each imputed model
      pred_probs <- matrix(0, nrow = nrow(X_new), ncol = self$n_imputations)
      
      for(i in 1:self$n_imputations) {
        # Complete the test data using the same imputation model
        imp_test <- complete(self$imputation_model, i)[nrow(self$imputation_model$data) - nrow(X_new) + 1:nrow(X_new), ]
        
        # Remove y if it was added during imputation
        if (self$add.y) {
          imp_test <- imp_test[, !names(imp_test) %in% "y"]
        }

        if (self$mask.before) {
          imp_test <- imp_test[, !names(imp_test) %in% names(M_new)]
        }
        
        # Add mask before prediction if mask is TRUE
        if (self$mask.after) {
          imp_test <- cbind(imp_test, as.data.frame(M_new))
        }
        
        # Predict probabilities
        pred_probs[,i] <- predict(self$model[[i]], newdata = imp_test, type = "response")
      }
      
      # Average predictions across imputations
      return(rowMeans(pred_probs))
    },
                                        
    return_params = function() {
      if (!self$return_beta) return(NULL)
      
      # Pool coefficients using Rubin's rules
      coef_list <- lapply(self$model, coef)
      pooled_coef <- Reduce('+', coef_list) / length(coef_list)
      
      # Separate intercept and coefficients
      intercept <- pooled_coef[1]  # First coefficient is intercept in R
      coefficients <- pooled_coef[-1]  # All other coefficients
      
      # Remove names from the vectors
      names(intercept) <- NULL
      names(coefficients) <- NULL
      
      # Create the exact string format to match Python output
      coef_str <- paste(coefficients, collapse = ", ")
      int_str <- as.character(intercept)
      
      return(sprintf("[[%s], [%s]]", coef_str, int_str))
    }
  )                     
)


MICERFLogisticRegression <- R6::R6Class("MICERFLogisticRegression",
                                          inherit = ImputationMethod,
                                          public = list(
                                            n_imputations = 5,
                                            maxit = 5,
                                            mask.after = FALSE,
                                            add.y = FALSE,
                                            mask.before = FALSE,
                                            
                                            initialize = function(name, n_imputations = 5, maxit = 5, mask.before = FALSE, add.y = FALSE, mask.after = FALSE) {
                                              super$initialize(name)
                                              self$n_imputations <- n_imputations
                                              self$maxit <- maxit
                                              self$add.y <- add.y
                                              self$mask.before <- mask.before
                                              self$mask.after <- mask.after
                                            },
                                            
                                            fit = function(X_train, M_train, y_train, X_test = NULL, M_test = NULL) {
                                              
                                              # change the col names of M-train: M1, .., Md
                                              colnames(M_train) <- paste0("M", seq_len(ncol(M_train)))
                                              M_train <- as.data.frame(M_train)

                                              # Combine training data for imputation
                                              data_train <- as.data.frame(X_train)
                                              
                                              # Add y to data if add.y is TRUE
                                              if (self$add.y) {
                                                data_train$y <- y_train
                                              }
                                              
                                              # Add mask before imputation if mask.before is TRUE
                                              if (self$mask.before) {
                                                data_train <- cbind(data_train, as.data.frame(M_train))
                                              }
                                              
                                              # Create ignore vector for MICE
                                              ignore_vec <- rep(FALSE, nrow(data_train))
                                              
                                              # If test set is provided
                                              if (!is.null(X_test)) {
                                                colnames(M_test) <- paste0("M", seq_len(ncol(M_test)))
                                                data_test <- as.data.frame(X_test)
                                                
                                                # Add y (as NA) to test data if add.y is TRUE
                                                if (self$add.y) {
                                                  data_test$y <- NA
                                                }

                                                # Add mask before imputation if mask.before is TRUE
                                                if (self$mask.before) {
                                                  data_test <- cbind(data_test, as.data.frame(M_test))
                                                }
                                                
                                                # Combine train and test data
                                                data_full <- rbind(data_train, data_test)
                                                
                                                # Update ignore vector
                                                ignore_vec <- c(ignore_vec, rep(TRUE, nrow(data_test)))
                                                
                                                # Run MICE on full dataset
                                                self$imputation_model <- mice(data_full, m = self$n_imputations, 
                                                                              maxit = self$maxit, 
                                                                              printFlag = FALSE, 
                                                                              ignore = ignore_vec, method="rf")
                                              } else {
                                                # Run MICE only on training data
                                                self$imputation_model <- mice(data_train, m = self$n_imputations, 
                                                                              maxit = self$maxit, 
                                                                              printFlag = FALSE, method="rf")
                                              }
                                              
                                              # Fit logistic regression on each imputed training dataset
                                              models <- list()
                                              for(i in 1:self$n_imputations) {
                                                # Complete only the training data
                                                imp_train_data <- complete(self$imputation_model, i)[!ignore_vec, ]

                                                # Remove y if it was added during imputation
                                                if (self$add.y) {
                                                  imp_train_data <- imp_train_data[, !names(imp_train_data) %in% "y"]
                                                }

                                                if (self$mask.before) {
                                                  imp_train_data <- imp_train_data[, !(names(imp_train_data) %in% names(M_train))]
                                                }

                                                # Add mask before logistic regression if mask is TRUE
                                                if (self$mask.after) {
                                                  imp_train_data <- cbind(imp_train_data, as.data.frame(M_train))
                                                }

                                                # Fit logistic regression
                                                formula <- as.formula(paste("y ~", paste(names(imp_train_data)[names(imp_train_data) != "y"], 
                                                                                        collapse = " + ")))
                                                models[[i]] <- glm(formula, family = binomial(), data = cbind(imp_train_data, y = y_train))
                                              }
                                              
                                              # Store models
                                              self$model <- models
                                              TRUE
                                            },
                                            
                                            predict_probs = function(X_new, M_new) {

                                              # change the col names of M_new: M1, .., Md
                                              colnames(M_new) <- paste0("M", seq_len(ncol(M_new)))

                                              # Predict for each imputed model
                                              pred_probs <- matrix(0, nrow = nrow(X_new), ncol = self$n_imputations)
                                              
                                              for(i in 1:self$n_imputations) {
                                                # Complete the test data using the same imputation model
                                                imp_test <- complete(self$imputation_model, i)[nrow(self$imputation_model$data) - nrow(X_new) + 1:nrow(X_new), ]
                                                
                                                # Remove y if it was added during imputation
                                                if (self$add.y) {
                                                  imp_test <- imp_test[, !names(imp_test) %in% "y"]
                                                }

                                                if (self$mask.before) {
                                                  imp_test <- imp_test[, !names(imp_test) %in% names(M_new)]
                                                }
                                                
                                                # Add mask before prediction if mask is TRUE
                                                if (self$mask.after) {
                                                  imp_test <- cbind(imp_test, as.data.frame(M_new))
                                                }
                                                
                                                # Predict probabilities
                                                pred_probs[,i] <- predict(self$model[[i]], newdata = imp_test, type = "response")
                                              }
                                              
                                              # Average predictions across imputations
                                              return(rowMeans(pred_probs))
                                            },
                                                                                
                                            return_params = function() {
                                              if (!self$return_beta) return(NULL)
                                              
                                              # Pool coefficients using Rubin's rules
                                              coef_list <- lapply(self$model, coef)
                                              pooled_coef <- Reduce('+', coef_list) / length(coef_list)
                                              
                                              # Separate intercept and coefficients
                                              intercept <- pooled_coef[1]  # First coefficient is intercept in R
                                              coefficients <- pooled_coef[-1]  # All other coefficients
                                              
                                              # Remove names from the vectors
                                              names(intercept) <- NULL
                                              names(coefficients) <- NULL
                                              
                                              # Create the exact string format to match Python output
                                              coef_str <- paste(coefficients, collapse = ", ")
                                              int_str <- as.character(intercept)
                                              
                                              return(sprintf("[[%s], [%s]]", coef_str, int_str))
                                            }
                                          )                     
)


SAEMLogisticRegression <- R6::R6Class("SAEMLogisticRegression",
                                      inherit = ImputationMethod,
                                      public = list(
                                        lambda = 0,
                                        alpha = 0,
                                        initialize = function(name, lambda=0, alpha=0) {
                                          super$initialize(name)
                                          self$lambda <- lambda
                                          self$alpha <- alpha
                                        },
                                        
                                        fit = function(X, M, y, X_test = NULL, M_test = NULL) {
                                          # Convert data to required format
                                          data <- as.data.frame(X)
                                          colnames(data) <- paste0("X", 1:ncol(X))
                                          data$y <- y
                                          
                                          # Fit SAEM model
                                          formula <- as.formula(paste("y ~", paste(colnames(data)[1:(ncol(data)-1)], collapse = " + ")))
                                          self$model <- misaem::miss.glm(formula, data = data, print_iter = FALSE, alpha=self$alpha, lambda=self$lambda)
                                          TRUE
                                        },
                                        
                                        predict_probs = function(X_new, M_new) {
                                          # Prepare test data
                                          X_test <- as.data.frame(X_new)
                                          colnames(X_test) <- paste0("X", 1:ncol(X_new))
                                          
                                          # Get predictions
                                          pred_probs <- predict(self$model, newdata = X_test, type = "response", mc.size=100)

                                          return(pred_probs)
                                        },
                                        
                                        return_params = function() {
                                          if (!self$return_beta) return(NULL)
                                          
                                          # Extract coefficients
                                          coef_summary <- summary(self$model)$coef
                                          coefficients <- coef_summary[-1, "Estimate"]  # All except intercept
                                          intercept <- coef_summary[1, "Estimate"]     # Intercept only
                                          
                                          # Remove names from the vectors
                                          names(coefficients) <- NULL
                                          names(intercept) <- NULL
                                          
                                          # Create the exact string format to match Python output
                                          coef_str <- paste(coefficients, collapse = ", ")
                                          int_str <- as.character(intercept)
                                          
                                          return(sprintf("[[%s], [%s]]", coef_str, int_str))
                                        }
                                      )
)

MeanImputationLogisticRegression <- R6::R6Class("MeanImputationLogisticRegression",
  inherit = ImputationMethod,
  public = list(
    imputation_values = NULL,
    mask = FALSE,

    initialize = function(name = "Mean", mask = FALSE) {
      super$initialize(name)
      self$mask <- mask
    },

    fit = function(X, M, y, X_test = NULL, M_test = NULL) {
      data_train <- as.data.frame(X)

      self$imputation_values <- list()
      for (col_name in names(data_train)) {
        vals <- data_train[[col_name]]
        
        if (is.numeric(vals)) {
          val <- mean(vals, na.rm = TRUE)
        } else {
          ux <- unique(na.omit(vals))
          if(length(ux) == 0) {
             val <- NA 
          } else {
             val <- ux[which.max(tabulate(match(vals, ux)))]
          }
        }
        
        self$imputation_values[[col_name]] <- val
        
        if (any(is.na(data_train[[col_name]]))) {
          data_train[[col_name]][is.na(data_train[[col_name]])] <- val
        }
      }

      if (self$mask) {
        colnames(M) <- paste0("M", seq_len(ncol(M)))
        data_train <- cbind(data_train, as.data.frame(M))
      }

      formula <- as.formula(paste("y ~", paste(names(data_train), collapse = " + ")))
      self$model <- glm(formula, family = binomial(), data = cbind(data_train, y = y))
      TRUE
    },

    predict_probs = function(X_new, M_new) {
      data_new <- as.data.frame(X_new)

      for (col_name in names(data_new)) {
        if (any(is.na(data_new[[col_name]]))) {
          if (!is.null(self$imputation_values[[col_name]])) {
            data_new[[col_name]][is.na(data_new[[col_name]])] <- self$imputation_values[[col_name]]
          } else {
            vals <- data_new[[col_name]]
            if (is.numeric(vals)) {
              val <- mean(vals, na.rm = TRUE)
            } else {
              ux <- unique(na.omit(vals))
              val <- ux[which.max(tabulate(match(vals, ux)))]
            }
            data_new[[col_name]][is.na(data_new[[col_name]])] <- val
          }
        }
      }

      if (self$mask) {
        colnames(M_new) <- paste0("M", seq_len(ncol(M_new)))
        data_new <- cbind(data_new, as.data.frame(M_new))
      }

      return(predict(self$model, newdata = data_new, type = "response"))
    },

    return_params = function() {
      if (!self$return_beta) return(NULL)

      model_coef <- coef(self$model)

      intercept <- model_coef[1]
      coefficients <- model_coef[-1]

      names(intercept) <- NULL
      names(coefficients) <- NULL

      coef_str <- paste(coefficients, collapse = ", ")
      int_str <- as.character(intercept)

      return(sprintf("[[%s], [%s]]", coef_str, int_str))
    }
  )
)
ConstantImputationLogisticRegression <- R6::R6Class("ConstantImputationLogisticRegression",
  inherit = ImputationMethod,
  public = list(
    fill_value = 0, 
    mask = FALSE,

    initialize = function(name = "0.IMP", fill_value = 0, mask = FALSE) {
      super$initialize(name)
      self$fill_value <- fill_value
      self$mask <- mask
    },

    fit = function(X, M, y, X_test = NULL, M_test = NULL) {
      data_train <- as.data.frame(X)

      # Impute missing values with the constant fill_value
      for (col_name in names(data_train)) {
        if (any(is.na(data_train[[col_name]]))) {
          data_train[[col_name]][is.na(data_train[[col_name]])] <- self$fill_value
        }
      }

      # Add mask M to covariates if 'mask' is TRUE
      if (self$mask) {
        colnames(M) <- paste0("M", seq_len(ncol(M)))
        data_train <- cbind(data_train, as.data.frame(M))
      }

      formula <- as.formula(paste("y ~", paste(names(data_train), collapse = " + ")))
      self$model <- glm(formula, family = binomial(), data = cbind(data_train, y = y))
      TRUE
    },

    predict_probs = function(X_new, M_new) {
      data_new <- as.data.frame(X_new)

      for (col_name in names(data_new)) {
        if (any(is.na(data_new[[col_name]]))) {
          data_new[[col_name]][is.na(data_new[[col_name]])] <- self$fill_value
        }
      }

      if (self$mask) {
        colnames(M_new) <- paste0("M", seq_len(ncol(M_new)))
        data_new <- cbind(data_new, as.data.frame(M_new))
      }

      return(predict(self$model, newdata = data_new, type = "response"))
    },

    return_params = function() {
      if (!self$return_beta) return(NULL)

      model_coef <- coef(self$model)
      intercept <- model_coef[1]
      coefficients <- model_coef[-1]

      names(intercept) <- NULL
      names(coefficients) <- NULL

      coef_str <- paste(coefficients, collapse = ", ")
      int_str <- as.character(intercept)

      return(sprintf("[[%s], [%s]]", coef_str, int_str))
    }
  )
)


RegLogPatByPat <- R6::R6Class("RegLogPatByPat",
  inherit = ImputationMethod,
  public = list(
    
    models_by_pattern = NULL,
    default_prob = NULL,

    initialize = function(name = "PbP") {
      super$initialize(name)
      self$can_predict = TRUE  
      self$return_beta = FALSE 
      self$models_by_pattern = list()
    },

    fit = function(X, M, y, X_test = NULL, M_test = NULL) {

      X_df <- as.data.frame(X)
      M_matrix <- as.matrix(M)
      y_vec <- as.numeric(y)

      self$default_prob <- mean(y_vec, na.rm = TRUE)

      all_pattern_keys <- apply(M_matrix, 1, paste, collapse = "_")
      unique_pattern_keys <- unique(all_pattern_keys)
      
      for (pattern_str in unique_pattern_keys) {

        S_indices <- which(all_pattern_keys == pattern_str)
        current_pattern_mask_vec <- M_matrix[S_indices[1], ]

        has_observed_vars <- any(current_pattern_mask_vec == 0)

        if (has_observed_vars) {
            
          Xp <- X_df[S_indices, current_pattern_mask_vec == 0, drop = FALSE]
          yp <- y_vec[S_indices]

          keep_cols <- sapply(Xp, function(col) length(unique(col)) > 1)
          Xp_clean <- Xp[, keep_cols, drop = FALSE]

          if (nrow(Xp_clean) > 0 && length(unique(yp)) == 2) {

            model_data <- Xp_clean
            model_data$y_outcome <- yp 
            
            if (ncol(Xp_clean) > 0) {
              formula_str <- paste("y_outcome ~", paste(names(Xp_clean), collapse = " + "))
            } else {
              formula_str <- "y_outcome ~ 1"
            }

            reg_model <- tryCatch({
              glm(as.formula(formula_str), family = binomial(), data = model_data)
            }, error = function(e) {
              return(NULL)
            })
            
            self$models_by_pattern[[pattern_str]] <- reg_model
          }
        }
      }
      TRUE
    },

    predict_probs = function(X_new, M_new) {
      X_new_df <- as.data.frame(X_new)
      M_new_matrix <- as.matrix(M_new)

      n_new_obs <- nrow(X_new_df)
      predictions <- numeric(n_new_obs)

      all_pattern_keys_new <- apply(M_new_matrix, 1, paste, collapse = "_")
      unique_pattern_keys_new <- unique(all_pattern_keys_new)
      
      for (pattern_str in unique_pattern_keys_new) {
        
        pattern_indices <- which(all_pattern_keys_new == pattern_str)
        
        current_m_mask_vec <- M_new_matrix[pattern_indices[1], ] 

        all_vars_missing <- all(current_m_mask_vec == 1)

        if (all_vars_missing || is.null(self$models_by_pattern[[pattern_str]])) {
          predictions[pattern_indices] <- self$default_prob
        } else {
          reg_model <- self$models_by_pattern[[pattern_str]]

          X_current_pattern <- X_new_df[pattern_indices, current_m_mask_vec == 0, drop = FALSE]

          if (!is.null(reg_model$xlevels)) {
            for (var_name in names(reg_model$xlevels)) {
              if (var_name %in% names(X_current_pattern)) {
                known_levels <- reg_model$xlevels[[var_name]]
                current_vals <- X_current_pattern[[var_name]]
                
                is_unknown_level <- !(current_vals %in% known_levels)
                
                if (any(is_unknown_level)) {
                   X_current_pattern[is_unknown_level, var_name] <- NA
                }
              }
            }
          }

          pattern_predictions <- suppressWarnings(predict(reg_model, newdata = X_current_pattern, type = "response"))
          
          if (any(is.na(pattern_predictions))) {
             pattern_predictions[is.na(pattern_predictions)] <- self$default_prob
          }
          
          predictions[pattern_indices] <- pattern_predictions
        }
      }
      return(predictions)
    },

    return_params = function() {
      if (!self$return_beta) return(NULL)
    }
  )
)

library(brglm2)

RegLogPatByPatRegularized <- R6::R6Class("RegLogPatByPatRegularized",
  inherit = ImputationMethod,
  public = list(
    
    models_by_pattern = NULL,
    default_prob = NULL,

    initialize = function(name = "PbP.Brglm") {
      super$initialize(name)
      self$can_predict = TRUE  
      self$return_beta = FALSE 
      self$models_by_pattern = list()
    },

    fit = function(X, M, y, X_test = NULL, M_test = NULL) {

      X_df <- as.data.frame(X)
      M_matrix <- as.matrix(M)
      y_vec <- as.numeric(y)

      self$default_prob <- mean(y_vec, na.rm = TRUE)

      all_pattern_keys <- apply(M_matrix, 1, paste, collapse = "_")
      unique_pattern_keys <- unique(all_pattern_keys)
      
      for (pattern_str in unique_pattern_keys) {

        S_indices <- which(all_pattern_keys == pattern_str)
        current_pattern_mask_vec <- M_matrix[S_indices[1], ]
        
        # Check if there are any observed variables to train on
        if (any(current_pattern_mask_vec == 0)) {
            
          Xp <- X_df[S_indices, current_pattern_mask_vec == 0, drop = FALSE]
          yp <- y_vec[S_indices]

          keep_cols <- sapply(Xp, function(col) length(unique(col)) > 1)
          Xp_clean <- Xp[, keep_cols, drop = FALSE]
          
          # brglm2 works with a single class if necessary, but 2 is safer
          if (nrow(Xp_clean) > 0 && length(unique(yp)) >= 1) {

            model_data <- Xp_clean
            model_data$y_outcome <- yp 
            
            if (ncol(Xp_clean) > 0) {
              formula_str <- paste("y_outcome ~", paste(names(Xp_clean), collapse = " + "))
            } else {
              formula_str <- "y_outcome ~ 1"
            }

            # Use method = "brglmFit" for bias reduction (regularization)
            reg_model <- tryCatch({
              glm(as.formula(formula_str), 
                  family = binomial(), 
                  data = model_data, 
                  method = "brglmFit") 
            }, error = function(e) {
              return(NULL)
            })
            
            self$models_by_pattern[[pattern_str]] <- reg_model
          }
        }
      }
      TRUE
    },

    predict_probs = function(X_new, M_new) {
      X_new_df <- as.data.frame(X_new)
      M_new_matrix <- as.matrix(M_new)

      n_new_obs <- nrow(X_new_df)
      predictions <- numeric(n_new_obs)

      all_pattern_keys_new <- apply(M_new_matrix, 1, paste, collapse = "_")
      unique_pattern_keys_new <- unique(all_pattern_keys_new)
      
      for (pattern_str in unique_pattern_keys_new) {
        
        pattern_indices <- which(all_pattern_keys_new == pattern_str)
        current_m_mask_vec <- M_new_matrix[pattern_indices[1], ] 

        all_vars_missing <- all(current_m_mask_vec == 1)
        reg_model <- self$models_by_pattern[[pattern_str]]

        if (all_vars_missing || is.null(reg_model)) {
          predictions[pattern_indices] <- self$default_prob
        } else {
          
          X_current_pattern <- X_new_df[pattern_indices, current_m_mask_vec == 0, drop = FALSE]

          # Handle unseen factor levels (set to NA to avoid crash)
          if (!is.null(reg_model$xlevels)) {
            for (var_name in names(reg_model$xlevels)) {
              if (var_name %in% names(X_current_pattern)) {
                known_levels <- reg_model$xlevels[[var_name]]
                current_vals <- X_current_pattern[[var_name]]
                
                is_unknown_level <- !(current_vals %in% known_levels)
                
                if (any(is_unknown_level)) {
                   X_current_pattern[is_unknown_level, var_name] <- NA
                }
              }
            }
          }

          pattern_predictions <- suppressWarnings(predict(reg_model, newdata = X_current_pattern, type = "response"))
          
          if (any(is.na(pattern_predictions))) {
             pattern_predictions[is.na(pattern_predictions)] <- self$default_prob
          }
          
          predictions[pattern_indices] <- pattern_predictions
        }
      }
      return(predictions)
    },

    return_params = function() {
      if (!self$return_beta) return(NULL)
    }
  )
)


RegLogPatByPatMinObservation <- R6::R6Class("RegLogPatByPatMinObservation",
  inherit = ImputationMethod,
  public = list(

    models_by_pattern = NULL,
    default_prob = NULL,

    initialize = function(name = "PbP") {
      super$initialize(name)
      self$can_predict = TRUE
      self$return_beta = FALSE
      self$models_by_pattern = list()
    },

    fit = function(X, M, y, X_test = NULL, M_test = NULL) {

      X_df <- as.data.frame(X)
      M_matrix <- as.matrix(M)
      y_vec <- as.numeric(y)

      self$default_prob <- mean(y_vec, na.rm = TRUE)

      all_pattern_keys <- apply(M_matrix, 1, paste, collapse = "_")
      unique_pattern_keys <- unique(all_pattern_keys)

      for (pattern_str in unique_pattern_keys) {

        # Optimized matching
        S_indices <- which(all_pattern_keys == pattern_str)
        current_pattern_mask_vec <- M_matrix[S_indices[1], ]

        has_observed_vars <- any(current_pattern_mask_vec == 0)

        if (has_observed_vars) {

          Xp <- X_df[S_indices, current_pattern_mask_vec == 0, drop = FALSE]
          yp <- y_vec[S_indices]

          # --- FIX: Remove constant columns (prevents "contrasts" error) ---
          keep_cols <- sapply(Xp, function(col) length(unique(col)) > 1)
          Xp_clean <- Xp[, keep_cols, drop = FALSE]
          # -----------------------------------------------------------------

          # Determine number of effective variables after cleaning
          num_active_vars <- ncol(Xp_clean)

          # Constraint: Rows > (Variables + Intercept)
          # We use the cleaned variable count, as constant cols don't use degrees of freedom
          if (nrow(Xp_clean) > (num_active_vars + 1) && length(unique(yp)) >= 2) {

            model_data <- Xp_clean
            model_data$y_outcome <- yp

            if (ncol(Xp_clean) > 0) {
              # Safe formula construction
              vars_clean <- paste0("`", names(Xp_clean), "`")
              formula_str <- paste("y_outcome ~", paste(vars_clean, collapse = " + "))
            } else {
              formula_str <- "y_outcome ~ 1"
            }

            reg_model <- tryCatch({
              glm(as.formula(formula_str), family = binomial(), data = model_data)
            }, error = function(e) {
              message(paste("    Warning: GLM failed for pattern '", pattern_str, "'. Error: ", e$message, sep=""))
              return(NULL) 
            })

            self$models_by_pattern[[pattern_str]] <- reg_model
          } else {
            # Keeping the message for debugging, but this is expected behavior for this class
            message(paste("    Not enough data points (", nrow(Xp_clean), ") vs vars (", num_active_vars, ") for pattern '", pattern_str, "'.", sep=""))
          }
        }
      }
      TRUE
    },

    predict_probs = function(X_new, M_new) {
      X_new_df <- as.data.frame(X_new)
      M_new_matrix <- as.matrix(M_new)

      n_new_obs <- nrow(X_new_df)
      predictions <- numeric(n_new_obs)

      all_pattern_keys_new <- apply(M_new_matrix, 1, paste, collapse = "_")
      unique_pattern_keys_new <- unique(all_pattern_keys_new)
      
      for (pattern_str in unique_pattern_keys_new) {
        
        pattern_indices <- which(all_pattern_keys_new == pattern_str)
        current_m_mask_vec <- M_new_matrix[pattern_indices[1], ] 

        all_vars_missing <- all(current_m_mask_vec == 1)

        if (all_vars_missing || is.null(self$models_by_pattern[[pattern_str]])) {
          predictions[pattern_indices] <- self$default_prob
        } else {
          reg_model <- self$models_by_pattern[[pattern_str]]

          X_current_pattern <- X_new_df[pattern_indices, current_m_mask_vec == 0, drop = FALSE]

          if (!is.null(reg_model$xlevels)) {
            for (var_name in names(reg_model$xlevels)) {
              if (var_name %in% names(X_current_pattern)) {
                known_levels <- reg_model$xlevels[[var_name]]
                current_vals <- X_current_pattern[[var_name]]
                
                is_unknown_level <- !(current_vals %in% known_levels)
                
                if (any(is_unknown_level)) {
                   X_current_pattern[is_unknown_level, var_name] <- NA
                }
              }
            }
          }

          # --- FIX: added na.action = na.pass ---
          pattern_predictions <- suppressWarnings(
            predict(reg_model, newdata = X_current_pattern, type = "response", na.action = na.pass)
          )
          
          if (any(is.na(pattern_predictions))) {
             pattern_predictions[is.na(pattern_predictions)] <- self$default_prob
          }

          predictions[pattern_indices] <- pattern_predictions
        }
      }
      return(predictions)
    },

    return_params = function() {
      if (!self$return_beta) return(NULL)
    }
  )
)


CompleteCase <- R6::R6Class("CompleteCase",
  inherit = ImputationMethod,
  public = list(
    reg = NULL,                  
    default_prob = NULL,         

    initialize = function(name = "CC") {
      super$initialize(name)
      self$can_predict = FALSE
      self$return_beta = TRUE
      self$reg = NULL
      self$default_prob = 0.5 
    },

    fit = function(X, M, y, X_test = NULL, M_test = NULL) {
      self$can_predict = FALSE
      self$return_beta = TRUE
      self$reg = NULL

      X_df <- as.data.frame(X)
      M_matrix <- as.matrix(M)
      y_vec <- as.numeric(y)

      self$default_prob <- mean(y_vec, na.rm = TRUE)

      complete_case_indices <- apply(M_matrix == 0, 1, all)
      
      X_cc <- X_df[complete_case_indices, , drop = FALSE]
      y_cc <- y_vec[complete_case_indices]

      num_complete_cases <- nrow(X_cc)


      if (num_complete_cases > 0 && sum(y_cc == 0) > 0 && sum(y_cc == 1) > 0) {
        data_for_glm <- X_cc
        data_for_glm$y_outcome <- y_cc

        if (ncol(X_cc) > 0) {
          formula_str <- paste("y_outcome ~", paste(names(X_cc), collapse = " + "))
        } else {
          formula_str <- "y_outcome ~ 1"
          cat("  No features in complete cases. Training intercept-only model.\n")
        }

        self$reg <- tryCatch({
          glm(as.formula(formula_str), family = binomial(), data = data_for_glm)
        }, error = function(e) {
          message(paste("  Warning: GLM failed for complete cases. Error: ", e$message, sep=""))
          self$reg <- NULL
          return(NULL)
        })
      } else {
        cat("  Insufficient complete cases or only one class in complete cases. No model trained.\n")
        self$reg <- NULL
      }
      TRUE
    },

    predict = function(X, M) {
      return(NULL)
    },

    predict_probs = function(X, M) {
      return(NULL)
    },

    return_params = function() {

      model_coef <- coef(self$reg)
      intercept <- model_coef[1]
      coefficients <- model_coef[-1]

      names(intercept) <- NULL
      names(coefficients) <- NULL

      coef_str <- paste(coefficients, collapse = ", ")
      int_str <- as.character(intercept)

      return(sprintf("[[%s], [%s]]", coef_str, int_str))
    }
  )
)


RegLogPatByPatMinObservationPreDefined <- R6::R6Class("RegLogPatByPatMinObservationPreDefined",
        inherit = ImputationMethod,
        public = list(
          
          models_by_pattern = NULL,
          default_prob = NULL,
          k = 5,
          
          initialize = function(name = "PbP", k=5) {
            super$initialize(name)
            self$can_predict = TRUE
            self$return_beta = FALSE
            self$models_by_pattern = list()
            self$k = k
          },
          
          fit = function(X, M, y, X_test = NULL, M_test = NULL) {
            
            X_df <- as.data.frame(X)
            M_matrix <- as.matrix(M)
            y_vec <- as.numeric(y)
            
            self$default_prob <- mean(y_vec, na.rm = TRUE)
            
            all_pattern_keys <- apply(M_matrix, 1, paste, collapse = "_")
            unique_pattern_keys <- unique(all_pattern_keys)
            
            for (pattern_str in unique_pattern_keys) {
              
              # Optimized matching
              S_indices <- which(all_pattern_keys == pattern_str)
              current_pattern_mask_vec <- M_matrix[S_indices[1], ]
              
              has_observed_vars <- any(current_pattern_mask_vec == 0)
              
              if (has_observed_vars) {
                
                Xp <- X_df[S_indices, current_pattern_mask_vec == 0, drop = FALSE]
                yp <- y_vec[S_indices]
                
                keep_cols <- sapply(Xp, function(col) length(unique(col)) > 1)
                Xp_clean <- Xp[, keep_cols, drop = FALSE]

                num_active_vars <- ncol(Xp_clean)
                
                if (nrow(Xp_clean) >= self$k && length(unique(yp)) >= 2) {
                  
                  model_data <- Xp_clean
                  model_data$y_outcome <- yp
                  
                  if (ncol(Xp_clean) > 0) {
                    vars_clean <- paste0("`", names(Xp_clean), "`")
                    formula_str <- paste("y_outcome ~", paste(vars_clean, collapse = " + "))
                  } else {
                    formula_str <- "y_outcome ~ 1"
                  }
                  
                  reg_model <- tryCatch({
                    glm(as.formula(formula_str), family = binomial(), data = model_data)
                  }, error = function(e) {
                    message(paste("    Warning: GLM failed for pattern '", pattern_str, "'. Error: ", e$message, sep=""))
                    return(NULL) 
                  })
                  
                  self$models_by_pattern[[pattern_str]] <- reg_model
                } else {
                  message(paste("    Not enough data points (", nrow(Xp_clean), ") vs vars (", num_active_vars, ") for pattern '", pattern_str, "'.", sep=""))
                }
              }
            }
            TRUE
          },
          
          predict_probs = function(X_new, M_new) {
            X_new_df <- as.data.frame(X_new)
            M_new_matrix <- as.matrix(M_new)
            
            n_new_obs <- nrow(X_new_df)
            predictions <- numeric(n_new_obs)
            
            all_pattern_keys_new <- apply(M_new_matrix, 1, paste, collapse = "_")
            unique_pattern_keys_new <- unique(all_pattern_keys_new)
            
            for (pattern_str in unique_pattern_keys_new) {
              
              pattern_indices <- which(all_pattern_keys_new == pattern_str)
              current_m_mask_vec <- M_new_matrix[pattern_indices[1], ] 
              
              all_vars_missing <- all(current_m_mask_vec == 1)
              
              if (all_vars_missing || is.null(self$models_by_pattern[[pattern_str]])) {
                predictions[pattern_indices] <- self$default_prob
              } else {
                reg_model <- self$models_by_pattern[[pattern_str]]
                
                X_current_pattern <- X_new_df[pattern_indices, current_m_mask_vec == 0, drop = FALSE]
                
                if (!is.null(reg_model$xlevels)) {
                  for (var_name in names(reg_model$xlevels)) {
                    if (var_name %in% names(X_current_pattern)) {
                      known_levels <- reg_model$xlevels[[var_name]]
                      current_vals <- X_current_pattern[[var_name]]
                      
                      is_unknown_level <- !(current_vals %in% known_levels)
                      
                      if (any(is_unknown_level)) {
                        X_current_pattern[is_unknown_level, var_name] <- NA
                      }
                    }
                  }
                }
                
                pattern_predictions <- suppressWarnings(
                  predict(reg_model, newdata = X_current_pattern, type = "response", na.action = na.pass)
                )
                
                if (any(is.na(pattern_predictions))) {
                  pattern_predictions[is.na(pattern_predictions)] <- self$default_prob
                }
                
                predictions[pattern_indices] <- pattern_predictions
              }
            }
            return(predictions)
          },
          
          return_params = function() {
            if (!self$return_beta) return(NULL)
          }
        )
)

RegLogPatByPatHybrid <- R6::R6Class("RegLogPatByPatHybrid",
  inherit = ImputationMethod,
  public = list(
    k = 3,
    default_prob = NULL,
    feature_names = NULL,
    factor_levels = NULL,
    pooled_imputation = NULL,
    pooled_keep = NULL,
    pooled_model = NULL,
    specialists = NULL,
    last_coverage = NA_real_,

    initialize = function(name = "PbP.Hybrid", k = 3) {
      super$initialize(name)
      self$can_predict = TRUE
      self$return_beta = FALSE
      self$k = k
      self$specialists = list()
    },

    prepare_frame = function(X, is_train = FALSE) {
      df <- as.data.frame(X, stringsAsFactors = FALSE)
      if (is_train) {
        self$feature_names <- paste0("feature_", seq_len(ncol(df)))
        self$factor_levels <- list()
      }
      names(df) <- self$feature_names
      for (col_name in self$feature_names) {
        col <- df[[col_name]]
        if (is_train) {
          if (is.character(col) || is.factor(col)) {
            vals <- as.character(col)
            lv <- sort(unique(vals[!is.na(vals)]))
            self$factor_levels[[col_name]] <- lv
            df[[col_name]] <- factor(vals, levels = lv)
          }
        } else if (!is.null(self$factor_levels[[col_name]])) {
          df[[col_name]] <- factor(as.character(col), levels = self$factor_levels[[col_name]])
        }
      }
      df
    },

    fit = function(X, M, y, X_test = NULL, M_test = NULL) {
      y_vec <- as.numeric(y)
      self$default_prob <- mean(y_vec, na.rm = TRUE)
      M_mat <- matrix(as.logical(as.matrix(M)), nrow = nrow(as.data.frame(X)), ncol = ncol(as.data.frame(X)))
      X_df <- self$prepare_frame(X, is_train = TRUE)
      for (j in seq_len(ncol(X_df))) {
        if (any(M_mat[, j])) {
          X_df[[j]][M_mat[, j]] <- NA
        }
      }

      X_pool <- X_df
      self$pooled_imputation <- list()
      dropped <- character()
      for (col_name in names(X_pool)) {
        col <- X_pool[[col_name]]
        known <- col[!is.na(col)]
        if (!length(known)) {
          dropped <- c(dropped, col_name)
          next
        }
        if (is.numeric(col)) {
          val <- mean(known)
        } else {
          vals <- sort(unique(known))
          val <- vals[which.max(tabulate(match(known, vals)))]
        }
        self$pooled_imputation[[col_name]] <- val
        if (any(is.na(col))) {
          X_pool[[col_name]][is.na(col)] <- val
        }
        if (length(unique(X_pool[[col_name]])) <= 1L) {
          dropped <- c(dropped, col_name)
        }
      }
      self$pooled_keep <- setdiff(names(X_pool), dropped)
      pool_train <- droplevels(X_pool[, self$pooled_keep, drop = FALSE])
      self$pooled_model <- tryCatch(
        suppressWarnings(
          if (ncol(pool_train)) {
            glm(.outcome ~ ., data = cbind(pool_train, .outcome = y_vec), family = binomial())
          } else {
            glm(.outcome ~ 1, data = data.frame(.outcome = y_vec), family = binomial())
          }
        ),
        error = function(e) NULL
      )

      self$specialists <- list()
      if (!is.infinite(self$k)) {
        pattern_keys <- apply(M_mat, 1L, function(r) paste(as.integer(r), collapse = "_"))
        for (key in unique(pattern_keys)) {
          tr <- which(pattern_keys == key)
          observed <- !M_mat[tr[1L], ]
          if (!any(observed)) next
          yp <- y_vec[tr]
          if (length(unique(yp)) < 2L) next
          xp <- X_df[tr, observed, drop = FALSE]
          keep <- vapply(xp, function(z) length(unique(z[!is.na(z)])) > 1L, logical(1))
          xp <- droplevels(xp[, keep, drop = FALSE])
          p_m <- tryCatch(
            if (ncol(xp)) ncol(model.matrix(~ ., xp)) else 1L,
            error = function(e) NA_integer_
          )
          if (is.na(p_m)) next
          ratio <- length(tr) / p_m
          if (ratio < self$k) next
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
            self$specialists[[key]] <- list(
              model = fit_m,
              cols = names(xp),
              p_m = p_m,
              n_m = length(tr),
              ratio = ratio
            )
          }
        }
      }
      TRUE
    },

    predict_probs = function(X_new, M_new) {
      X_raw <- as.data.frame(X_new, stringsAsFactors = FALSE)
      n_new <- nrow(X_raw)
      M_mat <- matrix(as.logical(as.matrix(M_new)), nrow = n_new, ncol = ncol(X_raw))
      X_df <- self$prepare_frame(X_new, is_train = FALSE)
      for (j in seq_len(ncol(X_df))) {
        if (any(M_mat[, j])) {
          X_df[[j]][M_mat[, j]] <- NA
        }
      }

      X_pool <- X_df
      for (col_name in self$pooled_keep) {
        if (any(is.na(X_pool[[col_name]]))) {
          X_pool[[col_name]][is.na(X_pool[[col_name]])] <- self$pooled_imputation[[col_name]]
        }
      }
      pool_test <- X_pool[, self$pooled_keep, drop = FALSE]
      pooled_probs <- if (is.null(self$pooled_model)) {
        rep(self$default_prob, n_new)
      } else {
        tryCatch(
          as.numeric(suppressWarnings(predict(self$pooled_model, newdata = pool_test, type = "response", na.action = na.pass))),
          error = function(e) rep(self$default_prob, n_new)
        )
      }
      bad_pool <- !is.finite(pooled_probs)
      if (any(bad_pool)) {
        pooled_probs[bad_pool] <- self$default_prob
      }

      preds <- pooled_probs
      used_spec <- rep(FALSE, n_new)
      if (!is.infinite(self$k) && length(self$specialists)) {
        pattern_keys <- apply(M_mat, 1L, function(r) paste(as.integer(r), collapse = "_"))
        for (key in unique(pattern_keys)) {
          spec <- self$specialists[[key]]
          if (is.null(spec)) next
          te <- which(pattern_keys == key)
          x_sub <- X_df[te, spec$cols, drop = FALSE]
          if (!is.null(spec$model$xlevels)) {
            for (var_name in names(spec$model$xlevels)) {
              if (var_name %in% names(x_sub)) {
                known_levels <- spec$model$xlevels[[var_name]]
                vals <- as.character(x_sub[[var_name]])
                vals[!(vals %in% known_levels)] <- NA_character_
                x_sub[[var_name]] <- factor(vals, levels = known_levels)
              }
            }
          }
          spec_probs <- tryCatch(
            as.numeric(suppressWarnings(predict(spec$model, newdata = x_sub, type = "response", na.action = na.pass))),
            error = function(e) rep(NA_real_, length(te))
          )
          ok <- is.finite(spec_probs)
          if (any(ok)) {
            preds[te[ok]] <- spec_probs[ok]
            used_spec[te[ok]] <- TRUE
          }
        }
      }
      self$last_coverage <- mean(used_spec)
      preds
    },

    return_params = function() {
      if (!self$return_beta) return(NULL)
    }
  )
)






