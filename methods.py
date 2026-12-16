import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.linear_model import Perceptron

from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from scipy.stats import norm, multivariate_normal

from SAEM import MissGLM

import warnings

warnings.filterwarnings("ignore")



def angular_error_beta(beta0, beta1):
    return np.arccos(np.dot(beta0, beta1) / (np.linalg.norm(beta0) * np.linalg.norm(beta1)))

def mse_error_beta(beta0, beta1):
    return np.mean((beta0 - beta1) ** 2)


class Classification:
    def __init__(self, name=""):
        self.name = name  # Name will use for plot

    def classification_error(self, X, M, y):
        return np.mean(np.abs(self.predict(X, M) - y))  # Classes are either 0 or 1
    
    def probability_error(self, X, M, y_probs, l=2):
        pred_probs = self.predict_probs(X, M)
        return np.linalg.norm(y_probs - pred_probs, l) / len(y_probs)


class RegLog05imputation(Classification):
    def __init__(self, name="05.IMP"):
        super().__init__(name)

        self.can_predict = True
        self.return_beta = True

    def fit(self, X, M, y):
        Xp = X.copy()
        Xp[M == 1] = 0.5
        self.reg = LogisticRegression(penalty=None).fit(
            Xp, y
        )

    def predict_probs(self, X, M):
        Xp = X.copy()
        Xp[M == 1] = 0.5
        return self.reg.predict_proba(Xp)[:, 1]

    def predict(self, X, M):
        Xp = X.copy()
        Xp[M == 1] = 0.5
        return self.reg.predict(Xp)
    
    def angular_error(self, true_beta):
        beta_hat = self.reg.coef_.ravel()
        return angular_error_beta(true_beta, beta_hat)
    
    def mse_error(self, true_beta):
        beta_hat = self.reg.coef_.ravel()
        return mse_error_beta(true_beta, beta_hat)
    
    def return_params(self):
        return [self.reg.coef_.ravel().tolist(), self.reg.intercept_.tolist()]


class RegLog05Mimputation(Classification):

    def __init__(self, name="05.IMP.M"):
        super().__init__(name)

        self.can_predict = True
        self.return_beta = True

    def fit(self, X, M, y):
        Xp = X.copy()
        Xp[M == 1] = 0.5
        # concat X and M
        Xp = np.hstack((Xp, M))
        self.reg = LogisticRegression(penalty=None).fit(
            Xp, y
        )

    def predict_probs(self, X, M):
        Xp = X.copy()
        Xp[M == 1] = 0.5
        Xp = np.hstack((Xp, M))
        return self.reg.predict_proba(Xp)[:, 1]

    def predict(self, X, M):
        Xp = X.copy()
        Xp[M == 1] = 0.5
        Xp = np.hstack((Xp, M))
        return self.reg.predict(Xp)
    
    def angular_error(self, true_beta):
        beta_hat = self.reg.coef_.ravel()
        return angular_error_beta(true_beta, beta_hat)
    
    def mse_error(self, true_beta):
        beta_hat = self.reg.coef_.ravel()
        return mse_error_beta(true_beta, beta_hat)
    
    def return_params(self):
        return [self.reg.coef_.ravel().tolist(), self.reg.intercept_.tolist()]


class RegLogMeanimputation(Classification):


    def __init__(self, name="Mean.IMP"):
        super().__init__(name)

        self.can_predict = True
        self.return_beta = True


    def fit(self, X, M, y):
        Xp = X.copy()

        for j in range(X.shape[1]):
            mean_j = np.nanmean(X[:,j])
            Xp[M[:,j] == 1, j] = mean_j
        
        self.reg = LogisticRegression(penalty=None).fit(
            Xp, y
        )

    def predict_probs(self, X, M):
        Xp = X.copy()
        for j in range(X.shape[1]):
            Xp[M[:,j] == 1, j] = np.nanmean(X[:,j])
        return self.reg.predict_proba(Xp)[:, 1]

    def predict(self, X, M):
        Xp = X.copy()
        for j in range(X.shape[1]):
            Xp[M[:,j] == 1, j] = np.nanmean(X[:,j])
        return self.reg.predict(Xp)
    
    def angular_error(self, true_beta):
        beta_hat = self.reg.coef_.ravel()
        return angular_error_beta(true_beta, beta_hat)
    
    def mse_error(self, true_beta):
        beta_hat = self.reg.coef_.ravel()
        return mse_error_beta(true_beta, beta_hat)  

    def return_params(self):
        return [self.reg.coef_.ravel().tolist(), self.reg.intercept_.tolist()]

    

class RegLogMeanMimputation(Classification):


    def __init__(self, name="Mean.IMP.M"):
        super().__init__(name)

        self.can_predict = True
        self.return_beta = True


    def fit(self, X, M, y):
        Xp = X.copy()
        self.mean_cols = np.nanmean(X, axis=0)
        for j in range(X.shape[1]):
            mean_j = self.mean_cols[j]
            Xp[M[:,j] == 1, j] = mean_j

        # concat X and M
        Xp = np.hstack((Xp, M))
        
        self.reg = LogisticRegression(penalty=None).fit(
            Xp, y
        )

    def predict_probs(self, X, M):
        Xp = X.copy()
        for j in range(X.shape[1]):
            Xp[M[:,j] == 1, j] = self.mean_cols[j]

        Xp = np.hstack((Xp, M))

        return self.reg.predict_proba(Xp)[:, 1]

    def predict(self, X, M):
        Xp = X.copy()
        for j in range(X.shape[1]):
            Xp[M[:,j] == 1, j] = np.nanmean(X[:,j])

        Xp = np.hstack((Xp, M))

        return self.reg.predict(Xp)
    
    def angular_error(self, true_beta):
        beta_hat = self.reg.coef_.ravel()
        return angular_error_beta(true_beta, beta_hat)
    
    def mse_error(self, true_beta):
        beta_hat = self.reg.coef_.ravel()
        return mse_error_beta(true_beta, beta_hat)
    
    def return_params(self):
        return [self.reg.coef_.ravel().tolist(), self.reg.intercept_.tolist()]


    
class RegLogICEimputation(Classification):


    def __init__(self, name="ICE.IMP"):
        super().__init__(name)

        self.can_predict = True
        self.return_beta = True

    def fit(self, X, M, y):
        Xp = X.copy()
        self.imp_mean = IterativeImputer(random_state=0, sample_posterior=True)
        self.imp_mean.fit(Xp)
        Xp = self.imp_mean.transform(Xp)
        self.reg = LogisticRegression(penalty=None).fit(
           Xp, y
        )

    def predict(self, X, M):
        Xp = X.copy()
        Xp = self.imp_mean.transform(Xp)
        return self.reg.predict(Xp, M)
    
    def predict_probs(self, X, M):
        Xp = X.copy()
        Xp = self.imp_mean.transform(Xp)
        return self.reg.predict_proba(Xp)[:, 1]
    
    def angular_error(self, true_beta):
        beta_hat = self.reg.coef_.ravel()
        return angular_error_beta(true_beta, beta_hat)
    
    def mse_error(self, true_beta):
        beta_hat = self.reg.coef_.ravel()
        return mse_error_beta(true_beta, beta_hat)
    
    def return_params(self):
        return [self.reg.coef_.ravel().tolist(), self.reg.intercept_.tolist()]


class RegLogICEMimputation(Classification):


    def __init__(self, name="ICE.IMP.M"):
        super().__init__(name)

        self.can_predict = True
        self.return_beta = True


    def fit(self, X, M, y):
        Xp = X.copy()
        self.imp_mean = IterativeImputer(random_state=0, sample_posterior=True)
        self.imp_mean.fit(Xp)
        Xp = self.imp_mean.transform(Xp)
        # concat X and M
        Xp = np.hstack((Xp, M))
        self.reg = LogisticRegression(penalty=None).fit(
           Xp, y
        )

    def predict(self, X, M):
        Xp = X.copy()
        Xp = self.imp_mean.transform(Xp)
        Xp = np.hstack((Xp, M))
        return self.reg.predict(Xp, M)
    
    def predict_probs(self, X, M):
        Xp = X.copy()
        Xp = self.imp_mean.transform(Xp)
        Xp = np.hstack((Xp, M))
        return self.reg.predict_proba(Xp)[:, 1]
    
    def angular_error(self, true_beta):
        beta_hat = self.reg.coef_.ravel()
        return angular_error_beta(true_beta, beta_hat)
    
    def mse_error(self, true_beta):
        beta_hat = self.reg.coef_.ravel()
        return mse_error_beta(true_beta, beta_hat)
    
    def return_params(self):
        return [self.reg.coef_.ravel().tolist(), self.reg.intercept_.tolist()]

class RegLogICEYimputation(Classification):
    def __init__(self, name="ICEY.IMP"):
        super().__init__(name)

        self.can_predict = True
        self.return_beta = True
    def fit(self, X, M, y):
        Xp = X.copy()
        data = np.hstack((X, y.reshape(-1, 1)))
        self.imp_mean = IterativeImputer(random_state=0, sample_posterior=True)
        self.imp_mean.fit(data)
        data_imputed = self.imp_mean.transform(data)
        Xp = data_imputed[:, :-1]
        self.reg = LogisticRegression(penalty=None).fit(
            Xp, y
        ) 

    def predict(self, X, M):
        Xp = X.copy()
        data = np.hstack((X, np.zeros(X.shape[0]).reshape(-1, 1)))
        data[:,-1] = np.nan
        data_imputed = self.imp_mean.transform(data)
        Xp = data_imputed[:, :-1]
        return self.reg.predict(Xp)
    
    def predict_probs(self, X, M):
        Xp = X.copy()
        data = np.hstack((X, np.zeros(X.shape[0]).reshape(-1, 1)))
        data[:,-1] = np.nan
        data_imputed = self.imp_mean.transform(data)
        Xp = data_imputed[:, :-1]
        return self.reg.predict_proba(Xp)[:, 1]

    def angular_error(self, true_beta):
        beta_hat = self.reg.coef_.ravel()
        return angular_error_beta(true_beta, beta_hat)
    
    def mse_error(self, true_beta):
        beta_hat = self.reg.coef_.ravel()
        return mse_error_beta(true_beta, beta_hat)

    def return_params(self):
        return [self.reg.coef_.ravel().tolist(), self.reg.intercept_.tolist()]


class RegLogICEYMimputation(Classification):
    def __init__(self, name="ICEY.IMP.M"):
        super().__init__(name)

        self.can_predict = True
        self.return_beta = True
    def fit(self, X, M, y):
        Xp = X.copy()
        data = np.hstack((X, y.reshape(-1, 1)))
        self.imp_mean = IterativeImputer(random_state=0, sample_posterior=True)
        self.imp_mean.fit(data)
        data_imputed = self.imp_mean.transform(data)
        Xp = data_imputed[:, :-1]
        Xp = np.hstack((Xp, M))
        self.reg = LogisticRegression(penalty=None).fit(
            Xp, y
        ) 

    def predict(self, X, M):
        Xp = X.copy()
        data = np.hstack((X, np.zeros(X.shape[0]).reshape(-1, 1)))
        data[:,-1] = np.nan
        data_imputed = self.imp_mean.transform(data)
        Xp = data_imputed[:, :-1]
        Xp = np.hstack((Xp, M))
        return self.reg.predict(Xp)
    
    def predict_probs(self, X, M):
        Xp = X.copy()
        data = np.hstack((X, np.zeros(X.shape[0]).reshape(-1, 1)))
        data[:,-1] = np.nan
        data_imputed = self.imp_mean.transform(data)
        Xp = data_imputed[:, :-1]
        Xp = np.hstack((Xp, M))
        return self.reg.predict_proba(Xp)[:, 1]

    def angular_error(self, true_beta):
        beta_hat = self.reg.coef_.ravel()
        return angular_error_beta(true_beta, beta_hat)
    
    def mse_error(self, true_beta):
        beta_hat = self.reg.coef_.ravel()
        return mse_error_beta(true_beta, beta_hat)

    def return_params(self):
        return [self.reg.coef_.ravel().tolist(), self.reg.intercept_.tolist()]

from sklearn.linear_model import LogisticRegression
import numpy as np

class CompleteCase(Classification):
    def __init__(self, name="CC"):
        super().__init__(name)
        self.can_predict = False
        self.return_beta = True
        self.used_not_all_columns = False
        self.remove_col = []
        self.reg = None  # Initialize logistic regression model

    def fit(self, X, M, y):
        """Fit complete-case logistic regression, handling edge cases."""
        
        self.can_predict = False
        self.return_beta = True
        self.used_not_all_columns = False
        self.remove_col = []
        self.reg = None  # Initialize logistic regression model

        n_samples, n_features = X.shape
        self.d = n_features
        self.X, self.M, self.y = X.copy(), M.copy(), y.copy()

        # Identify complete cases (rows without missing values)
        self.indices = np.all(self.M == 0, axis=1)

        if np.sum(self.indices) <= 1:  # If too few complete cases
            self.used_not_all_columns = True
            self.collapse = False

            while np.sum(self.indices) <= 1:  # Iteratively remove columns with most missing values
                print("Removing column with most missing values")
                na_count = np.sum(self.M, axis=0)

                if np.all(na_count == n_samples):  # If all columns have missing values
                    self.collapse = True
                    break

                col_with_most_na = np.argmax(na_count)
                self.remove_col.append(col_with_most_na)
                self.M = np.delete(self.M, col_with_most_na, axis=1)
                self.X = np.delete(self.X, col_with_most_na, axis=1)
                self.indices = np.all(self.M == 0, axis=1)

            if self.collapse:
                print("All columns had missing values. Imputing randomly.")
                self.X = np.random.normal(size=(n_samples, n_features))  # Random imputation

        # Ensure at least one sample of each class in the complete cases
        unique_classes, class_counts = np.unique(self.y[self.indices], return_counts=True)
        if len(unique_classes) == 1:  # If only one class remains
            for i in range(len(self.indices)):
                if self.indices[i]:
                    self.y[i] = 1 - self.y[i]  # Flip one sample to ensure both classes exist
                    break

        # Train logistic regression
        self.reg = LogisticRegression().fit(self.X[self.indices], self.y[self.indices])

    def predict(self, X, M):
        """Predict class labels."""
        if self.reg is None:
            raise ValueError("Model has not been trained. Call `fit` first.")
        return self.reg.predict(X)

    def predict_probs(self, X, M):
        """Predict probabilities."""
        if self.reg is None:
            raise ValueError("Model has not been trained. Call `fit` first.")
        return self.reg.predict_proba(X)[:, 1]

    def return_params(self):
        """Return model parameters, handling column removal cases."""
        if self.reg is None:
            return None
        
        beta = self.reg.coef_.ravel()
        intercept = self.reg.intercept_.tolist()

        if self.used_not_all_columns and (not self.collapse):
            # Restore beta to original feature space
            print(beta)
            print(self.remove_col)
            kept_cols = np.setdiff1d(np.arange(self.d), self.remove_col)
            print(kept_cols)
            full_beta = np.zeros(self.d)
            full_beta[kept_cols] = beta
            beta = full_beta
            print(beta)

        return [beta.tolist(), intercept]



class RegLogPatByPat(Classification):

    def __init__(self, name="ICEY.IMP.M"):
        super().__init__(name)

        self.can_predict = True
        self.return_beta = False

    def fit(self, X, M, y):
        self.X = X.copy()
        self.M = M
        self.y = y
        self.dic = {}
        for i in range(len(M)):
            indices_0 = np.array(self.y == 0) & np.all(M == M[i], axis=1)
            indices_1 = np.array(self.y == 1) & np.all(M == M[i], axis=1)
            if (
                not (str(M[i]) in self.dic)
                and np.prod(M[i]) == 0  # at least one observed
                and sum(indices_0) > 0  # pattern with at least one 0
                and sum(indices_1) > 0  # pattern with at least one 1
            ):
                n = len(self.X)
                S = np.asarray(
                    [np.prod(M[j] == M[i]) for j in range(n)]
                )
                
                Xp = self.X[S == 1][:, M[i] == 0]
                yp = self.y[S == 1]
                reg = LogisticRegression(n_jobs=-1, penalty=None).fit(
                    np.array(Xp, ndmin=2), yp
                )
                self.dic[str(self.M[i])] = reg

    def pred(self, X, m):
        m = np.asarray(m)
        if not (str(m) in self.dic) or np.prod(m) == 1:
            return np.random.binomial(n=1, p=0.5)
        else:
            reg = self.dic[str(m)]
            return reg.predict(np.array(X[m == 0], ndmin=2))[0]
        
    def pred_probs(self, X, m):
        m = np.asarray(m)
        if not (str(m) in self.dic) or np.prod(m) == 1:
            return 0.5
        else:
            reg = self.dic[str(m)]
            return reg.predict_proba(np.array(X[m == 0], ndmin=2))[0, 1]

    def predict(self, X, M):
        n = len(X)
        prediction = np.array([self.pred(X[i], M[i]) for i in range(n)], ndmin=2)
        return prediction
    
    def predict_probs(self, X, M):
        n = len(X)
        prediction = np.array([self.pred_probs(X[i], M[i]) for i in range(n)], ndmin=2).ravel()
        return prediction


class SAEM_python(Classification):

    def __init__(self, name="PY.SAEM"):
        super().__init__(name)

        self.can_predict = True
        self.return_beta = True

    def fit(self, X, M, y):
        Xp = X.copy()
        self.model = MissGLM(ll_obs_cal=False, var_cal=False, maxruns=1000)
        self.model.fit(Xp, y, save_trace=False)

    def predict_probs(self, X, M):
        Xp = X.copy()
        y_probs = self.model.predict_proba(Xp, method="map")[:,1]
        return y_probs
    
    def return_params(self):
        return [self.model.coef_.ravel()[1:].tolist(), self.model.coef_.ravel()[0].ravel().tolist()]


class RegLogPatByPatHybrid(Classification):
    def __init__(self, name="PbP.Hybrid", k=3.0):
        super().__init__(name)
        self.k = float(k)
        self.can_predict = True
        self.return_beta = False
        self.default_prob = 0.5
        self.mean_cols = None
        self.pooled_keep = None
        self.pooled_reg = None
        self.specialists = {}
        self.last_coverage = np.nan

    def fit(self, X, M, y):
        X_arr = np.asarray(X, dtype=float)
        M_arr = np.asarray(M, dtype=int)
        y_arr = np.asarray(y, dtype=int)
        self.default_prob = float(np.mean(y_arr))

        Xp = X_arr.copy()
        Xp[M_arr == 1] = np.nan
        self.mean_cols = np.nanmean(Xp, axis=0)
        keep = []
        for j in range(Xp.shape[1]):
            if np.isnan(self.mean_cols[j]):
                continue
            col = Xp[:, j]
            col[np.isnan(col)] = self.mean_cols[j]
            if np.unique(col).size > 1:
                keep.append(j)
        self.pooled_keep = np.asarray(keep, dtype=int)
        self.pooled_reg = None
        if self.pooled_keep.size > 0 and np.unique(y_arr).size == 2:
            try:
                self.pooled_reg = LogisticRegression(penalty=None, max_iter=1000).fit(
                    Xp[:, self.pooled_keep], y_arr
                )
            except Exception:
                self.pooled_reg = None

        self.specialists = {}
        if not np.isinf(self.k):
            keys = [tuple(row.tolist()) for row in M_arr]
            by_key = {}
            for idx, key in enumerate(keys):
                by_key.setdefault(key, []).append(idx)
            for key, idxs in by_key.items():
                obs_cols = np.where(np.asarray(key) == 0)[0]
                if obs_cols.size == 0:
                    continue
                yp = y_arr[idxs]
                if np.unique(yp).size < 2:
                    continue
                X_sub = X_arr[np.ix_(idxs, obs_cols)]
                active = np.array([np.unique(X_sub[:, c]).size > 1 for c in range(X_sub.shape[1])], dtype=bool)
                active_cols = obs_cols[active]
                p_m = int(active_cols.size + 1)
                if len(idxs) / p_m < self.k:
                    continue
                if active_cols.size == 0:
                    self.specialists[key] = (None, active_cols, float(np.mean(yp)))
                else:
                    try:
                        reg = LogisticRegression(penalty=None, max_iter=1000).fit(
                            X_arr[np.ix_(idxs, active_cols)], yp
                        )
                        self.specialists[key] = (reg, active_cols, None)
                    except Exception:
                        continue

    def predict_probs(self, X, M):
        X_arr = np.asarray(X, dtype=float)
        M_arr = np.asarray(M, dtype=int)
        n = X_arr.shape[0]
        Xp = X_arr.copy()
        Xp[M_arr == 1] = np.nan
        for j in self.pooled_keep:
            mask_na = np.isnan(Xp[:, j])
            if np.any(mask_na):
                Xp[mask_na, j] = self.mean_cols[j]
        if self.pooled_reg is not None and self.pooled_keep.size > 0:
            try:
                pooled_probs = self.pooled_reg.predict_proba(Xp[:, self.pooled_keep])[:, 1]
            except Exception:
                pooled_probs = np.full(n, self.default_prob, dtype=float)
        else:
            pooled_probs = np.full(n, self.default_prob, dtype=float)
        bad_pool = ~np.isfinite(pooled_probs)
        if np.any(bad_pool):
            pooled_probs[bad_pool] = self.default_prob

        preds = pooled_probs.copy()
        used = np.zeros(n, dtype=bool)
        if not np.isinf(self.k) and self.specialists:
            keys = [tuple(row.tolist()) for row in M_arr]
            by_key = {}
            for idx, key in enumerate(keys):
                by_key.setdefault(key, []).append(idx)
            for key, idxs in by_key.items():
                if key not in self.specialists:
                    continue
                reg, active_cols, const_prob = self.specialists[key]
                if const_prob is not None:
                    preds[idxs] = const_prob
                    used[idxs] = True
                else:
                    try:
                        p_spec = reg.predict_proba(X_arr[np.ix_(idxs, active_cols)])[:, 1]
                        ok = np.isfinite(p_spec)
                        idx_arr = np.asarray(idxs, dtype=int)
                        preds[idx_arr[ok]] = p_spec[ok]
                        used[idx_arr[ok]] = True
                    except Exception:
                        continue
        self.last_coverage = float(np.mean(used))
        return preds

    def predict(self, X, M):
        return (self.predict_probs(X, M) >= 0.5).astype(int)

