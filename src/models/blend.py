import numpy as np
from sklearn.linear_model import LinearRegression

def mean_blend(oof_list, weights=None):
    mat = np.vstack(oof_list).T
    if weights is None:
        return mat.mean(axis=1)
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    return mat @ w

def weighted_blend_fit(oof_list, y, positive=True, intercept=False):
    X = np.vstack(oof_list).T
    reg = LinearRegression(positive=positive, fit_intercept=intercept)
    reg.fit(X, y)
    w = reg.coef_.astype(float)
    w = w / w.sum()
    oof_pred = X @ w
    return w, oof_pred

def apply_weights(preds_list, weights):
    X = np.vstack(preds_list).T
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    return X @ w