from typing import Dict, List
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from sklearn.metrics import root_mean_squared_error

def train_xgb_cv(
    train_fe: pd.DataFrame,
    test_fe: pd.DataFrame,
    feature_cols: List[str],
    seed: int = 42,
    params: Dict = None,
    n_estimators: int = 10000,
    es_rounds: int = 200,
) -> Dict:
    if params is None:
        params = dict(
            objective="reg:squarederror",
            eval_metric="rmse",
            learning_rate=0.05,
            max_depth=6,
            min_child_weight=1.0,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            reg_alpha=0.0,
            tree_method="hist",
            random_state=seed,
            n_jobs=-1,
            early_stopping_rounds=es_rounds,
            verbosity=0,
        )

    folds = sorted(train_fe["fold"].unique())
    oof = np.zeros(len(train_fe))
    test_pred = np.zeros(len(test_fe))
    cv_scores, models = [], []

    for fold_id in folds:
        tr_idx = train_fe.index[train_fe["fold"] != fold_id]
        va_idx = train_fe.index[train_fe["fold"] == fold_id]

        X_tr, y_tr = train_fe.loc[tr_idx, feature_cols], train_fe.loc[tr_idx, "Strength"]
        X_va, y_va = train_fe.loc[va_idx, feature_cols], train_fe.loc[va_idx, "Strength"]

        model = XGBRegressor(n_estimators=n_estimators, **params)
        model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)

        best_it = getattr(model, "best_iteration", None)
        if best_it is not None:
            oof[va_idx] = model.predict(X_va, iteration_range=(0, best_it + 1))
            test_pred += model.predict(test_fe[feature_cols], iteration_range=(0, best_it + 1)) / len(folds)
        else:
            oof[va_idx] = model.predict(X_va)
            test_pred += model.predict(test_fe[feature_cols]) / len(folds)

        rmse = root_mean_squared_error(y_va, oof[va_idx])
        cv_scores.append(rmse)
        models.append(model)

    return dict(oof=oof, test=test_pred, cv_scores=cv_scores, models=models)
