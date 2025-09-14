from typing import Dict, List
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from sklearn.metrics import root_mean_squared_error

def train_cb_cv(
    train_fe: pd.DataFrame,
    test_fe: pd.DataFrame,
    feature_cols: List[str],
    seed: int = 42,
    params: Dict = None,
    iterations: int = 10000,
    es_rounds: int = 200,
) -> Dict:
    if params is None:
        params = dict(
            loss_function="RMSE",
            eval_metric="RMSE",
            learning_rate=0.05,
            depth=6,
            l2_leaf_reg=3.0,
            bagging_temperature=1.0,
            border_count=254,
            random_seed=seed,
            task_type="CPU",
            verbose=False,
            early_stopping_rounds=es_rounds,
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

        pool_tr = Pool(X_tr, y_tr)
        pool_va = Pool(X_va, y_va)

        model = CatBoostRegressor(iterations=iterations, **params)
        model.fit(pool_tr, eval_set=pool_va, use_best_model=True)

        oof[va_idx] = model.predict(pool_va)
        test_pred += model.predict(test_fe[feature_cols]) / len(folds)

        rmse = root_mean_squared_error(y_va, oof[va_idx])
        cv_scores.append(rmse)
        models.append(model)

    return dict(oof=oof, test=test_pred, cv_scores=cv_scores, models=models)
