from typing import Dict, List
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor, early_stopping, log_evaluation
from sklearn.metrics import root_mean_squared_error

def train_lgbm_cv(
    train_fe: pd.DataFrame,
    test_fe: pd.DataFrame,
    feature_cols: List[str],
    seed: int = 42,
    params: Dict = None,
    n_estimators: int = 10000,
    es_rounds: int = 200,
) -> Dict:
    """
    5-fold CV by 'fold' column in train_fe.
    Returns: oof, test, cv_scores, models, fi_per_fold (DataFrame).
    """
    if params is None:
        params = dict(
            objective="regression",
            metric="rmse",
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=20,
            feature_fraction=0.8,
            bagging_fraction=0.8,
            bagging_freq=1,
            lambda_l2=0.0,
            max_depth=-1,
            random_state=seed,
            n_jobs=-1,
            verbosity=-1,
        )

    folds = sorted(train_fe["fold"].unique())
    oof = np.zeros(len(train_fe))
    test_pred = np.zeros(len(test_fe))
    cv_scores, models = [], []
    fi_rows = []

    for fold_id in folds:
        tr_idx = train_fe.index[train_fe["fold"] != fold_id]
        va_idx = train_fe.index[train_fe["fold"] == fold_id]

        X_tr, y_tr = train_fe.loc[tr_idx, feature_cols], train_fe.loc[tr_idx, "Strength"]
        X_va, y_va = train_fe.loc[va_idx, feature_cols], train_fe.loc[va_idx, "Strength"]

        model = LGBMRegressor(n_estimators=n_estimators, **params)
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_va, y_va)],
            eval_metric="rmse",
            callbacks=[early_stopping(es_rounds), log_evaluation(0)]
        )
        models.append(model)

        oof[va_idx] = model.predict(X_va, num_iteration=model.best_iteration_)
        test_pred += model.predict(test_fe[feature_cols], num_iteration=model.best_iteration_) / len(folds)

        rmse = root_mean_squared_error(y_va, oof[va_idx])
        cv_scores.append(rmse)

        fi_rows.append(pd.Series(model.feature_importances_, index=feature_cols, name=f"fold_{fold_id}"))

    fi_per_fold = pd.DataFrame(fi_rows).T.reset_index().rename(columns={"index": "feature"})
    return dict(oof=oof, test=test_pred, cv_scores=cv_scores, models=models, fi_per_fold=fi_per_fold)