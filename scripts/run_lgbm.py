from pathlib import Path
import time
import json

import numpy as np
import pandas as pd
from sklearn.metrics import root_mean_squared_error

from src.features.engineering import make_features
from src.models.lgbm import train_lgbm_cv

SEED = 42

def main():
    # --- paths (resolve from project root) ---
    ROOT = Path(__file__).resolve().parents[1]
    DATA = ROOT / "data"
    RAW  = DATA / "raw"
    INT  = DATA / "interim"

    ART  = ROOT / "artifacts"
    OOF  = ART / "oof"
    SUB  = ART / "submissions"
    MET  = ART / "metrics"
    FI   = ART / "fi"

    for d in [OOF, SUB, MET, FI]:
        d.mkdir(parents=True, exist_ok=True)

    ts = time.strftime("%Y%m%d_%H%M%S")

    # --- load ---
    train = pd.read_csv(RAW / "train.csv")
    test  = pd.read_csv(RAW / "test.csv")
    folds = pd.read_csv(INT / "train_folds.csv")[["Id", "fold"]]
    train = train.merge(folds, on="Id", how="left")

    # --- features ---
    train_fe = make_features(train)
    test_fe  = make_features(test)
    feature_cols = [c for c in train_fe.columns if c not in ["Id", "Strength", "fold"]]

    # --- train LGBM (5-fold CV over `fold`) ---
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
        random_state=SEED,
        n_jobs=-1,
        verbosity=-1,
    )

    res = train_lgbm_cv(
        train_fe=train_fe,
        test_fe=test_fe,
        feature_cols=feature_cols,
        seed=SEED,
        params=params,
        n_estimators=10000,
        es_rounds=200,
    )

    cv_mean = float(np.mean(res["cv_scores"]))
    cv_std  = float(np.std(res["cv_scores"]))
    print(f"[LGBM] CV RMSE: {cv_mean:.4f} ± {cv_std:.4f}")

    # --- save OOF ---
    oof_df = train_fe[["Id", "Strength", "fold"]].copy()
    oof_df["oof_pred"] = res["oof"]
    oof_path = OOF / f"lgbm_oof_{ts}.csv"
    oof_df.to_csv(oof_path, index=False)
    print("Saved OOF:", oof_path)

    # --- save FI (mean + per-fold) ---
    fi_per_fold = res.get("fi_per_fold")
    if fi_per_fold is not None and not fi_per_fold.empty:
        fi_per_fold_path = FI / f"lgbm_fi_per_fold_{ts}.csv"
        fi_per_fold.to_csv(fi_per_fold_path, index=False)
        fi_mean = (
            fi_per_fold.set_index("feature")
            .filter(regex=r"^fold_")
            .mean(axis=1)
            .sort_values(ascending=False)
            .rename("importance")
            .reset_index()
        )
        fi_mean_path = FI / f"lgbm_fi_mean_{ts}.csv"
        fi_mean.to_csv(fi_mean_path, index=False)
        print("Saved FI:", fi_per_fold_path, "|", fi_mean_path)

    # --- save submission ---
    sub = pd.DataFrame({"Id": test_fe["Id"], "Strength": np.clip(res["test"], 0, None)})
    sub_path = SUB / f"submission_lgbm_cv5_{ts}.csv"
    sub.to_csv(sub_path, index=False)
    print("Saved submission:", sub_path, "|", sub.shape)

    # --- save metrics json (for sync/board) ---
    metrics = {
        "LightGBM_run": {
            "rmse_mean": cv_mean,
            "rmse_std": cv_std,
            "ts": ts,
            "n_estimators": 10000,
            "params": params,
        }
    }
    met_path = MET / f"models_cv_lgbm_{ts}.json"
    with open(met_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print("Saved metrics:", met_path)

if __name__ == "__main__":
    main()