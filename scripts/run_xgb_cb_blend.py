from pathlib import Path
import time
import json
import numpy as np
import pandas as pd
from sklearn.metrics import root_mean_squared_error

from src.features.engineering import make_features
from src.models.xgb import train_xgb_cv
from src.models.catboost import train_cb_cv
from src.models.blend import mean_blend, weighted_blend_fit

SEED = 42

def main():
    ROOT = Path(__file__).resolve().parents[1]
    DATA = ROOT / "data"
    RAW  = DATA / "raw"
    INT  = DATA / "interim"

    ART  = ROOT / "artifacts"
    OOF, SUB, MET = ART / "oof", ART / "submissions", ART / "metrics"
    for d in [OOF, SUB, MET]:
        d.mkdir(parents=True, exist_ok=True)

    ts = time.strftime("%Y%m%d_%H%M%S")

    # --- load ---
    train = pd.read_csv(RAW / "train.csv")
    test  = pd.read_csv(RAW / "test.csv")
    folds = pd.read_csv(INT / "train_folds.csv")[["Id","fold"]]
    train = train.merge(folds, on="Id", how="left")

    # --- features ---
    train_fe = make_features(train)
    test_fe  = make_features(test)
    feature_cols = [c for c in train_fe.columns if c not in ["Id","Strength","fold"]]

    # --- XGB ---
    res_xgb = train_xgb_cv(train_fe, test_fe, feature_cols, seed=SEED)
    print(f"[XGB] CV RMSE: {np.mean(res_xgb['cv_scores']):.4f} ± {np.std(res_xgb['cv_scores']):.4f}")

    oof_xgb = train_fe[["Id","Strength","fold"]].copy()
    oof_xgb["oof_pred"] = res_xgb["oof"]
    oof_xgb.to_csv(OOF / f"xgb_oof_{ts}.csv", index=False)

    sub_xgb = pd.DataFrame({"Id": test_fe["Id"], "Strength": np.clip(res_xgb["test"],0,None)})
    sub_xgb.to_csv(SUB / f"submission_xgb_{ts}.csv", index=False)

    # --- CatBoost ---
    res_cb = train_cb_cv(train_fe, test_fe, feature_cols, seed=SEED)
    print(f"[CB ] CV RMSE: {np.mean(res_cb['cv_scores']):.4f} ± {np.std(res_cb['cv_scores']):.4f}")

    oof_cb = train_fe[["Id","Strength","fold"]].copy()
    oof_cb["oof_pred"] = res_cb["oof"]
    oof_cb.to_csv(OOF / f"cb_oof_{ts}.csv", index=False)

    sub_cb = pd.DataFrame({"Id": test_fe["Id"], "Strength": np.clip(res_cb["test"],0,None)})
    sub_cb.to_csv(SUB / f"submission_cb_{ts}.csv", index=False)

    # --- Blends ---
    # simple mean
    oof_mean = mean_blend([res_xgb["oof"], res_cb["oof"]])
    rmse_mean = root_mean_squared_error(train_fe["Strength"], oof_mean)
    print(f"[Blend mean] OOF RMSE: {rmse_mean:.4f}")

    sub_mean = pd.DataFrame({"Id": test_fe["Id"], "Strength": np.clip(mean_blend([res_xgb["test"], res_cb["test"]]),0,None)})
    sub_mean.to_csv(SUB / f"submission_blend_mean_{ts}.csv", index=False)

    # weighted (LinearRegression positive=True)
    w, oof_weighted = weighted_blend_fit([res_xgb["oof"], res_cb["oof"]], train_fe["Strength"], positive=True)
    rmse_w = root_mean_squared_error(train_fe["Strength"], oof_weighted)
    print(f"[Blend weighted] OOF RMSE: {rmse_w:.4f} | Weights={w}")

    sub_weighted = pd.DataFrame({"Id": test_fe["Id"], "Strength": np.clip(w[0]*res_xgb["test"] + w[1]*res_cb["test"],0,None)})
    sub_weighted.to_csv(SUB / f"submission_blend_weighted_{ts}.csv", index=False)

    # --- Save metrics ---
    metrics = {
        "XGB_run": {"rmse_mean": float(np.mean(res_xgb["cv_scores"])), "rmse_std": float(np.std(res_xgb["cv_scores"])), "ts": ts},
        "CB_run":  {"rmse_mean": float(np.mean(res_cb["cv_scores"])),  "rmse_std": float(np.std(res_cb["cv_scores"])),  "ts": ts},
        "Blend_mean": {"oof_rmse": float(rmse_mean), "ts": ts},
        "Blend_weighted": {"oof_rmse": float(rmse_w), "weights": w.tolist(), "ts": ts},
    }
    with open(MET / f"models_cv_xgb_cb_blend_{ts}.json","w",encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

if __name__ == "__main__":
    main()
