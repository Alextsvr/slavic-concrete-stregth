from pathlib import Path
import time, json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import root_mean_squared_error

SEED = 42

def main():
    ROOT = Path(__file__).resolve().parents[1]
    ART  = ROOT / "artifacts"
    OOF, SUB, MET = ART / "oof", ART / "submissions", ART / "metrics"
    for d in [OOF, SUB, MET]:
        d.mkdir(parents=True, exist_ok=True)

    ts = time.strftime("%Y%m%d_%H%M%S")

    # --- load OOF preds (latest lgbm/xgb/cb) ---
    def load_latest(prefix: str):
        files = sorted(OOF.glob(f"{prefix}_oof_*.csv"))
        if not files:
            raise FileNotFoundError(f"No OOF file found for {prefix}")
        df = pd.read_csv(files[-1]).sort_values("Id")
        return df["oof_pred"].values, df["Strength"].values, df["Id"].values, df["fold"].values

    lgbm_oof, y, ids, folds = load_latest("lgbm")
    xgb_oof, *_ = load_latest("xgb")
    cb_oof,  *_ = load_latest("cb")

    X_meta = np.vstack([lgbm_oof, xgb_oof, cb_oof]).T
    y_meta = y

    # --- load last submissions (for test) ---
    def load_last_sub(prefix: str):
        files = sorted(SUB.glob(f"submission_{prefix}_*.csv"))
        if not files:
            raise FileNotFoundError(f"No submission found for {prefix}")
        df = pd.read_csv(files[-1]).sort_values("Id")
        return df["Strength"].values

    lgbm_test = load_last_sub("lgbm")
    xgb_test  = load_last_sub("xgb")
    cb_test   = load_last_sub("cb")
    X_test_meta = np.vstack([lgbm_test, xgb_test, cb_test]).T

    # --- Ridge stack CV ---
    stack_oof = np.zeros(len(y_meta))
    stack_test = np.zeros(len(X_test_meta))
    cv_scores = []
    n_folds = len(np.unique(folds))

    for fold_id in sorted(np.unique(folds)):
        tr_idx = np.where(folds != fold_id)[0]
        va_idx = np.where(folds == fold_id)[0]

        meta = Ridge(alpha=1e-2, fit_intercept=True, random_state=SEED)
        meta.fit(X_meta[tr_idx], y_meta[tr_idx])

        va_pred = meta.predict(X_meta[va_idx])
        stack_oof[va_idx] = va_pred
        stack_test += meta.predict(X_test_meta) / n_folds

        rmse = root_mean_squared_error(y_meta[va_idx], va_pred)
        cv_scores.append(rmse)
        print(f"[Stack] Fold {fold_id}: RMSE = {rmse:.4f}")

    cv_mean, cv_std = np.mean(cv_scores), np.std(cv_scores)
    print("="*40)
    print(f"[Stack] CV RMSE: {cv_mean:.4f} ± {cv_std:.4f}")

    # --- save OOF ---
    oof_df = pd.DataFrame({"Id": ids, "Strength": y_meta, "fold": folds, "oof_pred": stack_oof})
    oof_path = OOF / f"stack_ridge_oof_{ts}.csv"
    oof_df.to_csv(oof_path, index=False)

    # --- save submission ---
    sub = pd.DataFrame({"Id": range(1, len(stack_test)+1), "Strength": np.clip(stack_test, 0, None)})
    sub_path = SUB / f"submission_stack_ridge_{ts}.csv"
    sub.to_csv(sub_path, index=False)

    # --- save metrics ---
    metrics = {
        "Stack_Ridge": {
            "rmse_mean": float(cv_mean),
            "rmse_std": float(cv_std),
            "ts": ts,
        }
    }
    met_path = MET / f"models_cv_stack_{ts}.json"
    with open(met_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("Saved:", oof_path, sub_path, met_path)

if __name__ == "__main__":
    main()
