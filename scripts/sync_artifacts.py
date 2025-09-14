from pathlib import Path
import csv
import json
import pandas as pd
import numpy as np

# Always resolve paths from the project root (…/scripts/.. → root)
ROOT = Path(__file__).resolve().parents[1]
ART  = ROOT / "artifacts"
OOF  = ART / "oof"
SUB  = ART / "submissions"
MET  = ART / "metrics"
FI   = ART / "fi"

SUB.mkdir(parents=True, exist_ok=True)
MET.mkdir(parents=True, exist_ok=True)

def safe_read_csv(path: Path) -> pd.DataFrame:
    for enc in ("utf-8", "utf-8-sig", "cp1251", "latin1"):
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception:
            continue
    return pd.read_csv(path, encoding="utf-8", on_bad_lines="skip")

def collect_oof_summary():
    rows = []
    for p in sorted(OOF.glob("*.csv")):
        df = safe_read_csv(p)
        rmse = np.nan
        if {"Strength", "oof_pred"}.issubset(df.columns):
            rmse = float(np.sqrt(np.mean((df["oof_pred"] - df["Strength"])**2)))
        rows.append({"file": p.name, "rmse": rmse, "rows": len(df)})
    return pd.DataFrame(rows)

def collect_metrics_json():
    rows = []
    for p in sorted(MET.glob("*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            for k, v in d.items():
                if isinstance(v, dict):
                    # accept multiple possible keys
                    rm = v.get("rmse_mean") or v.get("oof_rmse") or v.get("rmse")
                    sd = v.get("rmse_std")
                    rows.append({"source": p.name, "model": k, "rmse_mean": rm, "rmse_std": sd})
        except Exception:
            continue
    return pd.DataFrame(rows)

def ensure_submissions_log():
    log_path = SUB / "submissions_log.csv"
    if not log_path.exists():
        with open(log_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["timestamp","file","method","cv_rmse","lb_rmse"])
            writer.writeheader()
    return log_path

def main():
    print("[1/3] Collect OOF summary…")
    oof_df = collect_oof_summary()
    (MET / "oof_summary.csv").write_text(oof_df.to_csv(index=False), encoding="utf-8")
    print("Saved:", (MET / "oof_summary.csv"), "| rows:", len(oof_df))

    print("[2/3] Collect metrics json…")
    met_df = collect_metrics_json()
    (MET / "metrics_summary.csv").write_text(met_df.to_csv(index=False), encoding="utf-8")
    print("Saved:", (MET / "metrics_summary.csv"), "| rows:", len(met_df))

    print("[3/3] Ensure submissions log…")
    log_path = ensure_submissions_log()
    print("OK:", log_path)

    # build local leaderboard (robust)
    board = []
    if not met_df.empty and "rmse_mean" in met_df.columns:
        for _, r in met_df.dropna(subset=["rmse_mean"]).iterrows():
            board.append({"name": r["model"], "cv_rmse": float(r["rmse_mean"]), "src": r["source"]})
    if not oof_df.empty and "rmse" in oof_df.columns:
        for _, r in oof_df.dropna(subset=["rmse"]).iterrows():
            board.append({"name": f"oof::{r['file']}", "cv_rmse": float(r["rmse"]), "src": "oof_csv"})
    board_df = pd.DataFrame(board).sort_values("cv_rmse") if board else pd.DataFrame(columns=["name","cv_rmse","src"])
    board_df.to_csv(MET / "leaderboard_local.csv", index=False, encoding="utf-8")
    print("Saved:", (MET / "leaderboard_local.csv"))
    if not board_df.empty:
        print(board_df.head(10))

if __name__ == "__main__":
    main()