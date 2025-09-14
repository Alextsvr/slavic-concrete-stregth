from pathlib import Path
import json
import pandas as pd

def save_oof(df: pd.DataFrame, name: str, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}_oof.csv" if "{ts}" not in name else out_dir / name
    df.to_csv(path, index=False)
    return path

def save_submission(test_ids, preds, name: str, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    sub = pd.DataFrame({"Id": test_ids, "Strength": preds})
    path = out_dir / f"{name}.csv" if "{ts}" not in name else out_dir / name
    sub.to_csv(path, index=False)
    return path

def save_metrics(d: dict, name: str, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=2)
    return path