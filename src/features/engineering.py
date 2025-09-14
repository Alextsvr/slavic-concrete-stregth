import numpy as np
import pandas as pd

def _safe_div(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=(b != 0))

def make_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    c  = out["Cement"]
    s  = out["Blast Furnace Slag"]
    f  = out["Fly Ash"]
    w  = out["Water"]
    sp = out["Superplasticizer"]
    ca = out["Coarse Aggregate"]
    fa = out["Fine Aggregate"]
    age= out["Age"]

    binder = c + s + f
    out["cementitious"] = binder

    out["w/c"] = _safe_div(w, c)
    out["w_cementitious"] = _safe_div(w, binder)

    out["cement_share"] = _safe_div(c, binder)
    out["slag_share"]   = _safe_div(s, binder)
    out["flyash_share"] = _safe_div(f, binder)

    total_agg = ca + fa
    out["total_aggregate"] = total_agg
    out["fine_ratio"] = _safe_div(fa, total_agg)

    out["log_age"] = np.log1p(age)
    out["sp_per_cement"] = _safe_div(sp, c)
    out["sp_per_binder"] = _safe_div(sp, binder)

    out["age_x_wc"]    = out["log_age"] * out["w/c"]
    out["cement_x_age"]= c * out["log_age"]

    return out