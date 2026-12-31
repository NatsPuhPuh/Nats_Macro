import numpy as np
import pandas as pd

def fx_columns(panel):
    return [c for c in panel.columns if c.startswith("fx_")]

def aligned_returns(panel: pd.DataFrame, freq_days: int = 1, min_obs_share: float = 0.8) -> pd.DataFrame:
    px = panel[fx_columns(panel)].ffill(limit=3)
    keep = [c for c in px if px[c].notna().mean() >= min_obs_share * px.notna().any(axis=1).mean()]
    px = px[keep].dropna()
    if freq_days > 1:
        px = px.iloc[::freq_days]
    ret = 100 * np.log(px).diff().dropna()
    ret.columns = [c.replace("fx_", "") for c in ret.columns]
    return ret


def sgd_returns(panel: pd.DataFrame, freq_days: int = 1) -> pd.DataFrame:
    px = panel[fx_columns(panel)].ffill(limit=3).dropna()
    if "fx_SGD" not in px:
        raise ValueError("SGD series missing")
    sgd = px["fx_SGD"]
    out = pd.DataFrame({"USD": 1.0 / sgd}, index=px.index)
    for c in px:
        if c != "fx_SGD":
            out[c.replace("fx_", "")] = px[c] / sgd
    if freq_days > 1:
        out = out.iloc[::freq_days]
    return (100 * np.log(out).diff()).dropna()


def fmt(df: pd.DataFrame, floatfmt=".3f") -> str:
    return df.to_markdown(index=False, floatfmt=floatfmt) if df is not None and not df.empty else "_No data for this table._"
