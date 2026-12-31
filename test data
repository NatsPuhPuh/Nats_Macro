import numpy as np
import pandas as pd

TRUE_POLICY_BETA = 0.6
TRUE_US2Y_BETA = -0.8
TRUE_PHI, TRUE_THETA = 0.10, -0.05
TRUE_LOADINGS = {"SGD": 0.8, "JPY": 0.5, "AUD": 1.0, "CNY": 0.4, "KRW": 0.9, "INR": 0.5,
                 "THB": 0.7, "MYR": 0.7, "TWD": 0.7, "HKD": 0.02, "NZD": 1.0}
START_PX = {"SGD": 0.70, "JPY": 0.009, "AUD": 0.75, "CNY": 0.14, "KRW": 0.00085, "INR": 0.015,
            "THB": 0.028, "MYR": 0.22, "TWD": 0.031, "HKD": 0.128, "NZD": 0.65}
IDIO_VOL = {"SGD": 0.15, "JPY": 0.55, "AUD": 0.45, "CNY": 0.12, "KRW": 0.40, "INR": 0.30,
            "THB": 0.25, "MYR": 0.25, "TWD": 0.20, "HKD": 0.02, "NZD": 0.45}


def make_panel(start="2005-01-01", end="2026-12-25", seed=7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, end)
    n = len(idx)
    df = pd.DataFrame(index=idx)

    def policy_path(start_level, p_move, mean_level):
        lvl, out = start_level, np.empty(n)
        for t in range(n):
            if rng.random() < p_move:
                up_prob = 0.5 + 0.15 * np.tanh(mean_level - lvl)
                lvl = max(0.0, lvl + (0.25 if rng.random() < up_prob else -0.25))
            out[t] = lvl
        return out

    df["pol_US"] = policy_path(2.0, 0.012, 2.5)
    for area, lvl in (("JP", 0.1, ), ("AU", 4.0), ("CN", 3.0)):
        df[f"pol_{area}"] = policy_path(lvl, 0.010, lvl)
    df["us2y"] = 2.0 + np.cumsum(rng.normal(0, 0.05, n))
    df["us10y"] = 3.0 + np.cumsum(rng.normal(0, 0.05, n))

    area_of = {"JPY": "JP", "AUD": "AU", "CNY": "CN"}
    d_us = np.diff(df["pol_US"].values, prepend=df["pol_US"].values[0])
    d2y = np.diff(df["us2y"].values, prepend=df["us2y"].values[0])
    factor = rng.standard_t(df=5, size=n) * 0.35 / np.sqrt(5 / 3)
    for ccy, p0 in START_PX.items():
        eps = rng.standard_t(df=5, size=n) * IDIO_VOL[ccy] / np.sqrt(5 / 3)
        shock = TRUE_LOADINGS[ccy] * factor + eps
        r = np.zeros(n)
        for t in range(1, n):
            r[t] = TRUE_PHI * r[t - 1] + shock[t] + TRUE_THETA * shock[t - 1]
        if ccy in area_of:
            pol = df[f"pol_{area_of[ccy]}"].values
            r += TRUE_POLICY_BETA * (np.diff(pol, prepend=pol[0]) - d_us)
        r += TRUE_US2Y_BETA * TRUE_LOADINGS[ccy] * d2y
        df[f"fx_{ccy}"] = p0 * np.exp(np.cumsum(r) / 100.0)
    for c in [c for c in df if c.startswith("fx_")]:
        df.loc[rng.random(n) < 0.02, c] = np.nan
    return df
