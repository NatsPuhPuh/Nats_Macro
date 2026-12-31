from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import aligned_returns, fmt
from config import CORE


def moving(ret: pd.DataFrame) -> pd.DataFrame:
    sd = ret.std(ddof=1)
    return ret.loc[:, sd > 1e-10]


def pca_svd(ret: pd.DataFrame):
    ret = moving(ret)
    Z = (ret - ret.mean()) / ret.std(ddof=1)
    U, S, Vt = np.linalg.svd(Z.values, full_matrices=False)
    V = Vt.T
    signs = np.sign(V.sum(axis=0)); signs[signs == 0] = 1
    V, U = V * signs, U * signs
    eig = S ** 2 / (len(Z) - 1)
    share = eig / eig.sum()
    scores = pd.DataFrame(U * S, index=ret.index, columns=[f"PC{i+1}" for i in range(len(S))])
    loadings = pd.DataFrame(V, index=ret.columns, columns=scores.columns)
    checks = {
        "max |V'V - I| (orthonormal loadings)": float(np.abs(V.T @ V - np.eye(len(S))).max()),
        "max |eigenvalue from SVD - from eig(corr)|": float(np.abs(
            np.sort(eig)[::-1] - np.sort(np.linalg.eigvalsh(np.corrcoef(Z.values.T)))[::-1]).max()),
    }
    return share, loadings, scores, Z, S, checks


def low_rank_errors(Z: pd.DataFrame, S: np.ndarray) -> pd.DataFrame:
    total = (S ** 2).sum()
    return pd.DataFrame({"rank k": np.arange(1, len(S) + 1),
                         "share of variance missed": [(S[k:] ** 2).sum() / total for k in range(1, len(S) + 1)]})


def rolling_pc1_share(ret: pd.DataFrame, window: int = 252, step: int = 21) -> pd.Series:
    out = {}
    for end in range(window, len(ret) + 1, step):
        w = moving(ret.iloc[end - window:end])
        if w.shape[1] < 3:
            continue
        eig = np.linalg.eigvalsh(np.corrcoef(w.values.T))
        out[w.index[-1]] = eig[-1] / eig.sum()
    return pd.Series(out, name="PC1 share")


def stability(ret: pd.DataFrame) -> float:
    half = len(ret) // 2
    v1 = pca_svd(ret.iloc[:half])[1]["PC1"].values
    v2 = pca_svd(ret.iloc[half:])[1]["PC1"].values
    return float(abs(v1 @ v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))


def factor_betas(ret: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in [c for c in CORE if c in ret]:
        X = sm.add_constant(scores[["PC1", "PC2"]])
        fit = sm.OLS(ret[c], X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
        rows.append({"currency": c, "beta PC1": fit.params["PC1"], "t PC1": fit.tvalues["PC1"],
                     "beta PC2": fit.params["PC2"], "t PC2": fit.tvalues["PC2"],
                     "share explained by regional factors (R squared)": fit.rsquared})
    return pd.DataFrame(rows)


def run_part2(panel: pd.DataFrame, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    ret = aligned_returns(panel)
    share, loadings, scores, Z, S, checks = pca_svd(ret)
    var_tbl = pd.DataFrame({"factor": loadings.columns, "share of variance": share,
                            "cumulative": np.cumsum(share)})
    load_tbl = loadings[["PC1", "PC2", "PC3"]].reset_index().rename(columns={"index": "currency"})
    lr = low_rank_errors(Z, S)
    roll = rolling_pc1_share(ret)
    stab = stability(ret)
    betas = factor_betas(ret, scores)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].bar(var_tbl["factor"], var_tbl["share of variance"]); axes[0].set_title("Scree plot")
    axes[0].tick_params(axis="x", rotation=60)
    load_tbl.set_index("currency")[["PC1", "PC2"]].plot.bar(ax=axes[1]); axes[1].set_title("Factor loadings")
    axes[1].axhline(0, color="grey", lw=0.8)
    axes[2].plot(roll.index, roll.values); axes[2].set_title("Share explained by PC1, rolling 1 year")
    fig.tight_layout(); fig.savefig(out_dir / "part2_factors.png", dpi=150); plt.close(fig)

    top = load_tbl.sort_values("PC2")
    pc2_desc = (f"PC2 sets {', '.join(top['currency'].tail(2))} against {', '.join(top['currency'].head(2))}")
    report = f"""# Part 2: regional currency factors (PCA by SVD)

Currencies used: {', '.join(ret.columns)}. Daily returns, {ret.index.min().date()} to {ret.index.max().date()}, {len(ret)} days.

## Variance explained
{fmt(var_tbl)}

## Loadings on the first three factors
PC1 is the common move of Asian currencies against the US dollar. {pc2_desc}.
{fmt(load_tbl)}

## Checks on the linear algebra
{fmt(pd.DataFrame([checks]), floatfmt=".2e")}

PC1 loadings estimated on the first and second half of the sample have cosine similarity {stab:.3f} (1 = identical direction).

## Low-rank approximation (Eckart-Young)
{fmt(lr)}

## How regional is each core currency?
{fmt(betas)}

Latest rolling 1-year share explained by PC1: {roll.iloc[-1]:.1%} (full-sample average {roll.mean():.1%}).

![Factors](part2_factors.png)
"""
    (out_dir / "part2_report.md").write_text(report)
    var_tbl.to_csv(out_dir / "part2_variance.csv", index=False)
    load_tbl.to_csv(out_dir / "part2_loadings.csv", index=False)
    betas.to_csv(out_dir / "part2_betas.csv", index=False)
    roll.to_csv(out_dir / "part2_rolling_pc1.csv", header=True)
    return {"variance": var_tbl, "loadings": load_tbl, "betas": betas, "rolling": roll,
            "stability": stab, "checks": checks}
