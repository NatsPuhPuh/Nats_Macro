from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import sgd_returns, fmt
from config import FIRM_EXPOSURE_SGD_M, HEDGE_INSTRUMENTS, OUT_OF_SAMPLE_START

MONTH = 21


def min_variance_hedge(R: pd.DataFrame, w: pd.Series, hedge: list[str]):
    S = R.cov()
    S_HH = S.loc[hedge, hedge].values
    S_HE = S.loc[hedge, w.index].values
    h = np.linalg.solve(S_HH, S_HE @ w.values)
    hess_eigs = np.linalg.eigvalsh(2 * S_HH)
    return pd.Series(h, index=hedge), hess_eigs


def pnl_vol(R: pd.DataFrame, w: pd.Series, h: pd.Series | None = None) -> float:
    pnl = R[w.index] @ w.values / 100.0
    if h is not None:
        pnl = pnl - R[h.index] @ h.values / 100.0
    return float(pnl.std(ddof=1))


def gmv_closed_form(S: np.ndarray) -> np.ndarray:
    ones = np.ones(len(S))
    x = np.linalg.solve(S, ones)
    return x / x.sum()


def frontier(mu: np.ndarray, S: np.ndarray, targets: np.ndarray) -> np.ndarray:
    Si = np.linalg.inv(S); ones = np.ones(len(mu))
    A, B, C = ones @ Si @ ones, ones @ Si @ mu, mu @ Si @ mu
    D = A * C - B ** 2
    return np.sqrt((A * targets ** 2 - 2 * B * targets + C) / D)


def newton_mean_variance(mu: np.ndarray, S: np.ndarray, gamma: float, iters: int = 5):
    w = np.zeros(len(mu)); log = []
    for k in range(iters):
        g = mu - gamma * S @ w
        log.append(float(np.linalg.norm(g)))
        H = -gamma * S
        w = w - np.linalg.solve(H, g)
    return w, log


def run_part3(panel: pd.DataFrame, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    R = sgd_returns(panel, freq_days=MONTH)
    exp_ccys = [c for c in FIRM_EXPOSURE_SGD_M if c in R]
    w = pd.Series({c: FIRM_EXPOSURE_SGD_M[c] for c in exp_ccys})
    hedge = [c for c in HEDGE_INSTRUMENTS if c in R]
    ins, oos = R[R.index < OUT_OF_SAMPLE_START], R[R.index >= OUT_OF_SAMPLE_START]

    h, hess = min_variance_hedge(ins, w, hedge)
    full = pd.Series(0.0, index=hedge)
    for c in hedge:
        full[c] = w.get(c, 0.0)
    rows = []
    for name, hh in (("no hedge", None), ("naive hedge (own currency only)", full), ("minimum-variance hedge", h)):
        rows.append({"strategy": name,
                     "monthly P&L vol, SGD m, in-sample": pnl_vol(ins, w, hh),
                     "monthly P&L vol, SGD m, out-of-sample": pnl_vol(oos, w, hh) if len(oos) > 3 else np.nan})
    hedge_tbl = pd.DataFrame(rows)
    base = hedge_tbl.loc[0, "monthly P&L vol, SGD m, out-of-sample"]
    hedge_tbl["out-of-sample risk cut vs no hedge"] = 1 - hedge_tbl["monthly P&L vol, SGD m, out-of-sample"] / base
    h_tbl = pd.DataFrame({"hedge instrument": h.index, "SGD m to sell forward": h.values,
                          "exposure in that currency": [w.get(c, 0.0) for c in h.index]})

    assets = list(R.columns)
    S_in = ins[assets].cov().values
    mu_in = ins[assets].mean().values
    w_gmv = gmv_closed_form(S_in)
    w_eq = np.ones(len(assets)) / len(assets)
    def vol(wt, X): return float((X[assets] @ wt).std(ddof=1))
    port_tbl = pd.DataFrame([
        {"portfolio": "equal weight", "monthly vol % in-sample": vol(w_eq, ins), "monthly vol % out-of-sample": vol(w_eq, oos)},
        {"portfolio": "global minimum variance", "monthly vol % in-sample": vol(w_gmv, ins), "monthly vol % out-of-sample": vol(w_gmv, oos)},
    ])
    gmv_tbl = pd.DataFrame({"currency": assets, "GMV weight": w_gmv})
    w_newton, grad_log = newton_mean_variance(mu_in, S_in, gamma=5.0)
    w_closed = np.linalg.solve(S_in, mu_in) / 5.0
    newton_check = {"gradient norm by iteration": ", ".join(f"{g:.2e}" for g in grad_log),
                    "max |Newton - closed form|": float(np.abs(w_newton - w_closed).max()),
                    "Hessian eigenvalues all positive (hedge problem)": bool((hess > 0).all())}

    targets = np.linspace(mu_in.min(), mu_in.max(), 50)
    sig = frontier(mu_in, S_in, targets)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(sig, targets, label="efficient frontier")
    ax[0].scatter(np.sqrt(np.diag(S_in)), mu_in, color="grey")
    for a, x, y in zip(assets, np.sqrt(np.diag(S_in)), mu_in):
        ax[0].annotate(a, (x, y), fontsize=8)
    ax[0].set_xlabel("monthly vol %"); ax[0].set_ylabel("monthly mean %"); ax[0].set_title("Currencies in SGD terms (in-sample)")
    pnl_un = (oos[w.index] @ w.values) / 100
    pnl_h = pnl_un - (oos[h.index] @ h.values) / 100
    ax[1].plot(pnl_un.cumsum(), label="no hedge"); ax[1].plot(pnl_h.cumsum(), label="minimum-variance hedge")
    ax[1].set_title(f"Firm's cumulative FX gain/loss since {OUT_OF_SAMPLE_START[:4]}, SGD m"); ax[1].legend()
    fig.tight_layout(); fig.savefig(out_dir / "part3_portfolio.png", dpi=150); plt.close(fig)

    report = f"""# Part 3: hedging a Singapore company's FX risk

Example firm: yearly foreign revenue (SGD millions) {dict(w.round(1))}. It can hedge with forwards in {', '.join(hedge)} only.
Monthly returns in SGD terms. Fitted on data before {OUT_OF_SAMPLE_START}, judged on data after it.
Forward costs (the interest-rate gap) are not included yet.

## Minimum-variance hedge
{fmt(h_tbl)}

{fmt(hedge_tbl)}

## Portfolio of APAC currencies held in SGD
{fmt(port_tbl)}

{fmt(gmv_tbl)}

## Optimisation checks
{fmt(pd.DataFrame([newton_check]), floatfmt=".2e")}

![Portfolio](part3_portfolio.png)
"""
    (out_dir / "part3_report.md").write_text(report)
    hedge_tbl.to_csv(out_dir / "part3_hedge.csv", index=False)
    h_tbl.to_csv(out_dir / "part3_hedge_amounts.csv", index=False)
    port_tbl.to_csv(out_dir / "part3_portfolios.csv", index=False)
    return {"hedge": hedge_tbl, "hedge_amounts": h_tbl, "portfolios": port_tbl, "gmv": gmv_tbl, "checks": newton_check}
