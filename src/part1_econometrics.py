import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.stats.diagnostic import acorr_ljungbox

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import CORE as CCYS
AREA = {"SGD": "SG", "JPY": "JP", "AUD": "AU", "CNY": "CN"}


def log_returns(panel: pd.DataFrame) -> pd.DataFrame:
    out = {}
    for c in CCYS:
        col = f"fx_{c}"
        if col in panel:
            s = panel[col].dropna()
            out[c] = 100 * np.log(s).diff()
    return pd.DataFrame(out).dropna(how="all")


def clt_table(ret: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in ret:
        r = ret[c].dropna()
        for h, label in ((1, "daily"), (5, "weekly"), (21, "monthly"), (63, "quarterly")):
            agg = r.groupby(np.arange(len(r)) // h).sum()
            agg = agg[: len(agg) - (1 if len(r) % h else 0)]
            jb = stats.jarque_bera(agg)
            rows.append({"currency": c, "horizon": label, "n": len(agg),
                         "mean %": agg.mean(), "st dev %": agg.std(),
                         "skew": stats.skew(agg), "excess kurtosis": stats.kurtosis(agg),
                         "Jarque-Bera p": jb.pvalue})
    return pd.DataFrame(rows)


def arma_table(ret: pd.DataFrame, years: int = 10, max_p: int = 2, max_q: int = 2) -> pd.DataFrame:
    rows = []
    for c in ret:
        r = ret[c].dropna()
        r = r[r.index >= r.index[-1] - pd.DateOffset(years=years)].reset_index(drop=True)
        best = None
        for p in range(max_p + 1):
            for q in range(max_q + 1):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    try:
                        fit = ARIMA(r, order=(p, 0, q), trend="c").fit()
                    except Exception:
                        continue
                if best is None or fit.aic < best[2].aic:
                    best = (p, q, fit)
        p, q, fit = best
        lb = acorr_ljungbox(fit.resid, lags=[10], return_df=True)["lb_pvalue"].iloc[0]
        params = {k: v for k, v in fit.params.items() if k.startswith(("ar.", "ma."))}
        rows.append({"currency": c, "best model": f"ARMA({p},{q})", "AIC": fit.aic,
                     "log-likelihood": fit.llf,
                     "coefficients": ", ".join(f"{k}={v:.3f}" for k, v in params.items()) or "none",
                     "Ljung-Box p (lag 10)": lb, "n": len(r)})
    return pd.DataFrame(rows)


def _rate_frame(panel: pd.DataFrame, ret: pd.DataFrame, c: str) -> pd.DataFrame:
    d = pd.DataFrame({"r": ret[c]})
    pol = panel.get(f"pol_{AREA[c]}")
    if pol is not None and pol.notna().sum() > 0 and "pol_US" in panel:
        gap = (pol - panel["pol_US"]).reindex(panel.index).ffill()
        d["d_gap"] = gap.diff().reindex(d.index)
    if "us2y" in panel:
        d["d_us2y"] = panel["us2y"].ffill().diff().reindex(d.index)
    return d.dropna()


def regression_table(panel: pd.DataFrame, ret: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in ret:
        d = _rate_frame(panel, ret, c)
        xcols = [x for x in ("d_gap", "d_us2y") if x in d]
        if not xcols or len(d) < 250:
            continue
        fit = sm.OLS(d["r"], sm.add_constant(d[xcols])).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
        row = {"currency": c, "n": int(fit.nobs), "R squared": fit.rsquared}
        if "d_gap" in xcols:
            t = fit.tvalues["d_gap"]
            row.update({"b (rate gap)": fit.params["d_gap"], "t (rate gap)": t,
                        "one-sided p, H1: b>0": 1 - stats.norm.cdf(t)})
        else:
            row.update({"b (rate gap)": np.nan, "t (rate gap)": np.nan, "one-sided p, H1: b>0": np.nan})
        row.update({"g (US 2y)": fit.params["d_us2y"], "t (US 2y)": fit.tvalues["d_us2y"]})
        rows.append(row)
    return pd.DataFrame(rows)


def event_study(panel: pd.DataFrame, ret: pd.DataFrame, window=(-2, 5)):
    lo, hi = window
    rows, paths = [], {}

    def run(label, c, pol):
        r = ret[c].dropna()
        dpol = pol.reindex(panel.index).ffill().diff()
        events = dpol[dpol.abs() > 1e-9]
        cars = []
        for day, move in events.items():
            pos = r.index.searchsorted(day)
            if pos + lo < 1 or pos + hi >= len(r):
                continue
            seg = r.iloc[pos + lo: pos + hi + 1].values * np.sign(move)
            cars.append(np.cumsum(seg))
        if len(cars) < 3:
            return
        cars = np.array(cars)
        mean, se = cars.mean(0), cars.std(0, ddof=1) / np.sqrt(len(cars))
        paths[(label, c)] = (mean, se)
        t_day0 = mean[-lo] / se[-lo] if se[-lo] > 0 else np.nan
        t_end = mean[-1] / se[-1] if se[-1] > 0 else np.nan
        rows.append({"event": label, "currency": c, "events": len(cars),
                     "avg move day 0 %": mean[-lo], "t day 0": t_day0,
                     f"avg move to day +{hi} %": mean[-1], f"t day +{hi}": t_end})

    for c in ret:
        pol = panel.get(f"pol_{AREA[c]}")
        if pol is not None and pol.notna().sum() > 0:
            run("own central bank (sign-adjusted to a hike)", c, pol)
    if "pol_US" in panel:
        for c in ret:
            run("Fed move (sign-adjusted to a Fed cut)", c, -panel["pol_US"])
    return pd.DataFrame(rows), paths, window


def _fmt(df: pd.DataFrame) -> str:
    return df.to_markdown(index=False, floatfmt=".3f") if not df.empty else "_No data for this table._"


def run_part1(panel: pd.DataFrame, out_dir: Path, data_note: str) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    ret = log_returns(panel)
    clt, arma = clt_table(ret), arma_table(ret)
    reg = regression_table(panel, ret)
    ev, paths, window = event_study(panel, ret)

    fig, ax = plt.subplots(figsize=(7, 4))
    for c, g in clt.groupby("currency"):
        ax.plot(g["horizon"], g["excess kurtosis"], marker="o", label=c)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_title("Fat tails fade as returns are summed (central limit theorem)")
    ax.set_ylabel("excess kurtosis (0 = normal)"); ax.legend()
    fig.tight_layout(); fig.savefig(out_dir / "part1_clt.png", dpi=150); plt.close(fig)

    if paths:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
        days = np.arange(window[0], window[1] + 1)
        for ax, label in zip(axes, sorted({k[0] for k in paths})):
            for (lab, c), (m, se) in paths.items():
                if lab == label:
                    ax.plot(days, m, marker=".", label=c)
                    ax.fill_between(days, m - 1.96 * se, m + 1.96 * se, alpha=0.12)
            ax.axvline(0, color="grey", lw=0.8); ax.axhline(0, color="grey", lw=0.8)
            ax.set_title(label, fontsize=10); ax.set_xlabel("trading days from decision"); ax.legend()
        axes[0].set_ylabel("cumulative FX move, %")
        fig.tight_layout(); fig.savefig(out_dir / "part1_event_study.png", dpi=150); plt.close(fig)

    report = f"""# Part 1: APAC currencies and policy-rate news

{data_note}

Currencies are in US dollars per unit of local currency, so a positive return means the Asian currency strengthened.
Sample: {ret.index.min().date()} to {ret.index.max().date()}.

## 1. Central limit theorem: fat tails fade over longer horizons
{_fmt(clt)}

![CLT](part1_clt.png)

## 2. ARMA models fitted by maximum likelihood (last 10 years, best AIC)
A Ljung-Box p above 0.05 means no significant autocorrelation is left in the residuals.
{_fmt(arma)}

## 3. Regression: FX return on policy-rate gap changes and US 2-year yield changes (Newey-West errors)
{_fmt(reg)}

## 4. Event study around central bank decisions
{_fmt(ev)}

![Event study](part1_event_study.png)
"""
    (out_dir / "part1_report.md").write_text(report)
    for name, df in (("clt", clt), ("arma", arma), ("regression", reg), ("event_study", ev)):
        df.to_csv(out_dir / f"part1_{name}.csv", index=False)
    return {"clt": clt, "arma": arma, "regression": reg, "event_study": ev}
