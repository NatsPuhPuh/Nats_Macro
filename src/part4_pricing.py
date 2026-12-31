from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats, optimize
from scipy.integrate import solve_ivp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import fmt
from config import SGD_RATE_PCT, OPTION_TENOR_YEARS

N = stats.norm.cdf
DAYS = 252


def gk_price(S, K, T, rd, rf, vol, call=True):
    d1 = (np.log(S / K) + (rd - rf + 0.5 * vol ** 2) * T) / (vol * np.sqrt(T))
    d2 = d1 - vol * np.sqrt(T)
    if call:
        return S * np.exp(-rf * T) * N(d1) - K * np.exp(-rd * T) * N(d2)
    return K * np.exp(-rd * T) * N(-d2) - S * np.exp(-rf * T) * N(-d1)


def gk_greeks(S, K, T, rd, rf, vol):
    d1 = (np.log(S / K) + (rd - rf + 0.5 * vol ** 2) * T) / (vol * np.sqrt(T))
    delta = np.exp(-rf * T) * N(d1)
    gamma = np.exp(-rf * T) * stats.norm.pdf(d1) / (S * vol * np.sqrt(T))
    vega = S * np.exp(-rf * T) * stats.norm.pdf(d1) * np.sqrt(T)
    return delta, gamma, vega


def gk_pde_crank_nicolson(S0, K, T, rd, rf, vol, n_s=400, n_t=400):
    s_max = S0 * np.exp(5 * vol * np.sqrt(T))
    s = np.linspace(0, s_max, n_s + 1)
    dt = T / n_t
    V = np.maximum(s - K, 0.0)
    i = np.arange(1, n_s)
    a = 0.25 * dt * (vol ** 2 * i ** 2 - (rd - rf) * i)
    b = -0.5 * dt * (vol ** 2 * i ** 2 + rd)
    c = 0.25 * dt * (vol ** 2 * i ** 2 + (rd - rf) * i)
    M1 = np.diag(1 - b) + np.diag(-c[:-1], 1) + np.diag(-a[1:], -1)
    M2 = np.diag(1 + b) + np.diag(c[:-1], 1) + np.diag(a[1:], -1)
    for k in range(n_t):
        tau_next = (k + 1) * dt
        upper = s_max * np.exp(-rf * tau_next) - K * np.exp(-rd * tau_next)
        rhs = M2 @ V[1:-1]
        rhs[-1] += c[-1] * (V[-1] + upper)
        V[1:-1] = np.linalg.solve(M1, rhs)
        V[0], V[-1] = 0.0, upper
    return float(np.interp(S0, s, V))


def simulate_gbm(S0, T, rd, rf, vol, n_paths, n_steps, rng):
    dt = T / n_steps
    z = rng.standard_normal((n_paths, n_steps))
    log_inc = (rd - rf - 0.5 * vol ** 2) * dt + vol * np.sqrt(dt) * z
    return S0 * np.exp(np.cumsum(log_inc, axis=1))


def mc_european(S0, K, T, rd, rf, vol, n_paths, rng):
    z = rng.standard_normal(n_paths)
    ST = S0 * np.exp((rd - rf - 0.5 * vol ** 2) * T + vol * np.sqrt(T) * z)
    pay = np.exp(-rd * T) * np.maximum(ST - K, 0)
    return pay.mean(), pay.std(ddof=1) / np.sqrt(n_paths)


def geometric_asian_call(S0, K, T, rd, rf, vol, n_fix):
    t = T * np.arange(1, n_fix + 1) / n_fix
    mu_g = np.log(S0) + (rd - rf - 0.5 * vol ** 2) * t.mean()
    var_g = vol ** 2 * np.minimum.outer(t, t).mean()
    fwd = np.exp(mu_g + 0.5 * var_g)
    d1 = (np.log(fwd / K) + 0.5 * var_g) / np.sqrt(var_g)
    return np.exp(-rd * T) * (fwd * N(d1) - K * N(d1 - np.sqrt(var_g)))


def mc_asian_call(S0, K, T, rd, rf, vol, n_paths, n_fix, rng):
    paths = simulate_gbm(S0, T, rd, rf, vol, n_paths, n_fix, rng)
    disc = np.exp(-rd * T)
    arith = disc * np.maximum(paths.mean(axis=1) - K, 0)
    geo = disc * np.maximum(np.exp(np.log(paths).mean(axis=1)) - K, 0)
    geo_true = geometric_asian_call(S0, K, T, rd, rf, vol, n_fix)
    b = np.cov(arith, geo)[0, 1] / geo.var(ddof=1)
    cv = arith - b * (geo - geo_true)
    return {"plain": (arith.mean(), arith.std(ddof=1) / np.sqrt(n_paths)),
            "control variate": (cv.mean(), cv.std(ddof=1) / np.sqrt(n_paths))}


def down_and_out_call_continuous(S, K, H, T, rd, rf, vol):
    lam = (rd - rf + 0.5 * vol ** 2) / vol ** 2
    y = np.log(H ** 2 / (S * K)) / (vol * np.sqrt(T)) + lam * vol * np.sqrt(T)
    c_di = (S * np.exp(-rf * T) * (H / S) ** (2 * lam) * N(y)
            - K * np.exp(-rd * T) * (H / S) ** (2 * lam - 2) * N(y - vol * np.sqrt(T)))
    return gk_price(S, K, T, rd, rf, vol) - c_di


def mc_down_and_out_call(S0, K, H, T, rd, rf, vol, n_paths, rng):
    n_steps = max(int(round(T * DAYS)), 1)
    paths = simulate_gbm(S0, T, rd, rf, vol, n_paths, n_steps, rng)
    alive = paths.min(axis=1) > H
    pay = np.exp(-rd * T) * np.maximum(paths[:, -1] - K, 0) * alive
    return pay.mean(), pay.std(ddof=1) / np.sqrt(n_paths), n_steps


def fit_vasicek(r: pd.Series, dt: float):
    x, y = r.values[:-1], r.values[1:]
    phi, c = np.polyfit(x, y, 1)
    resid = y - (c + phi * x)
    s2 = resid.var(ddof=2)
    phi = min(max(phi, 1e-6), 0.999999)
    kappa = -np.log(phi) / dt
    theta = c / (1 - phi)
    sigma = np.sqrt(s2 * 2 * kappa / (1 - phi ** 2))
    return kappa, theta, sigma


def vasicek_bond_closed(r0, tau, kappa, theta, sigma):
    B = (1 - np.exp(-kappa * tau)) / kappa
    A = (theta - sigma ** 2 / (2 * kappa ** 2)) * (B - tau) - sigma ** 2 * B ** 2 / (4 * kappa)
    return np.exp(A - B * r0)


def vasicek_bond_ode(r0, tau, kappa, theta, sigma):
    sol = solve_ivp(lambda t, y: [1 - kappa * y[0], -kappa * theta * y[0] + 0.5 * sigma ** 2 * y[0] ** 2],
                    (0, tau), [0.0, 0.0], rtol=1e-10, atol=1e-12)
    B, A = sol.y[0, -1], sol.y[1, -1]
    return float(np.exp(A - B * r0))


def vasicek_bond_mc(r0, tau, kappa, theta, sigma, n_paths, rng, n_steps=250):
    dt = tau / n_steps
    r = np.full(n_paths, r0); integral = np.zeros(n_paths)
    e, sd = np.exp(-kappa * dt), sigma * np.sqrt((1 - np.exp(-2 * kappa * dt)) / (2 * kappa))
    for _ in range(n_steps):
        r_new = theta + (r - theta) * e + sd * rng.standard_normal(n_paths)
        integral += 0.5 * (r + r_new) * dt
        r = r_new
    d = np.exp(-integral)
    return d.mean(), d.std(ddof=1) / np.sqrt(n_paths)


def implied_vol_newton(price, S, K, T, rd, rf, guess=0.1, tol=1e-10):
    v = guess
    for _ in range(100):
        diff = gk_price(S, K, T, rd, rf, v) - price
        vega = gk_greeks(S, K, T, rd, rf, v)[2]
        if abs(diff) < tol:
            return v
        v = max(v - diff / max(vega, 1e-12), 1e-4)
    return np.nan


def sabr_vol(F, K, T, alpha, beta, rho, nu):
    K = np.asarray(K, dtype=float)
    fk = F * K
    logfk = np.log(F / K)
    z = nu / alpha * fk ** ((1 - beta) / 2) * logfk
    xz = np.log((np.sqrt(1 - 2 * rho * z + z ** 2) + z - rho) / (1 - rho))
    zx = np.where(np.abs(z) < 1e-7, 1.0, z / np.where(np.abs(xz) < 1e-12, 1e-12, xz))
    pre = alpha / (fk ** ((1 - beta) / 2) * (1 + (1 - beta) ** 2 / 24 * logfk ** 2 + (1 - beta) ** 4 / 1920 * logfk ** 4))
    corr = 1 + ((1 - beta) ** 2 / 24 * alpha ** 2 / fk ** (1 - beta)
                + 0.25 * rho * beta * nu * alpha / fk ** ((1 - beta) / 2) + (2 - 3 * rho ** 2) / 24 * nu ** 2) * T
    return pre * zx * corr


def calibrate_sabr(F, strikes, vols, T, beta=0.5):
    def loss(p):
        a, rho, nu = p
        return np.sum((sabr_vol(F, strikes, T, a, beta, rho, nu) - vols) ** 2)
    atm = float(np.interp(F, strikes, vols))
    res = optimize.minimize(loss, x0=[atm * F ** (1 - beta), 0.0, 0.5],
                            bounds=[(1e-4, 5), (-0.999, 0.999), (1e-4, 5)], method="L-BFGS-B")
    return res.x, float(np.sqrt(res.fun / len(strikes)))


def load_or_make_quotes(F, T, quotes_path: Path, rng):
    if quotes_path.exists():
        q = pd.read_csv(quotes_path)
        return q["strike"].values, q["vol"].values, "your quotes file", None
    true = (0.08 * F ** 0.5, -0.3, 0.6)
    strikes = F * np.array([0.90, 0.93, 0.96, 0.98, 1.00, 1.02, 1.04, 1.07, 1.10])
    vols = sabr_vol(F, strikes, T, true[0], 0.5, true[1], true[2]) + rng.normal(0, 0.0005, len(strikes))
    return strikes, vols, "DEMO quotes made from known SABR parameters (no free market quotes)", true


def pair_inputs(panel: pd.DataFrame):
    rows = []
    rus = panel["pol_US"].dropna().iloc[-1] / 100 if "pol_US" in panel and panel["pol_US"].notna().any() else None
    spec = {"USDSGD": ("fx_SGD", True, None), "USDJPY": ("fx_JPY", True, "pol_JP"),
            "USDCNY": ("fx_CNY", True, "pol_CN"), "AUDUSD": ("fx_AUD", False, "pol_AU")}
    for pair, (col, invert, pol) in spec.items():
        if col not in panel or rus is None:
            continue
        px = panel[col].dropna()
        s = 1 / px if invert else px
        local = SGD_RATE_PCT / 100 if pol is None else (
            panel[pol].dropna().iloc[-1] / 100 if pol in panel and panel[pol].notna().any() else None)
        if local is None:
            continue
        rd, rf = (local, rus) if invert else (rus, local)
        vol = float(np.log(s).diff().dropna().iloc[-DAYS:].std() * np.sqrt(DAYS))
        rows.append({"pair": pair, "spot": float(s.iloc[-1]), "domestic rate": rd, "foreign rate": rf,
                     "1y historical vol": vol, "spot date": s.index[-1].date(),
                     "rate note": "SGD rate is the config input" if pol is None else "BIS policy rates"})
    return pd.DataFrame(rows)


def run_part4(panel: pd.DataFrame, out_dir: Path, quotes_path: Path, seed: int = 11) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    T = OPTION_TENOR_YEARS
    inputs = pair_inputs(panel)
    price_rows, exotic_rows = [], []
    for _, p in inputs.iterrows():
        S, rd, rf, vol = p["spot"], p["domestic rate"], p["foreign rate"], p["1y historical vol"]
        K = S * np.exp((rd - rf) * T)
        cf = gk_price(S, K, T, rd, rf, vol)
        pde = gk_pde_crank_nicolson(S, K, T, rd, rf, vol)
        mc, se = mc_european(S, K, T, rd, rf, vol, 200_000, rng)
        price_rows.append({"pair": p["pair"], "spot": S, "strike (ATM forward)": K, "vol": vol,
                           "closed form": cf, "PDE (Crank-Nicolson)": pde, "Monte Carlo": mc,
                           "MC 95% half-width": 1.96 * se, "price as % of spot": 100 * cf / S})
        asian = mc_asian_call(S, K, T, rd, rf, vol, 50_000, 6, rng)
        H = 0.95 * S
        bm, bse, nst = mc_down_and_out_call(S, K, H, T, rd, rf, vol, 50_000, rng)
        H_shift = H * np.exp(-0.5826 * vol * np.sqrt(T / nst))
        exotic_rows.append({"pair": p["pair"],
                            "Asian call (monthly avg), plain MC": asian["plain"][0],
                            "plain MC std error": asian["plain"][1],
                            "Asian call, control-variate MC": asian["control variate"][0],
                            "control-variate std error": asian["control variate"][1],
                            "down-and-out call (95% barrier), daily MC": bm, "barrier MC std error": bse,
                            "barrier closed form, shifted": down_and_out_call_continuous(S, K, H_shift, T, rd, rf, vol)})
    prices, exotics = pd.DataFrame(price_rows), pd.DataFrame(exotic_rows)

    conv = pd.DataFrame()
    if not inputs.empty:
        p = inputs.iloc[0]; S, rd, rf, vol = p["spot"], p["domestic rate"], p["foreign rate"], p["1y historical vol"]
        K = S * np.exp((rd - rf) * T); cf = gk_price(S, K, T, rd, rf, vol)
        ns = np.array([500, 1000, 2000, 5000, 10000, 20000, 50000, 100000])
        errs = [np.mean([abs(mc_european(S, K, T, rd, rf, vol, n, rng)[0] - cf) for _ in range(20)]) for n in ns]
        slope = np.polyfit(np.log(ns), np.log(errs), 1)[0]
        conv = pd.DataFrame({"paths": ns, "mean abs error": errs})

        paths = simulate_gbm(S, T, rd, rf, vol, 100_000, 50, rng)
        ito = {"simulated mean of ln(S_T/S_0)": float(np.log(paths[:, -1] / S).mean()),
               "Ito prediction (rd - rf - vol^2/2) T": (rd - rf - 0.5 * vol ** 2) * T,
               "martingale check: E[exp(-(rd-rf)T) S_T] / S_0": float(np.exp(-(rd - rf) * T) * paths[:, -1].mean() / S)}

        d, g, _ = gk_greeks(S, K, T, rd, rf, vol)
        taylor = []
        for move in (-0.05, -0.02, -0.01, 0.01, 0.02, 0.05):
            dS = S * move
            full = gk_price(S + dS, K, T, rd, rf, vol) - cf
            taylor.append({"spot move": f"{move:+.0%}", "full revaluation": full,
                           "delta only": d * dS, "delta + gamma": d * dS + 0.5 * g * dS ** 2})
        taylor = pd.DataFrame(taylor)

        F = S * np.exp((rd - rf) * T)
        strikes, vols, src, true = load_or_make_quotes(F, T, quotes_path, rng)
        (a_hat, rho_hat, nu_hat), rmse = calibrate_sabr(F, strikes, vols, T)
        prices_from_vol = gk_price(S, strikes, T, rd, rf, vols)
        iv_back = np.array([implied_vol_newton(pr, S, k, T, rd, rf) for pr, k in zip(prices_from_vol, strikes)])
        smile = pd.DataFrame({"strike": strikes, "quoted vol": vols, "SABR fitted vol":
                              sabr_vol(F, strikes, T, a_hat, 0.5, rho_hat, nu_hat),
                              "vol recovered from price by Newton": iv_back})
        sabr_tbl = pd.DataFrame([{"source": src, "alpha": a_hat, "rho": rho_hat, "nu": nu_hat, "fit RMSE": rmse,
                                  "true alpha/rho/nu (demo only)": "" if true is None else
                                  f"{true[0]:.4f} / {true[1]:.2f} / {true[2]:.2f}"}])
        smile.to_csv(out_dir / "part4_smile.csv", index=False)
    else:
        slope, ito, taylor, smile, sabr_tbl = np.nan, {}, pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    vas_tbl, bond_tbl = pd.DataFrame(), pd.DataFrame()
    if "us2y" in panel and panel["us2y"].notna().sum() > 300:
        r = (panel["us2y"].dropna() / 100).resample("W-FRI").last().dropna()
        r = r[r.index >= r.index[-1] - pd.DateOffset(years=15)]
        kappa, theta, sigma = fit_vasicek(r, 1 / 52)
        r0 = float(r.iloc[-1])
        vas_tbl = pd.DataFrame([{"kappa (speed back to mean)": kappa, "theta (long-run level)": theta,
                                 "sigma": sigma, "current rate": r0, "weeks used": len(r)}])
        rows = []
        for tau in (1, 2, 5, 10):
            mcv, mcs = vasicek_bond_mc(r0, tau, kappa, theta, sigma, 20_000, rng)
            cf = vasicek_bond_closed(r0, tau, kappa, theta, sigma)
            rows.append({"maturity (years)": tau, "closed form": cf,
                         "Riccati ODE (numerical)": vasicek_bond_ode(r0, tau, kappa, theta, sigma),
                         "Monte Carlo": mcv, "MC 95% half-width": 1.96 * mcs,
                         "implied yield %": -100 * np.log(cf) / tau})
        bond_tbl = pd.DataFrame(rows)

    if not conv.empty:
        fig, ax = plt.subplots(1, 2, figsize=(12, 4))
        ax[0].loglog(conv["paths"], conv["mean abs error"], marker="o", label=f"slope {slope:.2f}")
        ax[0].loglog(conv["paths"], conv["mean abs error"].iloc[0] * np.sqrt(conv["paths"].iloc[0] / conv["paths"]),
                     "--", label="1/sqrt(n)")
        ax[0].set_title("Monte Carlo error shrinks like 1/sqrt(n)"); ax[0].set_xlabel("paths"); ax[0].legend()
        ax[1].scatter(smile["strike"], smile["quoted vol"], label="quotes")
        kk = np.linspace(smile["strike"].min(), smile["strike"].max(), 100)
        ax[1].plot(kk, sabr_vol(F, kk, T, a_hat, 0.5, rho_hat, nu_hat), label="SABR fit")
        ax[1].set_title(f"Volatility smile, {inputs.iloc[0]['pair']}"); ax[1].legend()
        fig.tight_layout(); fig.savefig(out_dir / "part4_pricing.png", dpi=150); plt.close(fig)

    report = f"""# Part 4: stochastic models and option pricing

Tenor {T} years. Volatility is 1-year historical, since free implied-volatility data isn't available.
The SGD interest rate is an input ({SGD_RATE_PCT}%, set in src/config.py); other rates are the latest BIS policy rates.

## Inputs
{fmt(inputs)}

## European calls: closed form vs PDE vs Monte Carlo (Feynman-Kac says all three agree)
{fmt(prices, floatfmt=".5f")}

## Path-dependent options
{fmt(exotics, floatfmt=".5f")}

## Monte Carlo convergence
Fitted log-log slope {slope:.2f} (theory: -0.5).
{fmt(conv, floatfmt=".6f")}

## Ito's lemma and martingale checks
{fmt(pd.DataFrame([ito]), floatfmt=".6f")}

## Delta-gamma Taylor expansion vs full revaluation
{fmt(taylor, floatfmt=".6f")}

## Volatility smile calibration (SABR, beta = 0.5)
{fmt(sabr_tbl, floatfmt=".4f")}

{fmt(smile, floatfmt=".5f")}

## Vasicek model of the US 2-year yield (MLE on weekly data, last 15 years)
{fmt(vas_tbl, floatfmt=".4f")}

{fmt(bond_tbl, floatfmt=".5f")}

![Pricing](part4_pricing.png)
"""
    (out_dir / "part4_report.md").write_text(report)
    prices.to_csv(out_dir / "part4_european.csv", index=False)
    exotics.to_csv(out_dir / "part4_exotics.csv", index=False)
    inputs.to_csv(out_dir / "part4_inputs.csv", index=False)
    if not bond_tbl.empty:
        bond_tbl.to_csv(out_dir / "part4_vasicek_bonds.csv", index=False)
        vas_tbl.to_csv(out_dir / "part4_vasicek_params.csv", index=False)
    return {"inputs": inputs, "prices": prices, "exotics": exotics, "slope": slope, "ito": ito,
            "taylor": taylor, "sabr": sabr_tbl, "vasicek": vas_tbl, "bonds": bond_tbl}
