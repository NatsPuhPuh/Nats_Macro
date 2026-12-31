Nats Macro

**What moves Asian currencies, and how much of that risk can a Singapore company take off the table?**

Nats Macro is a weekly APAC macro model built in Python. Every run pulls 26 years of free market data from FRED and the BIS, then works through four questions in order: how currencies behave, what drives them together, how a firm should hedge them, and how to price the instruments it would use.

Part 1 · Econometrics: how APAC currencies behave

![Part 1](assets/part1.png)

Daily currency moves have far more extreme days than a normal bell curve would allow. CNY and AUD are the most extreme, with excess kurtosis of 15.1 and 11.3. Add those days up into months and quarters and the extremes average out, just as the central limit theorem predicts. CNY stays jumpy the longest, because China manages its exchange rate and lets it move in steps.

The right panel shows what pushes them around. When the US 2-year yield rises by one percentage point on a day, the yen falls by 3.6% (t = -21.2) and the Singapore dollar by 0.5% (t = -5.4). AUD and CNY show no significant link.

Part 2 · Factors: what drives 11 currencies together

![Part 2](assets/part2.png)

A principal component analysis of 6,778 trading days finds that one shared factor explains 37.8% of all daily moves across 11 APAC currencies. That factor is the US dollar: when it weakens, Asian currencies rise together, led by SGD, AUD and NZD.

The second factor is a split. JPY and THB move one way while INR, MYR and KRW move the other, which fits the yen's role as a safe haven when markets turn nervous. The main factor is stable: estimated on the first and second halves of the sample, its direction matches with a cosine similarity of 0.96.

Part 3 · Portfolio: hedging a Singapore company

![Part 3](assets/part3.png)

Take a Singapore firm earning SGD 75m a year abroad: USD 40m, CNY 15m, JPY 12m and AUD 8m (all in SGD). It can only hedge with USD and JPY forwards. The model finds the hedge that minimises the swings in its FX gains and losses, fits it on data before 2020 and tests it on 2020 onward, data it never saw.

The hedge cuts the firm's monthly FX risk by about 60% in the test period, from SGD 0.58m to 0.23m. The optimal USD hedge, SGD 47.0m, is larger than the USD revenue itself, because selling extra dollars also covers part of the AUD and CNY exposure that moves with the dollar.

Part 4 · Pricing: a model of US interest rates

![Part 4](assets/part4.png)

A Vasicek model, fitted by maximum likelihood to 15 years of weekly US 2-year yields, describes how rates drift back toward a long-run level. From today's 4.85% it implies bond yields rising to 5.88% at 10 years.

Each bond is priced three ways: with the closed-form formula, by solving the Riccati differential equation numerically, and by Monte Carlo simulation. The formula and the ODE agree exactly, and every Monte Carlo price falls within its 95% interval of them.

Run it yourself

```
python3 -m pip install pandas numpy scipy statsmodels matplotlib requests tabulate
python3 weekly_update.py --synthetic
python3 weekly_update.py
```

The first run is a test on made-up data with known answers. The second uses live data. Results, reports and charts go into the `results` folder.

| File | What it does |
|:--|:--|
| `weekly_update.py` | Runs the whole model, parts 1 to 4 |
| `src/config.py` | Settings: dates, currencies, the example firm |
| `src/data_layer.py` | Downloads FRED and BIS data, with saved copies as backup |
| `src/common.py` | Shared helpers for returns and tables |
| `src/part1_econometrics.py` | Distribution tests, ARMA models, regressions, event study |
| `src/part2_factors.py` | Principal component analysis of regional currencies |
| `src/part3_portfolio.py` | Minimum-variance hedge and portfolio optimisation |
| `src/part4_pricing.py` | Option pricing, Vasicek bonds, SABR volatility smile |
| `src/synthetic.py` | Made-up data for the test run |

**Data:** FRED (exchange rates and US Treasury yields) and the BIS (central bank policy rates). Both are free and need no API key.

*Results above are from the run on 31 December 2026, with FRED data to 24 December 2026. The BIS service was down on that day, so the policy-rate parts (the Part 1 event study and Part 4 option pricing) will fill in on the next run.*
