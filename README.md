[README.md](https://github.com/user-attachments/files/37051827/README.md)
<p align="center"><img src="assets/banner.png" alt="Nats Macro" width="100%"></p>

<h1 align="center">What moves Asian currencies, and how much of that risk can a Singapore company take off the table?</h1>

<p align="center">Nats Macro is a model that answers this every week. It downloads 26 years of free market data on 11 Asia Pacific currencies and US interest rates, then tells the story in four chapters. Each chapter builds on the one before it.</p>

<p align="center">
<img src="https://img.shields.io/badge/python-3.12-143167" alt="Python 3.12">
<img src="https://img.shields.io/badge/data-FRED%20and%20BIS-143167" alt="Data from FRED and BIS">
<img src="https://img.shields.io/badge/runs-weekly-F5C5C8" alt="Runs weekly">
</p>

<p align="center">
<a href="#-part-1-how-wild-are-currency-markets">🎢 Markets</a> |
<a href="#-part-2-do-asian-currencies-move-together">🧲 Factors</a> |
<a href="#-part-3-can-a-company-protect-itself">🛡️ Hedging</a> |
<a href="#-part-4-where-are-us-interest-rates-heading">🔮 Rates</a> |
<a href="#run-it-yourself">Run it</a>
</p>

## 🎢 Part 1 How wild are currency markets?

<p align="center"><img src="assets/part1.png" alt="Part 1 charts" width="100%"></p>

Picture a quiet day on the currency market. Most days are exactly that, a small move up or down. But every so often a day comes along that is far bigger than anyone expected, a surprise devaluation or a panic sell off. Economists measure how often these shock days happen with a number called excess kurtosis. Zero means shocks are as rare as a textbook bell curve predicts. Anything above zero means they happen more often than that.

Look at the left chart. On a daily basis the Chinese yuan scores 15 and the Australian dollar 11, so shock days are common. Now add those days up into weeks, months and quarters, and the numbers fall towards zero. The big days get averaged in with the ordinary ones, which is exactly what the central limit theorem says should happen. The yuan calms down slowest, because China manages its currency and lets it move in occasional steps rather than every day.

The right chart asks what pushes these currencies around. The answer is the United States. On a day when the US 2 year Treasury yield rises by one percentage point, the yen falls by 3.6 percent and the Singapore dollar by 0.5 percent. Higher US rates make holding dollars more rewarding, so money flows out of Asia. The t value tells you how sure we can be. Anything beyond 2 is statistically significant, and the yen's 21 is about as certain as economics gets. For the Australian dollar and the yuan the link is too weak to call.

## 🧲 Part 2 Do Asian currencies move together?

<p align="center"><img src="assets/part2.png" alt="Part 2 charts" width="100%"></p>

If you watched 11 Asian currencies every day for 26 years, would you be watching 11 separate stories, or one story told 11 times? A method called principal component analysis answers this. It searches the data for hidden forces, called factors, that push many currencies at once, and ranks them by how much of the daily movement each one explains.

The left chart shows that the first factor alone explains 38 percent of everything that happens. That force is the US dollar. When the dollar weakens, Asian currencies rise together, and when it strengthens, they fall together. Each factor after that explains far less, around 10 percent or under.

The right chart shows each currency's weight in the top two factors. In the dark blue bars nearly every currency leans the same way, which is the dollar effect at work, and the Singapore dollar, Australian dollar and New Zealand dollar follow it most closely. The pink bars show the second factor, a tug of war. The yen and the Thai baht sit on one side, while the Indian rupee, Malaysian ringgit and Korean won sit on the other. The yen is the region's safe haven. When investors get nervous, they buy yen and sell riskier currencies. This pattern is stable over time. The first factor measured in the first half of the sample points in almost exactly the same direction as in the second half.

## 🛡️ Part 3 Can a company protect itself?

<p align="center"><img src="assets/part3.png" alt="Part 3 charts" width="100%"></p>

Now meet an example firm in Singapore. It earns 75 million Singapore dollars a year abroad, mostly in US dollars, but also in yuan, yen and Australian dollars. Every time those currencies move, its profits in Singapore dollars move too. The firm can protect itself with forward contracts, which lock in today's exchange rate for a future sale. The catch is that it can only buy them in US dollars and yen.

The left chart measures risk as how much the firm's monthly currency gain or loss swings around. Doing nothing leaves it exposed to swings of about 0.58 million Singapore dollars a month. The model works out the hedge that makes those swings as small as possible. It learns from data before 2020 and is then tested on 2020 onward, years it never saw, so this is a fair test rather than hindsight. The hedge cuts the risk by 60 percent.

The right chart holds the most interesting result. The firm only earns 40 million in US dollars, but the best hedge sells 47 million forward. Why sell more dollars than it earns? Part 2 explains it. The yuan and the Australian dollar move with the US dollar, so the extra dollar sales also protect the income the firm cannot hedge directly. One honest caveat is that the cost of the forward contracts is not yet included.

## 🔮 Part 4 Where are US interest rates heading?

<p align="center"><img src="assets/part4.png" alt="Part 4 charts" width="100%"></p>

The last chapter turns to interest rates, since they drive the currency moves in Part 1. The Vasicek model treats rates like a ball on an elastic band. They can wander up and down, but they are always pulled back towards a long run level. The model learns how strong that pull is and where the level sits from 15 years of weekly US 2 year yields.

The left chart shows what the model expects. Starting from today's 4.85 percent, it prices bonds that imply yields rising to 5.88 percent for 10 year money. In other words, it expects rates to drift higher over time. Be careful with this one. The pull back to the long run level is very weak in this data, so that level, estimated at about 15 percent, is highly uncertain and the forecast should be read as a sketch rather than a prediction.

The right chart is a check on the maths. Each bond is priced three different ways, with an exact formula, by solving an equation step by step on the computer, and by simulating thousands of possible future paths for rates. The formula and the step by step solution match exactly. The simulated prices differ by at most six hundredths of a cent per dollar of face value, and every gap sits inside its 95 percent error bar, so all three methods agree.

## Run it yourself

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
