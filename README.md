# fractal-trading

Personal research project: apply fractal methods (Hurst, DFA, Lo's modified
R/S, fractional differentiation, multifractal spectra) and Fourier /
wavelet methods to **US equity trading and analysis**.

## Why

Most retail material on "fractal trading" is narrative, not math. This repo
restricts itself to ideas that are (a) grounded in peer-reviewed literature
and (b) falsifiable with out-of-sample evaluation. It also refuses the most
common Fourier misuse - running FFT on raw price to find cycles.

## What's here

- [`IDEAS.md`](IDEAS.md) - concrete analysis and strategy ideas with formulas,
  pseudocode, and evaluation plans. Now contains first-pass empirical
  findings inline.
- [`RESEARCH_NOTES.md`](RESEARCH_NOTES.md) - per-paper notes with honest
  access status.
- [`RESULTS.md`](RESULTS.md) - raw numeric results from each experiment, in
  date order.
- `src/fractal_trading/` - library code
  - `hurst.py` - DFA and Lo's modified R/S (validated on fBm)
  - `mfdfa.py` - multifractal DFA (h(q) spectrum, Delta h)
  - `fracdiff.py` - fixed-width fractional differencing
  - `synthetic.py` - fBm / white noise / AR(1) generators for validation
  - `data.py` - yfinance loader with parquet cache
  - `universe.py` - S&P 100 / Dow 30 ticker lists
  - `backtest.py` - cross-sectional sort harness, i.i.d. and stationary
    block bootstrap CIs, paired Sharpe-difference CI, notional-traded
    transaction costs, t-stat and deflated Sharpe ratio, walk-forward
    variant selection, max-drawdown CI, equal-weight buy-and-hold on every
    report
- `scripts/` - runnable entry points (15 scripts, numbered)
- `tests/` - synthetic-series validation + leakage and cost guards
  (33 tests, all passing)
- `results/` - CSVs and PNGs from runs

## Quick start

```bash
# Use the real system python (MacPorts 3.13). NOTE: on this machine bare
# `python3` resolves to an unrelated work virtualenv and $PYTHONPATH is set
# to a work repo, so both must be bypassed:
#     alias fpy='env -u PYTHONPATH /opt/local/bin/python3.13'
env -u PYTHONPATH /opt/local/bin/python3.13 -m pip install --user \
    yfinance numpy pandas scipy statsmodels matplotlib lightgbm pyarrow

# run the test suite (includes embargo / lookahead guards)
env -u PYTHONPATH PYTHONPATH=src /opt/local/bin/python3.13 -m pytest tests/ -q

# validate estimators on synthetic data
python3 scripts/01_validate_estimators.py

# compute Hurst distribution over S&P 100 (writes CSV + PNG to results/)
python3 scripts/02_hurst_distribution.py --universe sp100

# backtest the Tier-1 Hurst sort strategy
python3 scripts/03_hurst_sort_backtest.py --universe sp100

# compare fractional-differencing factor vs 12-1 momentum
python3 scripts/04_fracdiff_comparison.py

# audit the estimator's own noise floor before trusting any H dispersion
python3 scripts/12_estimator_power.py --end 2026-08-31

# the baseline replication (Bariviera 2017, BTC time-varying Hurst)
python3 scripts/13_bariviera_btc.py --end 2026-08-31
```

**Reproducibility.** Every script that touches market data takes `--end`;
pass it to pin a run (`--end 2026-04-20` reproduces the Round 1-3 numbers,
`--end 2026-08-31` the Round 4-5 re-run). Script 01 is synthetic-only and
needs none. Left unset, `end` defaults to *today*, so the sample silently
grows and numbers drift.

Three things are still not fully pinned:

- **Package versions.** No lockfile. `requirements.txt` records the versions
  the Round 4-5 numbers came from as comments (python 3.13.12, numpy 2.4.3,
  pandas 2.3.3, scipy 1.18.1, statsmodels 0.15.0, yfinance 1.7.0,
  lightgbm 4.7.0).
- **Universe membership.** `universe.py` scrapes S&P constituents live from
  Wikipedia, so a future clean checkout may get a different universe - and a
  different `.data_cache/` key - than the one behind these results.
- **Intraday data (scripts 06 and 11).** yfinance serves 1h bars for only a
  rolling ~730-day window, so `--end` pins these runs only while the parquet
  cache survives. Once the window rolls past a pinned `--end`, that intraday
  result is *unreproducible from the data source*, full stop. The committed
  CSVs in `results/` are the only remaining record.

The S&P 600 row of the findings table is pinned at `--end 2026-04-20`
(the cached 603-ticker sample) because refetching 603 tickers is slow and
rate-limited; the cost-model correction is the only thing that moved it.

## Findings (audited 2026-09-01; data through 2026-08-28)

All net-of-cost Sharpes use 10bps per side with a 95% bootstrap CI, and all
of them reflect the **corrected** cost model - an earlier version
undercharged transaction costs by exactly 2x (see RESULTS.md §I).

| Experiment                             | Stat       | 95% CI         | Verdict |
|----------------------------------------|-----------:|----------------|---------|
| S1: Hurst sort, S&P 100                | Sh  0.25   | [-0.21, 0.68]  | Null    |
| S1: Hurst sort, S&P 600 (small caps)   | Sh -0.23   | [-0.77, 0.33]  | Null    |
| A3: FFD as standalone factor           | Sh -0.31   | wide           | Null    |
| S2: FFD + mom + vol in LightGBM        | Sh -0.07   | [-0.58, 0.41]  | Null    |
| S1: Hurst sort, ETFs (cross-asset)     | Sh -0.59   | [-1.19, -0.09] | Negative (regime bet) |
| Residualized Hurst sort, ETFs          | Sh -0.27   | [-0.81, 0.20]  | Null    |
| MF-DFA Δh VIX gate, **full-sample median** | +0.09 Δ | [-0.33, +0.50] | Null (and leaky - see below) |
| **MF-DFA Δh VIX gate, causal median**  | **-0.26 Δ**| [-0.58, +0.07] | **Negative** |
| Intraday execution: VWAP vs uniform    | -0.17 bps  | t = -1.0       | Null    |
| **Bariviera (2017) BTC replication**   | roll-H std 0.033 | noise floor 0.062 | **Null / era infeasible** |
| Baseline: 12-1 momentum                | Sh  0.07   | [-0.35, 0.52]  | Null    |
| Walk-forward Hurst sort, S&P 100 (n=156 OOS months) | Sh -0.60 | [-1.04, -0.05] | Negative; buy-and-hold 0.90 |

The S&P 600 row is pinned at `--end 2026-04-20` (the cached 603-ticker
sample); every other row runs through 2026-08-28.

Key findings:
1. **Narrow H dispersion in US equities.** S&P 100 full-sample mean
   H = 0.467, std 0.035. Only 3/99 reject Lo's null at 95% (chance).
2. **The mean H of 0.467 is real, not an estimator artifact.** Shuffling
   each stock's own returns (destroys time structure, keeps the fat-tailed
   marginal) gives DFA H = 0.498. US large caps are genuinely, mildly
   anti-persistent. This is the one positive empirical result in the repo -
   and it is not tradeable, see (3).
3. **The 500-day rolling Hurst factor is noise.** Its cross-sectional std
   (0.056) is *below* the estimator's own noise floor at n=500 (0.062), and
   its rank correlation across two DISJOINT 500-day windows is +0.04. Every
   Hurst-sort null in this repo is a sort on a factor with no test-retest
   reliability. The nulls are correct but uninformative about the
   hypothesis - the experiment was underpowered by construction.
4. **Leakage, not skill, drove GBM Sharpe 1.84.** 22-day embargo fix
   collapsed it to 0.015. The embargo is now correct and pinned by a test.
   With costs charged correctly it is -0.07.
5. **The VIX regime gate was leaky too.** It thresholded Δh on the
   *full-sample* median, so the 2008 gate depended on 2026 data. Replacing
   it with an expanding-window median drops the gate's Sharpe from 0.71 to
   0.36 - *below* buy-and-hold's 0.62. The repo's "best signal" was an
   artifact.
6. **ETF Hurst sort is a long-commodities/short-bonds regime bet in
   fractal clothing**, and after controlling for asset class and vol
   (R^2 = 0.996) the residual sort is null.
7. **Intraday volatility concentrates at market open** (2.4x average).
   Real microstructure finding, but "avoid open" execution is *worse*
   than uniform on mean cost.

8. **The baseline was never run, and cannot be.** Bariviera (2017) - the
   paper this whole program rests on - shows BTC persistent in 2011-2013.
   yfinance's BTC history starts 2014-09, so that era is unreachable here.
   On the era that is reachable, rolling 500-day H has std 0.033 against a
   0.062 noise floor: indistinguishable from no memory. The full-sample
   H of 0.562 *looks* persistent but no sub-period reproduces it and Lo's
   test does not reject - it is regime mixing, and it is exactly the
   artifact this repo would have reported as a finding in Round 1.
9. **Costs were undercharged 2x** in every net-of-cost number, because the
   cost base was a gross-normalized turnover ratio rather than notional
   traded. Fixing it moved the GBM from +0.02 to -0.07 and the FFD factor
   from ~0.01 to -0.31. High-turnover strategies were the most flattered.

10. **Walk-forward, out-of-sample in the parameter choice too**
   (`scripts/15_walkforward.py`, 2026-12-25). Six variants (long high-H or
   low-H, 3/5/10 quantiles); each test year trades the variant with the best
   net Sharpe over the previous 60 months. 156 out-of-sample months,
   2012-09 to 2026-08, cost per side = half-spread 2 + fee 1 + slippage (bps),
   block-bootstrap 95% CIs:

   | Cost/side | OOS Sharpe | 95% CI | t | Max drawdown | 95% CI | Best variant in hindsight |
   |---:|---:|---|---:|---:|---|---:|
   | 3 bps  | -0.51 | [-0.97, 0.05]  | -1.84 | -62% | [-81%, -24%] | 0.21 |
   | 5 bps  | -0.54 | [-0.99, 0.02]  | -1.93 | -63% | [-81%, -24%] | 0.19 |
   | 10 bps | -0.60 | [-1.04, -0.05] | -2.15 | -65% | [-83%, -27%] | 0.12 |
   | 20 bps | -0.30 | [-0.92, 0.27]  | -1.09 | -49% | [-78%, -22%] | -0.02 |
   | 40 bps | -0.49 | [-1.11, 0.09]  | -1.75 | -59% | [-83%, -30%] | -0.29 |
   | Equal-weight buy-and-hold, same months | 0.90 | [0.40, 1.50] | 3.25 | -23% | [-39%, -11%] | |

   Embargoed pick (`walk_forward(..., embargo=24)`): the last 24 training
   months are dropped, so the pick uses months t-60..t-25 and shares no
   500-day factor input with the test year. Same 156 months:

   | Cost/side | OOS Sharpe, k=0 | OOS Sharpe, k=24 | 95% CI, k=24 | t, k=24 | Max drawdown, k=24 |
   |---:|---:|---:|---|---:|---:|
   | 3 bps  | -0.51 | 0.31  | [-0.24, 0.83] | 1.12  | -25% |
   | 5 bps  | -0.54 | 0.29  | [-0.26, 0.80] | 1.02  | -25% |
   | 10 bps | -0.60 | 0.22  | [-0.33, 0.73] | 0.79  | -25% |
   | 20 bps | -0.30 | -0.07 | [-0.64, 0.50] | -0.26 | -34% |
   | 40 bps | -0.49 | -0.31 | [-0.88, 0.25] | -1.12 | -46% |

   Still no edge: every k=24 interval contains zero and the best t is 1.12
   against buy-and-hold's 3.25. The sign flip at low cost says the k=0
   losses came from chasing the most recent two years, not that the
   embargoed pick has skill; k=24 also shortens the fit to 36 months, so
   the two effects are not separated here (Future work 8).

   No edge at any cost, and no variant beats zero even picked in hindsight
   once costs reach 20 bps. Trailing Sharpe on a noise factor picks last
   window's lucky variant, which then reverts; the row is not monotone in
   cost because the picks change with it. The one interval that excludes
   zero is negative, is one of five correlated rows, and is not a signal to
   trade the other way. The universe is still survivors-only.

**Interpretation.** Nine directional + execution tests plus the baseline
replication -- ten in total. **Zero** reject zero at 95%; the two that
once looked marginal were both leakage, and every net number was
additionally flattered by a 2x cost discount. The durable output is the
**infrastructure** (bootstrap CIs i.i.d. *and* block, a cost model that
charges notional traded, embargoed
walk-forward, composition + residualization audits, and an estimator
noise-floor calibration) and five methodological lessons: audit the
embargo, audit *every* threshold for full-sample contamination, audit
composition, residualize before claiming edge, and **measure the
estimator's noise floor before believing any dispersion you sort on**.

The last one subsumes the rest. The 500-day DFA noise floor is 0.062 while
the true cross-sectional H dispersion is ~0.027, so no Hurst sort at this
window could ever have resolved the effect. That was computable on day one.

See `RESULTS.md` for full numbers and `IDEAS.md` for what's still worth doing.

## What a desk would still ask

| Question | Status |
|---|---|
| Is DFA unbiased, and how noisy at the lookback used? | Measured (script 12): unbiased, SE 0.062 at n=500 |
| Does any sort beat zero net of costs? | Measured: no (table above) |
| Does any survive a multiple-testing correction? | Measured: no (script 14) |
| Naive baseline over the same sample | Measured: 12-1 momentum, Sharpe 0.07 net |
| Is the Hurst factor reliable enough to sort on? | Measured: no, rank correlation +0.04 across disjoint windows |
| Same tests on a survivorship-free universe | Not done; needs paid data (below) |
| Hurst on intraday bars, where n is large enough to resolve it | Not done; yfinance keeps ~730 days of 1h bars |
| Bariviera's 2011-2013 BTC era | Not reachable from yfinance (starts 2014-09) |

Paid data, off. Nothing here is wired in; prices read from the vendors' own
pages on 2026-12-24. The plug-in point is `load_prices()` in `data.py`.

| Source | What it would add | Cost |
|---|---|---|
| Norgate Data, US Stocks Platinum | Delisted securities and historical index constituents back to 1990: removes the survivorship bias every Sharpe here carries | $630/yr ($346.50 per 6 months) |
| Massive (formerly Polygon) Stocks Developer | 10 years of history with delisted tickers kept (vendor's claim): enough intraday n for a Hurst factor above its noise floor | $79/mo; Advanced, 20+ years, $199/mo |
| CRSP via WRDS | The academic standard for the same question | price unverified (institutional quote) |

Given ten nulls, none of these is worth buying for this project as it stands.

## Future work

The project is closed with ten nulls; these are what would reopen it, not a
plan.

1. **Survivorship-free rerun** (owner decision: Norgate Platinum, $630/yr).
   Why: every Sharpe here is biased upward by a survivors-only universe. How:
   a Norgate branch in `data.load_prices()` and point-in-time membership in
   `universe.py`, then rerun scripts 03, 05, 07. Done when: the findings table
   has a survivorship-free column.
2. **Hurst where the estimator can resolve it.** The 500-day DFA noise floor
   (0.062) exceeds the cross-sectional dispersion (~0.027). How: intraday bars
   (n in the tens of thousands) through `rolling_factor`, noise floor from
   script 12 at that n. Needs more than yfinance's 730 days of 1h bars. Done
   when: test-retest rank correlation across disjoint windows is reported and
   is either above ~0.3 or the idea is dropped.
3. **Ledger rows still entered by hand or missing.** Script 10 does not
   call `record_trial`; the VIX gate's two rows in `results/trials.csv` were
   entered from `RESULTS.md` (causal gate: annual Sharpe 0.36, n = 235
   21-day periods). Script 15's two stitched walk-forward series (k=0,
   k=24) are selections among recorded variants and are not rows, which
   understates the count if they are read as strategies. How:
   `record_trial("10", ...)` on `gate_causal`; `record_trial("15",
   f"walk_forward train=.. embargo=..", oos)` at the headline cost; rerun
   script 14 and restate the deflated table. Done when: no ledger row is
   hand-entered and the README table matches the rerun.
4. **Net-of-cost series.** The committed `*returns*.csv` are gross, so script
   14 is an upper bound. How: also save `net_returns(10)` from scripts 03-09.
5. **Pin the universe.** `universe.py` scrapes constituents live; commit a
   dated snapshot so a clean checkout reproduces the cache key.
6. **Walk-forward the other sorts.** Script 15 covers only the S&P 100 Hurst
   sort, because `hurst_factor_sp100_rolling.csv` is the one committed factor
   panel. Not done 2026-12-26: `.data_cache/` holds only the S&P 100 daily
   panel, pinned to 2026-08-31, so scripts 04, 05 and 08 each need a fresh yfinance
   download plus a rolling factor; their runtime was not measured. How:
   have scripts 04, 05 and 08 save their factor panels to `results/`, then
   take the panel name as a script 15 argument. Done when: the walk-forward
   table has a row per sort.
7. **Measured spread instead of a parameter.** Script 15 charges a flat
   half-spread of 2 bps. How: per-name quoted spread from tick data (Massive
   row above; owner decision) into `net_returns` as a per-rebalance,
   per-name charge. Done when: the cost table has a measured-spread row.
8. **Separate the embargo from the shorter fit.** The k=24 walk-forward
   picks on 36 months where k=0 picks on 60, so its higher Sharpe (0.22 vs
   -0.60 at 10 bps, CI [-0.33, 0.73]) may be window length, not purging.
   How: `scripts/15_walkforward.py --train 84 --embargo 24` (60 effective
   months; the OOS span shortens by 24 months, so rerun k=0 on the same
   months), and k in {6, 12}. Each run is one more trial for
   `results/trials.csv`. Done when: the table has train-length-matched rows
   on a common OOS span.
9. Never built from `IDEAS.md`: S3 (Lo-filtered trend universe), S5 (sector
   Hurst rotation), S6 (Carr-Madan pricer).

## Caveats

- **Survivorship bias.** yfinance gives you currently-listed tickers only.
  Delistings are missing. All backtest Sharpes are biased upward, and the
  `dropna(thresh=...)` universe filter uses full-sample availability, which
  compounds it.
- **Estimator power, not just estimator bias.** DFA is unbiased here
  (bias <= 0.007 on fBm, and 0.498 on shuffled real returns), but its
  standard error is 0.062 at n=500 and 0.015 at n=5400. Any claim about
  cross-sectional H dispersion must be compared against that floor.
- **Costs are charged on notional traded** (`sum|dw|` per rebalance), not on
  a gross-normalized turnover ratio. The latter halves the charge on a
  dollar-neutral book; that was the bug through Round 4. `turnover` is still
  *reported* as a fraction of the gross book, so it is not the cost base -
  don't reintroduce it as one.
- **Multiple testing, measured** (`scripts/14_multiple_testing.py`, which
  needs no network: it reads the committed monthly L/S series, GROSS of
  costs, so these are upper bounds). The trial count comes from the ledger
  `results/trials.csv`: each backtest script upserts (script, params,
  monthly Sharpe, n) keyed on script and params, so a rerun does not
  double-count. It holds 16 trials: the eight committed series, script 15's
  five other quantile/side variants, and three runs that never wrote a
  series (the leaky GBM, the leaky and the causal VIX gate). Rows with an
  empty Sharpe (never saved, or measured with a lookahead) count toward the
  16 but not toward the dispersion, which is the std of the 14 recorded
  monthly Sharpes, 0.097. The best series, the S&P 100 Hurst sort (n = 216
  months), has t = 1.57 and a 0.95 probability of a positive true Sharpe
  taken alone. Deflated (Bailey & Lopez de Prado):

  | Trials | Expected best Sharpe under zero skill | Its Sharpe | Deflated probability |
  |---|---|---|---|
  | 8 (committed series only, the old count) | 0.35 | 0.37 | 0.53 |
  | 16 (ledger) | 0.60 | 0.37 | 0.16 |

  Every other series is below 0.04. Nothing survives, before costs. The
  dispersion doubled because script 15's long-low-H variants mirror the
  long-high-H ones. No lookback other than 500 days and no quantile count
  other than 3/5/10 is recorded as run in `RESULTS.md`, the notes or git
  history; any that were run and left no trace are still uncounted.
- **Monthly L/S returns are non-overlapping**, so the i.i.d. bootstrap in
  `BacktestResult.bootstrap_sharpe_ci` is admissible for them. It is NOT
  admissible in general; use `sharpe_ci(..., expected_block=k)` for daily or
  overlapping series. One committed series (`hurst_ls_returns_sp100`) has
  significant serial correlation (Ljung-Box p = 0.006) and its i.i.d. CI
  excludes zero where the block-bootstrap CI does not.
- Fractional-differencing was tested both as a standalone factor and as one
  feature in a GBM (script 07). Both null.
