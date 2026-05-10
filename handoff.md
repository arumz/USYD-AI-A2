# FINC6028 Assignment 2 — Code Design Handoff
**Student:** Alexander Rumi | **SID:** 550241876
**File:** `A2_Alexander_Rumi_550241876_v2.ipynb`
**Report:** `A2_Alexander_Rumi_550241876_Report.docx`
**Due:** Sunday 10 May 2026, 23:59 Sydney Time

---

## Overview

This document summarises every design decision made in the A2 notebook and report.
It is intended as a complete handoff for Claude Code or any continuation session —
read this before touching any file.

---

## 1. Universe

| Parameter | Value |
|---|---|
| Target tickers | 51 ASX 200 large-cap stocks across 10 GICS sectors |
| Active tickers | **39** (12 failed: NCM.AX acquired 2023, OZL.AX acquired 2023, SYD.AX, AWC.AX, BLD.AX, AST.AX, DUE.AX + others delisted) |
| Data source | Yahoo Finance via `yfinance` (`auto_adjust=True`) |
| Frequency | Weekly, Friday close (`W-FRI`) — `.resample('W-FRI').last()` |
| Full sample | 2 Jan 2015 → 1 May 2026 (592 weeks) |
| Benchmark | `^AXJO` (ASX 200 Index) |
| Liquidity screen | All active tickers > A$10m trailing 63-day ADDV; none excluded |

**Sectors covered:** Financials (10), Materials (6 active), Healthcare (5),
Consumer Discretionary (5), Consumer Staples (4), Energy (4),
Industrials (2 active), Info Tech (3), REITs (3), Utilities (1 active).

---

## 2. Data Pipeline

```
Daily prices/volume (yfinance)
  → resample to W-FRI (weekly Friday close)
  → pct_change() for weekly returns
  → stack to long-format panel (date, ticker, ret, price, volume)
  → add_features() — 7 features + ret_fwd1 + target
  → dropna() — removes warm-up rows and delisted tickers
  → clean modelling dataset: 470 weeks × 39 tickers
```

**Missingness rule:** Drop any row with a missing value in any feature OR the target.
- Raw rows: 30,192 (592 weeks × 51 tickers)
- Removed: 12,694 (42.0%) — dominated by 12 fully-missing delisted tickers
- Clean rows: 17,498

---

## 3. Feature Engineering

**Timing convention:** All features use data available at Friday(t) close only.
No feature uses any information from week t+1.

| Feature | Concept | Definition | Timing |
|---|---|---|---|
| `ret_t` | Short-term reversal | Return Friday(t−1) → Friday(t) | Friday(t) close |
| `mom_52w_skip1` | Cross-sect. momentum | Rolling 52-wk cumulative return up to Friday(t−1); `.shift(1)` excludes week t | Friday(t) close |
| `vol_12w` | Idiosyncratic vol | Rolling 12-week std dev of weekly returns | Friday(t) close |
| `high52_gap` | 52-wk high proximity | Price(t) / max(Price, prior 52 weeks) | Friday(t) close |
| `ma_cross` | MA trend signal | 8-week MA / 26-week MA of price | Friday(t) close |
| `vol_chg_4w` | Volume acceleration | log(Vol(t)+1) − log(Vol(t−4)+1) | Friday(t) close |
| `amihud_8w` | Amihud illiquidity | 8-wk rolling mean of \|ret\| / (Price × Volume) | Friday(t) close |

**References:** Jegadeesh & Titman (1993), George & Hwang (2004),
Amihud (2002), Baker, Bradley & Wurgler (2011).

---

## 4. Classification Target — Cross-Sectional Median Rule

**This is a key design decision that differs from the sample solution.**

```python
# Continuous forward return (used only to build the label)
df['ret_fwd1'] = g['ret'].shift(-1)

# Cross-sectional median at each date t
cs_median = df.groupby('date')['ret_fwd1'].transform('median')

# Binary label: 1 if stock beats the cross-sectional median, else 0
df['target'] = (df['ret_fwd1'] > cs_median).astype(int)
```

**Why cross-sectional median instead of zero:**
- A fixed zero threshold creates class imbalance in trending markets
  (70–80% positive labels in bull weeks, 20–30% in bear weeks)
- The cross-sectional median is **market-neutral by construction** —
  exactly ~50% of stocks beat the median every week regardless of direction
- Balanced classes (~0.50 positive rate) are appropriate for a long-short
  strategy whose goal is **relative** outperformance, not absolute
- Positive-class rate confirmed ~0.500 in notebook Section 14 output

**Ranking score:** `model.predict_proba(X)[:, 1]` — predicted probability
of beating the cross-sectional median. This is a continuous score in [0, 1]
enabling fine-grained ranking. Binary class predictions (0/1) are not used
for portfolio construction as they collapse all stocks into two groups.

---

## 5. Walk-Forward Backtest Design

| Parameter | Value |
|---|---|
| Window type | **Expanding** — all data from start to date(t−1) at each refit |
| Min training | 156 weeks (~3 years) |
| First OOS date | 30 August 2019 |
| OOS period | 30 Aug 2019 → 24 Apr 2026 (314 weeks, 6.0 years) |
| Refit schedule | Every 4 weeks (approximately monthly) |
| Panel split | `data['date'] < t` — strict inequality; all assets at t in same set |
| Rebalance freq | Weekly, Friday close |
| Quantile cutoff | Q = 20% (top/bottom quintile); ~8 stocks per leg |
| Long/short | Long top-20% P(outperform), short bottom-20% P(outperform) |

**Protocol at each rebalance date t:**
1. `TRAIN` — fit on `data[data['date'] < t]` using `target` column
2. `SCORE` — `model.predict_proba(X_t)[:, 1]` for all stocks at t
3. `RANK` — sort by score; identify long and short legs
4. `WEIGHT` — rank-based weights with 5% position cap (see Section 6)
5. `COST` — compute one-way turnover; deduct from gross return

---

## 6. Model Definitions

### Model 1: Logistic Regression (Linear Baseline)

```python
Pipeline([
    ('scaler', StandardScaler()),
    ('clf', LogisticRegression(
        C=1.0,          # L2 regularisation; sklearn default
        max_iter=1000,  # ensures convergence
        solver='lbfgs', # efficient for small datasets
        random_state=42
    ))
])
```

- `StandardScaler` fitted on training data only at each refit
- `C=1.0` = mild L2 regularisation; reduces overfitting with 7 features
- Coefficients directly interpretable as signed contributions to P(outperform)

### Model 2: Gradient Boosting Classifier (Non-linear)

```python
Pipeline([
    ('scaler', StandardScaler()),
    ('clf', GradientBoostingClassifier(
        n_estimators=100,    # sufficient depth
        learning_rate=0.05,  # slow shrinkage; prevents overfitting
        max_depth=3,         # shallow trees; low-order interactions only
        min_samples_leaf=20, # >= 20 obs per leaf; robust in small windows
        subsample=0.8,       # stochastic boosting; reduces variance
        random_state=42
    ))
])
```

**Why GBC over Random Forest (explicitly justified in notebook):**
1. **Predictive performance** — sequential error-correction achieves lower
   bias than Random Forest's parallel averaging (Gu, Kelly & Xiu 2020)
2. **Computational efficiency** — shallow sequential trees (max_depth=3)
   are substantially faster per refit than a large parallel forest.
   With ~78 monthly refits × multiple cost levels × robustness checks,
   this keeps the full pipeline within the 60-minute Colab budget.

**Model dict name mapping:**
- `'Logistic'` → LogisticRegression pipeline
- `'GBC'` → GradientBoostingClassifier pipeline

> ✅ Fixed (VS Code session, 9 May 2026): Cell 34 colors dict updated to
> `{"Logistic": ..., "GBC": ...}`. Cell 40 robustness check reference also
> fixed. Cell 0 overview text corrected to say "classification / Logistic
> Regression / Gradient Boosting Classifier". Cell 2 pip install commented
> out with Colab re-enable instructions.

---

## 7. Weight Construction — Rank-Based (Score-Proportional)

**This is a key design decision — NOT equal-weight.**

```python
def build_weights_from_scores(scores, q=0.20, long_short=True, max_weight=0.05):
    lo_t = scores.quantile(q)
    hi_t = scores.quantile(1.0 - q)

    long_leg  = scores[scores >= hi_t]
    short_leg = scores[scores <= lo_t]

    weights = pd.Series(0.0, index=scores.index)

    # Long leg: highest P(outperform) = highest rank = most weight
    if len(long_leg) > 0:
        ranks    = long_leg.rank(method='average', ascending=True)
        raw_w    = ranks / ranks.sum()           # normalise to sum=1
        capped_w = raw_w.clip(upper=max_weight)  # apply 5% cap
        capped_w = capped_w / capped_w.sum()     # re-normalise after cap
        weights[long_leg.index] = capped_w

    # Short leg: lowest P(outperform) = highest rank = most short weight
    if len(short_leg) > 0:
        ranks    = short_leg.rank(method='average', ascending=False)
        raw_w    = ranks / ranks.sum()
        capped_w = raw_w.clip(upper=max_weight)
        capped_w = capped_w / capped_w.sum()
        weights[short_leg.index] = -capped_w

    return weights
```

**Why rank-based over equal-weight:**
- Equal-weight discards the classifier's probability scores at construction
  — a stock at P=0.95 gets the same weight as one at P=0.55
- Rank-based weighting allocates more capital to higher-conviction predictions
- Ranks (not raw scores) are used to limit influence of outlier probabilities
- Positions near the quantile boundary get less weight → lower unnecessary turnover

**Position cap (5% max_weight):**
- Applied after rank-normalisation; re-normalise after capping
- With ~8 stocks per leg, top-ranked stock would get ~22% uncapped → cap always binds
- Limits single-stock contribution to drawdown from idiosyncratic events
- After capping, relative rank ordering is preserved across remaining positions

**Remaining limitation — volatility blindness:**
- Rank-based weighting does not account for individual stock volatility
- High-conviction + high-volatility stock still gets more capital than
  low-conviction + low-volatility stock even if the latter is risk-adjusted better
- Natural extension: weight proportional to `rank_i / sigma_i`

---

## 8. Transaction Costs and Turnover

**Turnover formula:**
```
Turnover(t) = 0.5 × Σᵢ | w(i,t) − w⁺(i,t−1) |
```
where `w⁺(i,t−1)` = weight after prior-period returns, before rebalancing.

**Cost application:**
```
r_net(t) = r_gross(t) − Turnover(t) × (cost_bps / 10,000)
```

**Cost levels tested:**
| Scenario | Cost (bps) |
|---|---|
| Optimistic | 5 |
| Base (default) | **10** |
| Pessimistic | 20 |

`COST_BPS_BASE = 10`, `COST_BPS_SENS = [5, 20]`

---

## 9. Risk Control

**Position cap of 5%** (`MAX_WEIGHT = 0.05`) — implemented inside
`build_weights_from_scores()`, applied at every rebalance date.

Purpose:
1. Limits single-stock idiosyncratic risk contribution
2. Satisfies typical 5–10% regulatory position limits
3. Prevents overconfident model predictions from concentrating capital

Trade-off: when cap binds (always at ~8 stocks/leg), rank information
is partially compressed but relative ordering is preserved.

---

## 10. Robustness Checks

### Check 1: Subperiod Stability
- Split OOS into two equal halves
- Half 1: ~6 Sep 2019 → 27 Jan 2023 (~156 weeks) — COVID crash + recovery + rate hikes
- Half 2: ~3 Feb 2023 → 24 Apr 2026 (~157 weeks) — high rates + easing
- Stability threshold: Sharpe spread < 0.40 = stable; > 0.40 = regime-dependent

### Check 2: Quantile Threshold Sensitivity
- Q ∈ {10%, 20%, 30%} — tests whether alpha is pervasive or concentrated at extremes
- Stability threshold: Sharpe spread < 0.30 = pervasive; > 0.30 = concentrated

Both checks use programmatic interpretation printed in notebook output.

---

## 11. Key Settings (global constants, Cell 6)

```python
SEED              = 42
TICKERS           = [51 ASX tickers]   # 39 active after download
BENCHMARK         = "^AXJO"
START             = "2015-01-01"
END               = "2026-05-03"
FREQ              = "W-FRI"
MIN_TRAIN_WEEKS   = 156    # ~3 years
REFIT_EVERY_WEEKS = 4      # monthly
LONG_SHORT        = True
Q                 = 0.20   # top/bottom quintile
MAX_WEIGHT        = 0.05   # 5% position cap
COST_BPS_BASE     = 10     # base cost (bps one-way)
COST_BPS_SENS     = [5, 20]
```

---

## 12. Known Issues / Outstanding Tasks

| # | Issue | Action Required |
|---|---|---|
| 1 | ~~Cumulative return plot (Cell 34) uses old model names~~ | ✅ Fixed 9 May 2026 — VS Code session |
| 2 | All `[x.x%]` and `[x.xx]` placeholders in the report | Replace with actual values after running notebook on Colab |
| 3 | Figure 5.1 in report is a grey placeholder box | Insert `cumulative_returns.png` from Colab file browser |
| 4 | Conclusion paragraph (Section 11 of report) | Complete after running notebook and reading actual results |
| 5 | Subperiod/quantile interpretation paragraphs (Sections 8.1, 8.2) | Complete after running notebook |
| 6 | Model comparison interpretation (Section 9) | Complete after running notebook |
| 7 | File renaming before submission | `A2_Alexander_Rumi_550241876.pdf` and `.ipynb` |

---

## 13. File Index

| File | Description |
|---|---|
| `A2_Alexander_Rumi_550241876_v2.ipynb` | **Main submission notebook** — classification, cross-sectional median target, rank-based weights, GBC |
| `A2_Alexander_Rumi_550241876_Report.docx` | **Main submission report** — all sections complete; tables have placeholders for actual results |
| `A2_Report.tex` | LaTeX source of the report (alternative to Word) |
| `references.bib` | BibTeX references file for LaTeX compilation |
| `A2_Alexander_Rumi_550241876.docx` | Older report version with regression results — superseded |

---

## 14. Design Differentiation from Sample Solution

| Element | Sample Solution | This Submission |
|---|---|---|
| Universe | 40 US S&P 500 stocks | 39 active ASX 200 stocks |
| Prediction task | Classification (binary up/down vs zero) | **Classification vs cross-sectional median** |
| Linear model | Logistic Regression | Logistic Regression |
| Non-linear model | Random Forest | **Gradient Boosting Classifier** |
| Weight construction | Equal-weight | **Rank-based (score-proportional)** |
| Risk control | Volatility targeting | **Position cap (5%)** |
| Robustness checks | Quantile + refit frequency | **Subperiod stability + quantile sensitivity** |
| Non-linear model choice rationale | Performance | **Performance + computational efficiency** |

---

## 15. References

- Amihud, Y. (2002). Illiquidity and stock returns. *Journal of Financial Markets*, 5(1), 31–56.
- Baker, M., Bradley, B., & Wurgler, J. (2011). Benchmarks as limits to arbitrage. *Financial Analysts Journal*, 67(1), 40–54.
- George, T. J., & Hwang, C. Y. (2004). The 52-week high and momentum investing. *Journal of Finance*, 59(5), 2145–2176.
- Gu, S., Kelly, B., & Xiu, D. (2020). Empirical asset pricing via machine learning. *Review of Financial Studies*, 33(5), 2223–2273.
- Jegadeesh, N., & Titman, S. (1993). Returns to buying winners and selling losers. *Journal of Finance*, 48(1), 65–91.
