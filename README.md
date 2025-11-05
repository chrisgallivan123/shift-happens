<div align="center">

# 📊 Shift Happens

### Statistical Rigor Meets Production Scale

[![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg?style=for-the-badge)](LICENSE)

**Year-over-year flow time comparison tool with shift functions, bootstrap confidence intervals, and large-dataset optimizations**

[What It Does](#-what-it-does) • [Quick Start](#-quick-start) • [Why Shift Functions Matter](#-why-shift-functions-matter) • [Features](#-features)

---

![Shift Function Analysis](docs/screenshots/shift-improvement.png)

*Shift function revealing broad improvement across the entire distribution*

</div>

---

## 🎯 What It Does

**Shift Happens** analyzes flow time distributions to answer: *"Where did improvements happen?"*

The median tells you if typical items improved. **The shift function tells you where**—whether fast items got faster, whether problem items (P85-P95) got worse, or whether the tail compressed.

This tool brings research-grade statistical methods to flow metrics at scale:
- **Bootstrap confidence intervals** for robust estimates
- **Shift function plots** showing percentile-level differences (P10-P90)
- **Mann-Whitney & Brunner-Munzel tests** for statistical significance
- **Rule-based pattern heuristics** that translate stats into plain English
- **Large-dataset optimizations** that handle millions of rows without breaking

---

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/chrisgallivan123/shift-happens.git
cd shift-happens

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

### Usage

1. **Upload a CSV** with at minimum: `Close` (date) and `Flow Time` (numeric)
2. **Select your comparison mode**:
   - **Year-over-Year (Seasonal)**: Match seasonal windows across years to control for calendar effects
   - **Custom Date Ranges**: Compare any two periods
3. **Apply filters** by Flow Item Type, Subdivision, or Type
4. **View results**: ECDF plots, shift functions, X-bar R charts, and per-project/subdivision analysis
5. **Export PDF** with executive summary

![App Interface](docs/screenshots/selection.png)

*Per-project/subdivision selection with search, filtering, and automatic improvement detection*

### Expected CSV Format

| Close       | Flow Time | Project  | Flow Item Type | Subdivision | Type     |
|-------------|-----------|----------|----------------|-------------|----------|
| 2024-03-15  | 12.5      | Alpha    | Feature        | Team A      | Story    |
| 2024-03-16  | 8.3       | Beta     | Defect         | Team B      | Bug      |

**Required columns:**
- `Close`: Date when item was completed
- `Flow Time`: Duration in days

**Optional columns** (enable stratified analysis):
- `Project`: Project or product name
- `Flow Item Type`: Feature, Defect, Risk, Debt
- `Subdivision`: Team, squad, or organizational unit
- `Type`: Artifact type (Story, Bug, Task, etc.)

---

## 🧠 Why Shift Functions Matter

### The Problem with Single Measures

When you compare two periods using just the **median**, you're asking: *"Did the typical item improve?"*

But that's only **one point** in the distribution. You're blind to:
- Whether fast items got faster
- Whether problem items (P85-P95) got worse
- Whether improvements were uniform or concentrated

### What the Shift Function Reveals

The shift function plots **the difference at every percentile** (P10, P20, P30... P90), revealing **where in the distribution** change happened.

**Four Real-World Scenarios:**

#### 1. "We improved, but only the fast items got faster"
- **Median Δ**: -2 days (looks good! ✅)
- **Shift function reveals**: P10-P30 improved by -5 to -8 days, but P80-P90 got **worse** by +1 to +3 days
- **Insight**: Your improvement only helped items that were already fast. Your bottleneck items regressed. The median is misleading.

#### 2. "We fixed the tail"
- **Median Δ**: -1 day (not impressive)
- **Shift function reveals**: P10-P50 barely moved, but P80-P90 improved by -8 to -12 days
- **Insight**: You attacked the bottleneck! The median barely moved because most items were fine, but you cut weeks off your riskiest work.

#### 3. "The distribution compressed"
- **Median Δ**: -3 days
- **Shift function reveals**: P70-P90 improved most (-5 to -10 days), tail compressed toward median
- **Insight**: You made the system more predictable. Less variability, fewer outliers. Flow nirvana.

#### 4. "Hidden regression"
- **Median Δ**: -5 days (wow! 🎉)
- **Shift function reveals**: P10-P50 improved massively, but P80-P90 got **worse** by +2 to +5 days
- **Insight**: You sped up bulk work but created a new problem in the tail. The median celebrates the win, but the shift function warns about emerging risk.

### Why This Matters

| Measure | What It Tells You |
|---------|-------------------|
| **Median difference** | Did the typical item improve? |
| **Shift function** | Did fast items improve? Did slow items improve? Did the tail compress? Did we trade one problem for another? |

The shift function transforms a binary question ("did we improve?") into a **nuanced diagnosis** of system behavior.

---

## ✨ Features

### Core Analysis
- **Shift Function Plots**: Visualize flow time differences across P10-P90 with bootstrap 95% CIs
- **ECDF Comparison**: Compare cumulative distributions to see entire performance profiles
- **X-bar R Charts**: Weekly flow time trends with control limits
- **Statistical Tests**: Mann-Whitney U, Brunner-Munzel, Hodges-Lehmann estimator, Cliff's delta

### Comparison Modes
- **Year-over-Year (Seasonal)**: Compare same seasonal windows (e.g., May-Aug 2023 vs May-Aug 2024)
- **Custom Date Ranges**: Compare any two arbitrary periods with full statistical rigor

### Stratified Analysis
- **Per-Project Charts**: Analyze each project separately with search and filtering
- **Per-Subdivision Charts**: Analyze by team, squad, or organizational unit
- **Multi-Level Filtering**: Filter by Flow Item Type, Subdivision, and Type before analysis

### Production-Ready
- **Large-Dataset Optimizations**: Auto-switches to fast mode for datasets >200K rows
- **5GB File Support**: Handles massive CSVs via configurable upload limits
- **Bootstrap Confidence Intervals**: Robust 95% CIs for all effect estimates
- **PDF Export**: Generate executive summaries with charts and plain-English interpretations

### Interpretation
- **Rule-Based Pattern Heuristics**: Automatically detects patterns like "Broad shift," "Tail improvement," or "Mixed picture"
- **Plain-English Summaries**: Translates statistical results into actionable insights
- **Verdict Flagging**: Clear improvement/slowdown/no-change verdicts with statistical backing

---

## 📊 Sample Output

### Executive Summary

The app generates plain-English interpretations of statistical results:

![Executive Summary](docs/screenshots/summary-output.png)

*Automatic summary with key findings, statistical confidence, and pattern detection*

### Shift Function Examples

**Scenario: Broad Improvement Across Distribution**

![Broad Improvement](docs/screenshots/shift-improvement.png)

*All percentiles improved, with the biggest gains in the tail (P70-P90)*

**Scenario: Mixed Picture - Tail Regression**

![Mixed Picture](docs/screenshots/shift-mixed-picture.png)

*Fast and typical items improved, but problem items (P90) regressed significantly*

**Scenario: Tail Worsened Despite Fast Item Gains**

![Tail Regression](docs/screenshots/shift-tail-regression.png)

*Fast items (P10-P50) improved dramatically, but the tail (P70-P90) degraded - a hidden risk that median alone would miss*

### Per-Project/Subdivision Analysis

![Per-Project Verdicts](docs/screenshots/per-project-table.png)

*Stratified analysis with automatic improvement/slowdown verdicts for each project or team*

### Core Visualizations

The app generates three primary chart types:

1. **ECDF Plot**: Compare cumulative distributions between periods
2. **Shift Function**: See percentile-level differences with bootstrap confidence intervals
3. **X-bar R Chart**: Track weekly trends and detect process changes

Plus **per-project** and **per-subdivision** analysis with search, filtering, and automatic pattern detection.

---

## 🔧 Configuration

### Streamlit Settings

The `.streamlit/config.toml` file includes:

```toml
[server]
maxUploadSize = 5000      # 5GB file upload limit
maxMessageSize = 5000     # WebSocket message size
fileWatcherType = "none"  # Disable file watching for performance
```

### Analysis Options

- **Trim outliers**: Remove top/bottom 2% before analysis
- **Drop zero anomalies**: Exclude 0-day flow times (likely data errors)
- **Minimum floor**: Filter out items below a threshold (e.g., 0.5 days)
- **Minimum N per cohort**: Require minimum sample size for statistical tests

---

## 📚 Statistical Methods

### Effect Size Estimates
- **Median difference**: Robust central tendency comparison
- **P85 difference**: Tail behavior comparison
- **Trimmed mean**: Central tendency with outlier resistance
- **Hodges-Lehmann estimator**: Robust location shift estimate

### Hypothesis Tests
- **Mann-Whitney U**: Non-parametric test for distribution differences
- **Brunner-Munzel**: Generalized Mann-Whitney for unequal variances
- **Cliff's delta**: Non-parametric effect size measure

### Confidence Intervals
- **Bootstrap resampling**: 95% CIs via percentile bootstrap (B=400-1500 depending on dataset size)
- **Large-dataset caps**: Automatic downsampling for stability when N > 200K

---

## 🎯 Use Cases

### Process Improvement Validation
- Did our WIP limit change reduce tail risk or just speed up easy work?
- Are improvements uniform or concentrated in one area?

### Bottleneck Detection
- Which percentiles show the biggest problems?
- Did our intervention target the right part of the distribution?

### Team Comparison
- Which teams or projects improved most?
- Are there hidden regressions in specific areas?

### Executive Reporting
- Generate PDF summaries with plain-English interpretations
- Show statistical rigor without overwhelming stakeholders

---

## 🤝 Contributing

Contributions welcome! Areas of interest:
- Additional visualization types (violin plots, ridgeline plots)
- More sophisticated pattern detection algorithms
- Integration with Flow Framework® taxonomies
- Performance optimizations for even larger datasets

---

## 📄 License

MIT License - see [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgments

Shift function implementation inspired by:
- Rousselet, G. A., Pernet, C. R., & Wilcox, R. R. (2017). "Beyond differences in means: robust graphical methods to compare two groups in neuroscience." *European Journal of Neuroscience*, 46(2), 1738-1748.

Bootstrap methods based on:
- Efron, B., & Tibshirani, R. J. (1994). *An Introduction to the Bootstrap*. CRC press.

---

<div align="center">

**Built with ❤️ for better flow metrics analysis**

[Report Bug](https://github.com/chrisgallivan123/shift-happens/issues) • [Request Feature](https://github.com/chrisgallivan123/shift-happens/issues)

</div>

