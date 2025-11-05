# app.py
# Flow Time YoY Analyzer — deterministic, large-safe edition

import io
import warnings
import datetime as dt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

warnings.filterwarnings("ignore", message="Could not infer format", category=UserWarning)
st.set_page_config(page_title="Flow Time YoY Analyzer", layout="wide")
from cycler import cycler

# ---- Planview palette (from brand guide) ----
BRAND = dict(
    # Primary Colors
    red="#B60001",          # Planview Red (Primary)
    steel="#6A94AA",        # Steel Blue (Primary - accent only)
    scarlet="#780009",      # Scarlet (Primary)
    flash_red="#E2251B",    # Flash Red (Primary)
    
    # Secondary Colors (keeping existing for compatibility)
    black="#000000",        # Black (Secondary)
    blue="#023779",         # Brand Blue
    gold="#FFAC47",
    grass="#09AA61",
    turquoise="#12D8E2",
    violet="#451F55",
    
    # neutrals for grids/lines
    gray_200="#E6E8EB",
    gray_400="#C4C9CF",
    gray_700="#4A5568",
)
# ---- Paste this CSS block AFTER BRAND is defined, BEFORE any st.title(), etc. ----
st.markdown(
    f"""
    <style>
      :root {{
        --brand-red: {BRAND["red"]};
        --brand-steel: {BRAND["steel"]};
        --brand-scarlet: {BRAND["scarlet"]};
        --brand-flash-red: {BRAND["flash_red"]};
        --brand-black: {BRAND["black"]};
      }}
      h1, h2, h3, h4 {{ color: var(--brand-red); }}
      .stAlert > div {{ border: 1px solid var(--brand-steel); }}
      /* Optional: tweak table header weight */
      thead tr th {{ font-weight: 700 !important; }}
    </style>
    """,
    unsafe_allow_html=True
)
def set_matplotlib_branding():
    # Global defaults for clean, brandy charts
    plt.rcParams.update({
        "axes.edgecolor": BRAND["gray_400"],
        "axes.labelcolor": BRAND["blue"],
        "xtick.color": BRAND["gray_700"],
        "ytick.color": BRAND["gray_700"],
        "grid.color": BRAND["gray_200"],
        "grid.linestyle": "-",
        "grid.linewidth": 0.6,
        "axes.grid": True,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "legend.frameon": False,
        # Chart color cycle (Planview primary colors first, then secondary)
        "axes.prop_cycle": cycler(color=[
            BRAND["red"], BRAND["steel"], BRAND["scarlet"], BRAND["flash_red"],
            BRAND["black"], BRAND["blue"], BRAND["grass"], BRAND["gold"], BRAND["turquoise"], BRAND["violet"]
        ])
    })

# Call once at startup (below your imports)
set_matplotlib_branding()

# =============================================================================
# Constants / knobs
# =============================================================================
CLOSE_DATE_FORMAT = "%b %d, %Y"  # e.g., "Aug 22, 2025"

SAFE_ROW_CAP       = 200_000   # switch to "fast" mode when rows exceed this
PLOT_N_MAX         = 100_000   # max points per series sent to matplotlib
SHIFT_MAX_N        = 100_000   # cap series length used inside shift plot
BOOT_B_SMALL       = 400
BOOT_B_LARGE       = 1500
BOOT_MAX_N         = 20_000    # cap bootstrap sample size per cohort
HL_MAX_PAIRS       = 250_000   # max pairwise diffs sampled for HL
DELTA_FROM_U_TIES  = True      # approximate Cliff's δ from U (handles ties approximately)

# =============================================================================
# Light helpers
# =============================================================================
def parse_close(series: pd.Series) -> pd.Series:
    out = pd.to_datetime(series, format=CLOSE_DATE_FORMAT, errors="coerce")
    st.caption(f"🗓️ Parsed Close using fixed format `{CLOSE_DATE_FORMAT}`")
    return out

def describe(arr):
    arr = np.asarray(arr, dtype=float)
    if len(arr) == 0:
        return dict(N=0, Median=np.nan, P85=np.nan, Mean=np.nan, Std=np.nan, Min=np.nan, Max=np.nan)
    return dict(
        N=len(arr),
        Median=float(np.median(arr)),
        P85=float(np.percentile(arr, 85)),
        Mean=float(np.mean(arr)),
        Std=float(np.std(arr, ddof=1)) if len(arr) > 1 else np.nan,
        Min=float(np.min(arr)),
        Max=float(np.max(arr)),
    )

def throughput_per_week(n, start_date, end_date):
    days = (end_date - start_date).days + 1
    return float(n / (days / 7)) if days > 0 else np.nan

# --- SAFE Hodges–Lehmann (median of pairwise differences) ---
def hodges_lehmann_safe(after, before, rng=None):
    """Approximate HL without allocating n*m pairs.
       Strategy: uniform sample of index pairs capped at HL_MAX_PAIRS.
       If data are tiny, compute exactly; if huge, sample."""
    a = np.asarray(after, dtype=float); b = np.asarray(before, dtype=float)
    na, nb = int(len(a)), int(len(b))
    if na == 0 or nb == 0: return np.nan, "empty"
    total_pairs = na * nb
    if total_pairs <= HL_MAX_PAIRS:
        diffs = []
        for i in range(na):
            diffs.append(a[i] - b)  # chunked
        diffs = np.concatenate(diffs)
        return float(np.median(diffs)), f"exact({total_pairs})"
    rng = np.random.default_rng(42) if rng is None else rng
    k = HL_MAX_PAIRS
    ia = rng.integers(0, na, size=k, endpoint=False)
    ib = rng.integers(0, nb, size=k, endpoint=False)
    diffs = a[ia] - b[ib]
    return float(np.median(diffs)), f"sampled({k}/{total_pairs})"

# --- Cliff's delta from Mann–Whitney U (O(n log n)) ---
def cliffs_delta_from_u(u_stat, n1, n2, ties_correction=True):
    denom = n1 * n2
    if denom == 0: return np.nan
    delta = (2.0 * u_stat) / denom - 1.0
    return float(delta)

# --- Bootstrap with downsampling ---
def bootstrap_ci(after, before, func, B=1000, alpha=0.05, rng_seed=42, max_n=None):
    rng = np.random.default_rng(rng_seed)
    after = np.asarray(after, dtype=float); before = np.asarray(before, dtype=float)
    na, nb = int(len(after)), int(len(before))
    if na == 0 or nb == 0: return (np.nan, np.nan)
    if max_n is not None:
        if na > max_n: after = after[rng.choice(na, int(max_n), replace=False)]; na = int(len(after))
        if nb > max_n: before = before[rng.choice(nb, int(max_n), replace=False)]; nb = int(len(before))
    vals = np.empty(B, dtype=float)
    for b in range(B):
        a_s = after[rng.integers(0, na, na)]
        b_s = before[rng.integers(0, nb, nb)]
        vals[b] = func(a_s, b_s)
    lo, hi = np.percentile(vals, [100*alpha/2, 100*(1-alpha/2)])
    return float(lo), float(hi)

def median_diff(a, b): return float(np.median(a) - np.median(b))
def median_ratio(a, b):
    mb = np.median(b)
    return float(np.median(a) / mb) if mb != 0 else np.nan
def p85_diff(a, b): return float(np.percentile(a, 85) - np.percentile(b, 85))

def month_last_day(y, m):
    if m in (1,3,5,7,8,10,12): return 31
    if m in (4,6,9,11): return 30
    return 29 if ((y % 4 == 0 and y % 100 != 0) or (y % 400 == 0)) else 28

def trim_array(arr, frac=0.02, drop_zeros=False, min_floor=None):
    arr = np.asarray(arr, dtype=float)
    if len(arr) == 0: return arr
    work = arr
    if drop_zeros: work = work[work > 0]
    if min_floor is not None: work = work[work >= float(min_floor)]
    if len(work) == 0: return np.array([])
    lo, hi = np.percentile(work, [100*frac, 100*(1-frac)])
    mask = (arr >= lo) & (arr <= hi)
    if drop_zeros: mask &= (arr > 0)
    if min_floor is not None: mask &= (arr >= float(min_floor))
    return arr[mask]

def trimmed_mean(arr, frac=0.10):
    arr = np.sort(np.asarray(arr, dtype=float)); n = len(arr)
    if n == 0: return np.nan
    k = int(np.floor(frac * n))
    if 2*k >= n: return np.nan
    return float(arr[k:n-k].mean())
def diff_mean(a, b): return float(np.mean(a) - np.mean(b))
def diff_tmean(a, b, frac=0.10): return float(trimmed_mean(a, frac) - trimmed_mean(b, frac))

# =============================================================================
# Core analyzer
# =============================================================================
def analyze(
    df,
    window_months=(5, 8),
    latest_date=None,
    trim=False,
    drop_zero_anomalies=False,
    min_floor=None,
    min_n=5,
    custom_before_start=None,
    custom_before_end=None,
    custom_after_start=None,
    custom_after_end=None
):
    if 'Close' not in df.columns or 'Flow Time' not in df.columns:
        raise ValueError("CSV must contain columns 'Close' and 'Flow Time'.")

    dfx = df.copy()
    dfx['Close'] = parse_close(dfx['Close'])
    dfx = dfx.dropna(subset=['Close', 'Flow Time'])

    dfx['Flow Time'] = pd.to_numeric(dfx['Flow Time'], errors='coerce').astype('float32')
    if 'Project' in dfx.columns:
        try: dfx['Project'] = dfx['Project'].astype('category')
        except: pass

    # Determine if we're using custom dates or YoY seasonal windows
    use_custom_dates = all(x is not None for x in [custom_before_start, custom_before_end, custom_after_start, custom_after_end])
    
    if use_custom_dates:
        # Use custom date ranges
        start_y1 = custom_before_start
        end_y1 = custom_before_end
        start_y2 = custom_after_start
        end_y2 = custom_after_end
        
        # For custom dates, we'll use generic labels
        y1_label = f"{start_y1.strftime('%Y-%m-%d')} to {end_y1.strftime('%Y-%m-%d')}"
        y2_label = f"{start_y2.strftime('%Y-%m-%d')} to {end_y2.strftime('%Y-%m-%d')}"
        y1 = start_y1.year  # For compatibility with existing code
        y2 = start_y2.year  # For compatibility with existing code
        
    else:
        # Use YoY seasonal windows (original logic)
        if latest_date is None:
            latest_date = pd.to_datetime(dfx['Close'].max()).date()

        start_month, end_month = window_months
        end_day = min(latest_date.day, month_last_day(latest_date.year, end_month))
        start_day = 1

        y2 = latest_date.year; y1 = y2 - 1
        start_y1 = dt.date(y1, start_month, start_day); end_y1 = dt.date(y1, end_month, end_day)
        start_y2 = dt.date(y2, start_month, start_day); end_y2 = dt.date(y2, end_month, end_day)
        
        y1_label = f"Year {y1}"
        y2_label = f"Year {y2}"

    b_df = dfx[(dfx['Close'].dt.date >= start_y1) & (dfx['Close'].dt.date <= end_y1)].copy()
    a_df = dfx[(dfx['Close'].dt.date >= start_y2) & (dfx['Close'].dt.date <= end_y2)].copy()

    before = b_df['Flow Time'].astype(float).to_numpy()
    after  = a_df['Flow Time'].astype(float).to_numpy()

    total_rows = len(dfx)
    FAST = total_rows > SAFE_ROW_CAP
    B_boot = BOOT_B_SMALL if FAST else BOOT_B_LARGE
    MAX_N  = BOOT_MAX_N    if FAST else None

    if drop_zero_anomalies:
        before = before[before > 0]; after = after[after > 0]
    if min_floor is not None:
        before = before[before >= float(min_floor)]
        after  = after[after >= float(min_floor)]
    if trim:
        before = trim_array(before, 0.02, drop_zeros=False, min_floor=None)
        after  = trim_array(after, 0.02, drop_zeros=False, min_floor=None)

    d_before = describe(before); d_after = describe(after)
    tpw_before = throughput_per_week(d_before['N'], start_y1, end_y1)
    tpw_after  = throughput_per_week(d_after['N'], start_y2, end_y2)

    do_tests = (d_before['N'] >= min_n and d_after['N'] >= min_n)

    bm_p = np.nan; mwu_p = np.nan; u_stat = np.nan
    if do_tests:
        try:
            u_stat, mwu_p = stats.mannwhitneyu(after, before, alternative='less')
            # Brunner–Munzel is heavier; compute only on moderate sizes
            if max(d_before['N'], d_after['N']) <= 200_000:
                _, bm_p = stats.brunnermunzel(after, before, alternative='less')
        except Exception:
            pass

    # HL & Cliff's δ (safe)
    hl, hl_mode = (np.nan, "no-tests")
    delta = np.nan
    if do_tests:
        hl, hl_mode = hodges_lehmann_safe(after, before)
        if not np.isnan(u_stat):
            delta = cliffs_delta_from_u(u_stat, d_after['N'], d_before['N'], ties_correction=DELTA_FROM_U_TIES)

    # Bootstraps (safe caps)
    mdlo=mdhi=mrlo=mrhi=p85lo=p85hi=tmean_lo=tmean_hi=mean_lo=mean_hi=np.nan
    if do_tests:
        mdlo, mdhi = bootstrap_ci(after, before, median_diff, B=B_boot, max_n=MAX_N)
        mrlo, mrhi = bootstrap_ci(after, before, median_ratio, B=B_boot, max_n=MAX_N)
        p85lo, p85hi = bootstrap_ci(after, before, p85_diff,    B=B_boot, max_n=MAX_N)
        tmean_lo, tmean_hi = bootstrap_ci(after, before, lambda a,b: diff_tmean(a,b,0.10),
                                          B=B_boot, max_n=MAX_N)
        mean_lo, mean_hi = bootstrap_ci(after, before, diff_mean, B=B_boot, max_n=MAX_N)

    tmean_before = trimmed_mean(before, 0.10)
    tmean_after  = trimmed_mean(after, 0.10)
    d_tmean = tmean_after - tmean_before

    verdict = "⚠️ Not enough data"
    if do_tests and not np.isnan(mwu_p):
        if mwu_p < 0.05 and np.median(after) < np.median(before):
            verdict = "✅ Statistically significant improvement"
        elif mwu_p < 0.05 and np.median(after) >= np.median(before):
            verdict = "❌ Statistically significant slowdown"
        else:
            verdict = "➖ No statistically significant change"

    results = dict(
        window=dict(
            year1=y1, year2=y2,
            start_y1=str(start_y1), end_y1=str(end_y1),
            start_y2=str(start_y2), end_y2=str(end_y2),
            y1_label=y1_label, y2_label=y2_label,
            use_custom_dates=use_custom_dates
        ),
        descriptives=dict(before=d_before, after=d_after),
        throughput=dict(before=tpw_before, after=tpw_after),
        tests=dict(bm_p=bm_p, mwu_p=mwu_p, hl=hl, cliffs_delta=delta, hl_mode=hl_mode),
        effects=dict(
            d_median=float(np.median(after) - np.median(before)) if d_before['N'] and d_after['N'] else np.nan,
            d_median_ci=(mdlo, mdhi),
            ratio_median=(float(np.median(after)/np.median(before)) if d_before['N'] and d_after['N'] and d_before['Median'] != 0 else np.nan),
            ratio_median_ci=(mrlo, mrhi),
            d_p85=(float(np.percentile(after,85) - np.percentile(before,85)) if d_before['N'] and d_after['N'] else np.nan),
            d_p85_ci=(p85lo, p85hi),
            tmean_before=tmean_before,
            tmean_after=tmean_after,
            d_tmean=d_tmean,
            d_tmean_ci=(tmean_lo, tmean_hi),
            d_mean_ci=(mean_lo, mean_hi),
        ),
        verdict=verdict,
        cohorts=dict(before=b_df, after=a_df),
        trim=trim,
        drop_zero_anomalies=drop_zero_anomalies,
        min_floor=min_floor,
        fast_mode=FAST,
        do_tests=do_tests,
        debug=dict(
            n_before=d_before['N'], n_after=d_after['N'],
            total_rows=total_rows, pairs_est=int(d_before['N']*d_after['N']),
            hl_mode=hl_mode, B_boot=B_boot, MAX_N=MAX_N
        )
    )
    return results

# =============================================================================
# Plotting (with caps)
# =============================================================================
def _cap_for_plot(arr, max_n=PLOT_N_MAX):
    arr = np.asarray(arr, dtype=float)
    n = len(arr)
    if n <= max_n:
        x = np.sort(arr); y = np.arange(1, n+1)/n
        return x, y
    idx = np.linspace(0, n-1, int(max_n)).astype(int)
    xs = np.sort(arr)[idx]
    ys = (idx + 1) / n
    return xs, ys

def ecdf_plot(before, after, title="ECDF: Flow Time (Seasonally Matched YoY)"):
    before_color = BRAND["steel"]    # "Before" = Steel Blue (primary color)
    after_color  = BRAND["red"]      # "After"  = Planview Red (primary color)

    fig = plt.figure()
    # ECDF lines
    if len(before) > 0:
        xb = np.sort(before)
        nb = int(len(before))
        yb = np.arange(1, nb + 1) / float(nb)
        plt.step(xb, yb, where="post", label="Before Period", linewidth=2.0, color=before_color)
    if len(after) > 0:
        xa = np.sort(after)
        na = int(len(after))
        ya = np.arange(1, na + 1) / float(na)
        plt.step(xa, ya, where="post", label="After Period", linewidth=2.0, color=after_color)



    plt.xlabel("Flow Time (days)")
    plt.ylabel("Cumulative proportion")
    plt.title(title)
    plt.legend()
    return fig

    fig, ax = plt.subplots()

    # Year1 (Before)
    if len(before):
        x, y = _cap_for_plot(before)
        ln1, = ax.step(x, y, where="post", label=f"Year1 (n={len(before)})")
        c1 = ln1.get_color()
        ax.axvline(np.median(before),     color=c1, linestyle="--", linewidth=1, label="Year1 median")
        ax.axvline(np.percentile(before, 85), color=c1, linestyle=":",  linewidth=1, label="Year1 P85")

    # Year2 (After)
    if len(after):
        x, y = _cap_for_plot(after)
        ln2, = ax.step(x, y, where="post", label=f"Year2 (n={len(after)})")
        c2 = ln2.get_color()
        ax.axvline(np.median(after),      color=c2, linestyle="--", linewidth=1, label="Year2 median")
        ax.axvline(np.percentile(after, 85), color=c2, linestyle=":",  linewidth=1, label="Year2 P85")

    ax.set_xlabel("Flow Time (days)")
    ax.set_ylabel("Cumulative proportion")
    ax.set_title("ECDF: Flow Time (Seasonally Matched YoY)")
    ax.legend(loc="best")
    return fig


def shift_plot(before, after, B=3000):
    q = np.arange(0.1, 1.0, 0.1)
    fig = plt.figure()
    if len(before)==0 or len(after)==0:
        plt.text(0.5, 0.5, "Insufficient data for shift plot", ha="center", color=BRAND["flash_red"])
        return fig

    point = [np.percentile(after, qi*100) - np.percentile(before, qi*100) for qi in q]
    rng = np.random.default_rng(42)
    boot = np.zeros((B, len(q)))
    for b in range(B):
        a_s = after[rng.integers(0, len(after), len(after))]
        b_s = before[rng.integers(0, len(before), len(before))]
        for i, qi in enumerate(q):
            boot[b, i] = np.percentile(a_s, qi*100) - np.percentile(b_s, qi*100)
    lo = np.percentile(boot, 2.5, axis=0)
    hi = np.percentile(boot, 97.5, axis=0)

    plt.plot(q, point, marker="o", linewidth=2.0, color="#023779", label="After − Before")
    plt.fill_between(q, lo, hi, alpha=0.15, color=BRAND["turquoise"])
    plt.axhline(0, linestyle="--", linewidth=1.2, color=BRAND["steel"])
    
    # Set x-axis labels - show all 9 data points with clean category labels
    plt.xticks(q, [f"P{int(qi*100)}" for qi in q], rotation=0, ha='center')
    plt.xlabel("Performance Category")
    plt.ylabel("After − Before (days)")
    plt.title("Shift Function (Performance Category Differences)")
    plt.legend()
    
    # Add category labels below the x-axis
    ax = plt.gca()
    ax.text(0.25, -0.15, "Fast", transform=ax.transAxes, ha='center', va='top', fontsize=12, weight='bold')
    ax.text(0.5, -0.15, "Typical", transform=ax.transAxes, ha='center', va='top', fontsize=12, weight='bold')
    ax.text(0.75, -0.15, "Problem", transform=ax.transAxes, ha='center', va='top', fontsize=12, weight='bold')
    
    # Add subtle grid lines to help read values
    plt.grid(True, alpha=0.3)
    
    # Adjust layout to prevent label cutoff
    plt.tight_layout()
    return fig

def weekly_feature_size_trend(df, title="Weekly Feature Size Trend (Median + P75)", before_df=None, after_df=None):
    """
    Create a weekly trend chart showing median and P75 of Child Count over time.
    Shows before period on left, change point in middle, after period on right.
    
    Args:
        df: DataFrame with 'Child Count' and 'Close' columns (used if before_df/after_df not provided)
        title: Chart title
        before_df: DataFrame for before period (optional)
        after_df: DataFrame for after period (optional)
        
    Returns:
        matplotlib figure
    """
    if len(df) == 0 or 'Child Count' not in df.columns:
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.text(0.5, 0.5, "Insufficient data for feature size trend", ha="center", color=BRAND["flash_red"])
        return fig
    
    # Use provided before/after data or fall back to full dataset
    if before_df is not None and after_df is not None:
        before_data = before_df.copy()
        after_data = after_df.copy()
    else:
        before_data = df.copy()
        after_data = df.copy()
    
    def process_period_data(period_df, period_name):
        """Process data for a specific period"""
        if len(period_df) == 0 or 'Child Count' not in period_df.columns:
            return pd.DataFrame()
        
        # Ensure Close column is datetime
        period_df = period_df.copy()
        period_df['Close'] = pd.to_datetime(period_df['Close'])
        
        # Sort by Close date to ensure chronological order
        period_df = period_df.sort_values('Close')
        
        # Create week groups (Monday to Sunday)
        period_df['week'] = period_df['Close'].dt.to_period('W')
        
        # Group by week and calculate statistics
        weekly_stats = period_df.groupby('week').agg({
            'Child Count': ['median', 'quantile']
        }).round(2)
        
        # Flatten column names
        weekly_stats.columns = ['median', 'quantile']
        
        # Calculate P75 (75th percentile)
        weekly_stats['p75'] = period_df.groupby('week')['Child Count'].quantile(0.75)
        
        # Reset index to get week as column
        weekly_stats = weekly_stats.reset_index()
        
        # Convert week periods to datetime for plotting
        weekly_stats['week_start'] = weekly_stats['week'].dt.start_time
        
        return weekly_stats
    
    # Process both periods
    before_stats = process_period_data(before_data, "before")
    after_stats = process_period_data(after_data, "after")
    
    # Create the plot
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Plot before period (left side)
    if len(before_stats) > 0:
        ax.plot(before_stats['week_start'], before_stats['median'], 
                marker='o', linewidth=2, color=BRAND["steel"], 
                label='Before Period (Median)', markersize=4)
        
        # Plot P75 band for before period
        ax.fill_between(before_stats['week_start'], 
                        before_stats['median'], 
                        before_stats['p75'], 
                        alpha=0.2, color=BRAND["steel"], 
                        label='Before Period (P75 band)')
    
    # Plot after period (right side)
    if len(after_stats) > 0:
        ax.plot(after_stats['week_start'], after_stats['median'], 
                marker='o', linewidth=2, color=BRAND["gold"], 
                label='After Period (Median)', markersize=4)
        
        # Plot P75 band for after period
        ax.fill_between(after_stats['week_start'], 
                        after_stats['median'], 
                        after_stats['p75'], 
                        alpha=0.2, color=BRAND["gold"], 
                        label='After Period (P75 band)')
    
    # Add change point line in the middle
    if len(before_stats) > 0 and len(after_stats) > 0:
        # Find the midpoint between the last before week and first after week
        last_before = before_stats['week_start'].max()
        first_after = after_stats['week_start'].min()
        change_point = last_before + (first_after - last_before) / 2
        
        ax.axvline(change_point, color=BRAND["flash_red"], 
                  linestyle='--', linewidth=3, label='Change Point')
    elif len(before_stats) > 0:
        # If only before data, put change point at the end
        change_point = before_stats['week_start'].max()
        ax.axvline(change_point, color=BRAND["flash_red"], 
                  linestyle='--', linewidth=3, label='Change Point')
    elif len(after_stats) > 0:
        # If only after data, put change point at the beginning
        change_point = after_stats['week_start'].min()
        ax.axvline(change_point, color=BRAND["flash_red"], 
                  linestyle='--', linewidth=3, label='Change Point')
    
    # Formatting
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel('Week', fontsize=12)
    ax.set_ylabel('# child stories', fontsize=12)
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    
    # Format x-axis dates
    ax.tick_params(axis='x', rotation=45)
    
    # Adjust layout
    plt.tight_layout()
    
    return fig



    q = np.arange(0.1, 1.0, 0.1)
    if len(before) == 0 or len(after) == 0:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "Insufficient data for shift plot", ha="center")
        ax.axis("off")
        return fig

    # Cap arrays to keep bootstrapping stable on very large inputs
    b = np.asarray(before, dtype=float)
    a = np.asarray(after, dtype=float)
    if len(b) > SHIFT_MAX_N:
        b = np.sort(b)[np.linspace(0, len(b) - 1, int(SHIFT_MAX_N)).astype(int)]
    if len(a) > SHIFT_MAX_N:
        a = np.sort(a)[np.linspace(0, len(a) - 1, int(SHIFT_MAX_N)).astype(int)]

    point = [np.percentile(a, qi * 100) - np.percentile(b, qi * 100) for qi in q]
    rng = np.random.default_rng(42)
    na, nb = int(len(a)), int(len(b))
    boot = np.zeros((B, len(q)), dtype=float)
    for bb in range(B):
        a_s = a[rng.integers(0, na, na)]
        b_s = b[rng.integers(0, nb, nb)]
        for i, qi in enumerate(q):
            boot[bb, i] = np.percentile(a_s, qi * 100) - np.percentile(b_s, qi * 100)

    lo = np.percentile(boot, 2.5, axis=0)
    hi = np.percentile(boot, 97.5, axis=0)

    fig, ax = plt.subplots()
    ax.plot(q, point, marker="o", label="Δ (After − Before)")
    ax.fill_between(q, lo, hi, alpha=0.2, label="95% CI")
    ax.axhline(0, linestyle="--", linewidth=1)
    ax.set_xlabel("Quantile")
    ax.set_ylabel("After − Before (days)")
    ax.set_title("Shift Function (Percentile Differences)")
    ax.legend(loc="best")
    return fig

# =============================================================================
# PDF
# =============================================================================
import math



def _fmt(x, digits=2):
    """Safe numeric formatter → '—' for None/NaN."""
    try:
        if x is None:
            return "—"
        if isinstance(x, float) and math.isnan(x):
            return "—"
        return f"{x:.{digits}f}"
    except Exception:
        return str(x)

def build_pdf(results, brand=None, filename=None):
    """
    Enhanced Executive Summary PDF:
      • shows the comparison period
      • embeds ECDF and Shift charts side-by-side
      • adds a plain-English explanation with key takeaways
    Uses only `results` (no need to pass df).
    """
    import io as _io
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib import colors
    from reportlab.lib.units import inch

    # ---------- helpers ----------
    def _fmt(x, nd=1):
        try:
            if pd.isna(x): return "—"
            return f"{x:.{nd}f}"
        except Exception:
            return "—"

    def _png_fig(fig):
        buf = _io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        return buf

    # ---------- prep content ----------
    w       = results['window']
    d_b     = results['descriptives']['before']; d_a = results['descriptives']['after']
    tpw_b   = results['throughput']['before'];   tpw_a = results['throughput']['after']
    eff     = results['effects'];                tests = results['tests']

    dm      = eff.get('d_median', np.nan)   # After - Before (negative = faster)
    dp85    = eff.get('d_p85',    np.nan)
    pval    = tests.get('mwu_p',  np.nan)
    do_tests= results.get('do_tests', False)

    # Pattern heuristic (same idea as app)
    small = max(0.10, 0.05 * (d_b['Median'] if not pd.isna(d_b['Median']) else 0))
    if not pd.isna(dm) and not pd.isna(dp85):
        if (dm < -small and dp85 < -small) or (dm > small and dp85 > small):
            pattern = "Broad shift across most work."
        elif abs(dm) <= small and abs(dp85) > small:
            pattern = "Change mainly in the slow end (tail)."
        elif (dm < -small and dp85 > small) or (dm > small and dp85 < -small):
            pattern = "Mixed picture (some faster, some slower)."
        else:
            pattern = "No clear pattern (small changes)."
    else:
        pattern = "Insufficient data to determine pattern."

    # Confidence level
    conf = "95% confidence" if do_tests else "descriptive only"

    # ---------- build PDF ----------
    buf = _io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter, leftMargin=40, rightMargin=40, topMargin=44, bottomMargin=44)

    styles = getSampleStyleSheet()
    styles["Heading1"].textColor = colors.HexColor(BRAND["red"])  # Planview Red
    styles["Heading2"].textColor = colors.HexColor(BRAND["red"])  # Planview Red
    styles.add(ParagraphStyle("Small", fontSize=9, leading=11, textColor=colors.HexColor(BRAND["gray_700"])))
    styles.add(ParagraphStyle("Meta", fontSize=8, leading=10, textColor=colors.HexColor(BRAND["gray_700"])))

    story = []

    # Title
    title = "Executive Summary: Flow Time (Custom Periods)" if w.get('use_custom_dates', False) else "Executive Summary: Flow Time (Seasonally Matched YoY)"
    story.append(Paragraph(title, styles["Heading1"]))
    story.append(Paragraph(dt.datetime.now().strftime("%b %d, %Y %I:%M %p"), styles["Meta"]))
    story.append(Spacer(1, 10))

    # Period
    if w.get('use_custom_dates', False):
        story.append(Paragraph(f"<b>Period:</b> {w['y1_label']} vs {w['y2_label']}", styles["Normal"]))
    else:
        p1 = f"{w['start_y1']} → {w['end_y1']}"
        p2 = f"{w['start_y2']} → {w['end_y2']}"
        story.append(Paragraph(f"<b>Period:</b> {p1} vs {p2}", styles["Normal"]))
    story.append(Spacer(1, 8))

    # Key metrics table
    before_label = w.get('y1_label', f"Year {w['year1']} (Before)")
    after_label = w.get('y2_label', f"Year {w['year2']} (After)")
    data = [
        ["", before_label, after_label, "Change"],
        ["Median (days)", _fmt(d_b['Median']), _fmt(d_a['Median']), _fmt(dm)],
        ["P85 (days)", _fmt(d_b['P85']), _fmt(d_a['P85']), _fmt(dp85)],
        ["Throughput/week", _fmt(tpw_b), _fmt(tpw_a), _fmt(tpw_a - tpw_b)],
    ]
    tbl = Table(data, hAlign="LEFT", colWidths=[150, 120, 120, 100])
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor(BRAND["red"])),  # Planview Red header
        ("TEXTCOLOR", (0,0), (-1,0), colors.white),
        ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"),
        ("ALIGN", (1,1), (-1,-1), "CENTER"),
        ("INNERGRID", (0,0), (-1,-1), 0.25, colors.HexColor(BRAND["gray_400"])),
        ("BOX", (0,0), (-1,-1), 0.25, colors.HexColor(BRAND["gray_400"])),
        ("BOTTOMPADDING", (0,0), (-1,0), 8),
        ("TOPPADDING", (0,0), (-1,0), 6),
    ]))
    story.append(tbl)
    story.append(Spacer(1, 12))

    # Statistical details
    if do_tests:
        story.append(Paragraph(f"Brunner–Munzel p: {_fmt(pval,4)} | Mann–Whitney p: {_fmt(tests.get('mwu_p'),4)}", styles["Small"]))
        story.append(Paragraph(f"Hodges–Lehmann Δ: {_fmt(tests.get('hl'))} | Cliff's δ: {_fmt(tests.get('cliffs_delta'),3)}", styles["Small"]))
        story.append(Spacer(1, 8))

    # Generate and embed charts
    try:
        # Get the data arrays from results
        before_data = results.get('cohorts', {}).get('before', {}).get('Flow Time', [])
        after_data = results.get('cohorts', {}).get('after', {}).get('Flow Time', [])
        
        if len(before_data) > 0 and len(after_data) > 0:
            # Convert to numpy arrays and apply same filtering as in the main app
            b = np.asarray(before_data, dtype=float)
            a = np.asarray(after_data, dtype=float)
            
            # Apply same filtering rules
            if results.get('drop_zero_anomalies'):
                b = b[b > 0]
                a = a[a > 0]
            if results.get('min_floor') is not None:
                b = b[b >= float(results['min_floor'])]
                a = a[a >= float(results['min_floor'])]
            if results.get('trim'):
                b = trim_array(b, 0.02, drop_zeros=False, min_floor=None)
                a = trim_array(a, 0.02, drop_zeros=False, min_floor=None)
            
            # Generate ECDF plot
            fig1 = ecdf_plot(b, a)
            ecdf_buf = _png_fig(fig1)
            ecdf_img = RLImage(ecdf_buf, width=3*inch, height=2.5*inch)
            
            # Generate Shift plot
            B_shift = 200 if (len(b)+len(a) > SAFE_ROW_CAP or not do_tests) else 400
            fig2 = shift_plot(b, a, B=B_shift)
            shift_buf = _png_fig(fig2)
            shift_img = RLImage(shift_buf, width=3*inch, height=2.5*inch)
            
            # Generate X-bar and R chart
            # Get dates for weekly grouping
            b_dates = results.get('cohorts', {}).get('before', {}).get('Close', pd.Series()).dt.date.values if 'Close' in results.get('cohorts', {}).get('before', {}).columns else None
            a_dates = results.get('cohorts', {}).get('after', {}).get('Close', pd.Series()).dt.date.values if 'Close' in results.get('cohorts', {}).get('after', {}).columns else None
            fig3 = xbar_r_chart(b, a, b_dates, a_dates)
            xbar_r_buf = _png_fig(fig3)
            xbar_r_img = RLImage(xbar_r_buf, width=3*inch, height=2.5*inch)
            
            # Add charts to PDF
            story.append(Paragraph("Charts", styles["Heading2"]))
            story.append(Spacer(1, 6))
            
            # Create a table to hold all three charts side by side
            chart_table = Table([[ecdf_img, shift_img, xbar_r_img]], colWidths=[3*inch, 3*inch, 3*inch])
            chart_table.setStyle(TableStyle([
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]))
            story.append(chart_table)
            story.append(Spacer(1, 12))
            
    except Exception as e:
        # If chart generation fails, just continue without charts
        story.append(Paragraph(f"Note: Charts could not be generated ({str(e)})", styles["Small"]))
        story.append(Spacer(1, 8))

    # Verdict
    verdict = results.get('verdict', '—')
    v_lower = verdict.lower()
    if "improvement" in v_lower:
        vcolor = colors.HexColor("#09AA61")  # Keep the original green for improvement
    elif "slowdown" in v_lower:
        vcolor = colors.HexColor(BRAND["flash_red"])  # Flash Red for slowdown
    else:
        vcolor = colors.HexColor(BRAND["steel"])  # Steel Blue for neutral
    story.append(Paragraph(f"<font color='{vcolor}'>Verdict: <b>{verdict}</b></font>", styles["Heading2"]))
    story.append(Spacer(1, 6))

    # Plain-English bullets
    med_pct = (d_a['Median'] / d_b['Median'] - 1) * 100 if d_b['Median'] > 0 else 0
    bullets = [
        f"<b>Typical items</b> finished <b>{abs(dm):.1f} days {'faster' if dm < 0 else 'slower'}</b> "
        f"({('+' if med_pct>0 else '') + f'{med_pct:.1f}%'} vs last year) — median.",
        f"<b>Slow end (P85)</b> moved by <b>{abs(dp85):.1f} days</b> "
        f"{'faster' if dp85 < 0 else ('slower' if dp85 > 0 else '')} (smaller changes here).",
        f"<b>Throughput</b> changed by <b>{(tpw_a - tpw_b):.2f} items/week</b> (from {tpw_b:.2f} → {tpw_a:.2f}).",
        f"<b>Overall:</b> {verdict.replace('Statistically ', '')} {conf}",
        f"<b>Pattern:</b> {pattern}",
    ]
    for bullet in bullets:
        story.append(Paragraph(f"• {bullet}", styles["Normal"]))
    story.append(Spacer(1, 8))

    # Footer
    story.append(Paragraph(
        "Definitions: Flow time = Start→Finish per feature. Statistics shown are robust to skew (median, P85). "
        "One-sided tests evaluate whether the current year is faster than prior year for the same seasonal window.",
        styles["Meta"]
    ))

    doc.build(story)
    buf.seek(0)
    return buf








    # ---------- prep content ----------
    w       = results['window']
    d_b     = results['descriptives']['before']; d_a = results['descriptives']['after']
    tpw_b   = results['throughput']['before'];   tpw_a = results['throughput']['after']
    eff     = results['effects'];                tests = results['tests']

    dm      = eff.get('d_median', np.nan)   # After - Before (negative = faster)
    dp85    = eff.get('d_p85',    np.nan)
    pval    = tests.get('mwu_p',  np.nan)
    do_tests= results.get('do_tests', False)

    # Pattern heuristic (same idea as app)
    small = max(0.10, 0.05 * (d_b['Median'] if not pd.isna(d_b['Median']) else 0))
    if not pd.isna(dm) and not pd.isna(dp85):
        if (dm < -small and dp85 < -small) or (dm > small and dp85 > small):
            pattern = "Broad shift across most work."
        elif abs(dm) <= small and abs(dp85) > small:
            pattern = "Change mainly in the slow end (tail)."
        elif (dm < -small and dp85 > small) or (dm > small and dp85 < -small):
            pattern = "Mixed picture (some faster, some slower)."
        else:
            pattern = "Only small movements."
    else:
        pattern = "Not enough data in one of the years."

    # Build arrays exactly like the on-screen charts
    b = results['cohorts']['before']['Flow Time'].astype(float).values
    a = results['cohorts']['after' ]['Flow Time'].astype(float).values
    if results['drop_zero_anomalies']:
        b = b[b > 0]; a = a[a > 0]
    if results['min_floor'] is not None:
        b = b[b >= float(results['min_floor'])]; a = a[a >= float(results['min_floor'])]
    if results['trim']:
        b = trim_array(b, 0.02, drop_zeros=False, min_floor=None)
        a = trim_array(a, 0.02, drop_zeros=False, min_floor=None)

    # Make figures -> PNG buffers
    fig1 = ecdf_plot(b, a)
    B_shift = 200 if (len(b)+len(a) > SAFE_ROW_CAP or not results.get("do_tests")) else 400
    fig2 = shift_plot(b, a, B=B_shift)
    png1 = _png_fig(fig1)
    png2 = _png_fig(fig2)

    # ---------- compose PDF ----------
    buf = _io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter, topMargin=36, bottomMargin=36, leftMargin=40, rightMargin=40)
    styles = getSampleStyleSheet()
    story = []

    # Title & period
    story.append(Paragraph("Executive Summary: Flow Time (Seasonally Matched YoY)", styles['Heading1']))
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        f"Comparing the same seasonal window year-over-year.", styles['Normal']))
    story.append(Paragraph(
        f"Year {w['year1']}: {w['start_y1']} &rarr; {w['end_y1']}<br/>"
        f"Year {w['year2']}: {w['start_y2']} &rarr; {w['end_y2']}",
        styles['Normal']
    ))
    story.append(Spacer(1, 12))

    # Charts side-by-side
    img_w = 3.7 * inch
    img_h = 2.6 * inch
    tbl_imgs = Table(
        [[RLImage(png1, width=img_w, height=img_h), RLImage(png2, width=img_w, height=img_h)]],
        colWidths=[img_w, img_w]
    )
    tbl_imgs.setStyle(TableStyle([("VALIGN", (0,0), (-1,-1), "TOP")]))
    story.append(tbl_imgs)
    story.append(Spacer(1, 12))

    # Friendly bullets
    verdict_txt = results['verdict'].replace("Statistically ", "")
    if do_tests and not pd.isna(pval):
        conf = "We’re confident this is a real change (p < 0.05)." if pval < 0.05 else "This change isn’t statistically clear (p ≥ 0.05)."
    else:
        conf = "Not enough data to run significance tests."

    bullets = [
        f"<b>Typical items:</b> {('faster' if dm < 0 else 'slower') if not pd.isna(dm) and dm != 0 else 'no change'} by <b>{_fmt(abs(dm))}</b> (median).",
        f"<b>Slow end (P85):</b> {('faster' if dp85 < 0 else 'slower') if not pd.isna(dp85) and dp85 != 0 else 'no change'} by <b>{_fmt(abs(dp85))}</b>.",
        f"<b>Throughput:</b> {_fmt(tpw_a - tpw_b, 2)} items/week (from {_fmt(tpw_b, 2)} → {_fmt(tpw_a, 2)}).",
        f"<b>Overall:</b> {verdict_txt} {conf}",
        f"<b>Pattern:</b> {pattern}",
    ]
    story.append(Paragraph("What to know at a glance", styles['Heading2']))
    for btxt in bullets:
        story.append(Paragraph(f"&bull; {btxt}", styles['Normal']))
    story.append(Spacer(1, 10))

    # Compact table (same as before, kept for quick reference)
    eff_tbl = [
        ["", f"{w['year1']} (Before)", f"{w['year2']} (After)", "Change"],
        ["Median (days)", _fmt(d_b['Median']), _fmt(d_a['Median']), _fmt(eff['d_median'])],
        ["P85 (days)",    _fmt(d_b['P85']),    _fmt(d_a['P85']),    _fmt(eff['d_p85'])],
        ["Throughput/week", _fmt(tpw_b, 2), _fmt(tpw_a, 2), _fmt(tpw_a - tpw_b, 2)],
        ["Trimmed mean (10%)", _fmt(eff['tmean_before']), _fmt(eff['tmean_after']), _fmt(eff['d_tmean'])],
    ]
    tbl = Table(eff_tbl, hAlign="LEFT")
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.lightgrey),
        ("FONTNAME",   (0,0), (-1,0), "Helvetica-Bold"),
        ("INNERGRID",  (0,0), (-1,-1), 0.25, colors.black),
        ("BOX",        (0,0), (-1,-1), 0.25, colors.black),
    ]))
    story.append(tbl)
    story.append(Spacer(1, 8))

    # Notes
    notes = []
    if results.get('fast_mode'): notes.append("FAST mode on large data (charts & intervals capped).")
    if results.get('trim'): notes.append("Outliers trimmed (2% each side).")
    if results.get('drop_zero_anomalies'): notes.append("0-day durations removed as anomalies.")
    if results.get('min_floor') is not None: notes.append(f"Durations under {results['min_floor']} day(s) removed.")
    if notes:
        story.append(Spacer(1, 4))
        story.append(Paragraph("Notes: " + " ".join(notes), styles['Italic']))

    # Build
    doc.build(story)
    buf.seek(0)
    return buf

# =============================================================================
# Per-project + Filter + Renderer
# =============================================================================
def analyze_per_project(
    b_df: pd.DataFrame,
    a_df: pd.DataFrame,
    trim: bool = False,
    drop_zero_anomalies: bool = False,
    min_floor: float | None = None,
    min_n: int = 5,
) -> pd.DataFrame:
    """Per-project summary with MWU (one-sided: After < Before), large-safe."""
    if 'Project' not in b_df.columns and 'Project' not in a_df.columns:
        return pd.DataFrame(columns=[
            "Project","N_before","N_after","Median_before","Median_after","ΔMedian","MWU_p_one_sided","Verdict"
        ])
    if 'Project' not in b_df.columns:
        b_df = b_df.assign(Project=pd.Categorical([]))
    if 'Project' not in a_df.columns:
        a_df = a_df.assign(Project=pd.Categorical([]))

    rows = []
    projects = sorted(
        set(b_df['Project'].dropna().unique()).union(
            set(a_df['Project'].dropna().unique())
        )
    )

    for proj in projects:
        b = b_df.loc[b_df['Project'] == proj, 'Flow Time'].astype(float).to_numpy()
        a = a_df.loc[a_df['Project'] == proj, 'Flow Time'].astype(float).to_numpy()

        if drop_zero_anomalies:
            b = b[b > 0]; a = a[a > 0]
        if min_floor is not None:
            b = b[b >= float(min_floor)]
            a = a[a >= float(min_floor)]
        if trim:
            b = trim_array(b, 0.02, drop_zeros=False, min_floor=None)
            a = trim_array(a, 0.02, drop_zeros=False, min_floor=None)

        nb, na = len(b), len(a)
        med_b = float(np.median(b)) if nb else np.nan
        med_a = float(np.median(a)) if na else np.nan
        dm = (med_a - med_b) if (nb and na) else np.nan

        if nb >= min_n and na >= min_n:
            try:
                _, p = stats.mannwhitneyu(a, b, alternative='less')
            except Exception:
                p = np.nan

            if not np.isnan(p) and p < 0.05 and med_a < med_b:
                verdict = "✅ Improvement"
            elif not np.isnan(p) and p < 0.05 and med_a >= med_b:
                verdict = "❌ Slowdown"
            elif not np.isnan(p):
                verdict = "➖ No sig. change"
            else:
                verdict = "⚠️ Test error"
        else:
            p = np.nan
            verdict = "⚠️ Low N"

        rows.append(dict(
            Project=proj,
            N_before=nb,
            N_after=na,
            Median_before=med_b,
            Median_after=med_a,
            ΔMedian=dm,
            MWU_p_one_sided=p,
            Verdict=verdict
        ))

    return pd.DataFrame(rows)

def filter_df(df: pd.DataFrame, include_cols: list[str] | None = None, key_prefix: str = "flt"):
    """Interactive filter UI for any DataFrame (search + per-column)."""
    if df.empty:
        return df

    work = df.copy()
    cols = include_cols or list(work.columns)

    with st.expander("Filter table", expanded=True):
        q = st.text_input("Search (case-insensitive, anywhere)", key=f"{key_prefix}_q").strip()
        if q:
            mask = work[cols].astype(str).apply(lambda s: s.str.contains(q, case=False, na=False))
            work = work[mask.any(axis=1)]

        for c in cols:
            s = work[c]
            dtype = s.dtype

            if dtype == "category" or dtype == object:
                opts = sorted([o for o in s.dropna().unique().tolist()])
                default = opts[:25] if len(opts) <= 25 else []
                sel = st.multiselect(f"{c}", opts, default=default, key=f"{key_prefix}_{c}")
                if sel:
                    work = work[work[c].isin(sel)]

            elif np.issubdtype(dtype, np.number):
                # Handle case where all values might be NaN
                valid_values = s.dropna()
                if len(valid_values) == 0:
                    st.info(f"No valid numeric values in {c}")
                    continue
                lo = float(valid_values.min()); hi = float(valid_values.max())
                r = st.slider(f"{c} range", min_value=lo, max_value=hi, value=(lo, hi), key=f"{key_prefix}_{c}")
                work = work[s.between(r[0], r[1])]

            elif np.issubdtype(dtype, np.datetime64):
                # Handle case where all values might be NaT
                valid_dates = s.dropna()
                if len(valid_dates) == 0:
                    st.info(f"No valid date values in {c}")
                    continue
                smin = pd.to_datetime(valid_dates.min()); smax = pd.to_datetime(valid_dates.max())
                d1, d2 = st.date_input(f"{c} between", value=(smin.date(), smax.date()), key=f"{key_prefix}_{c}")
                work = work[(pd.to_datetime(work[c]).dt.date >= d1) & (pd.to_datetime(work[c]).dt.date <= d2)]

    return work

def render_stratified_section(
    df: pd.DataFrame,
    results: dict,
    min_n: int,
    default_open: bool = False,
    key_prefix: str = "perproj"
) -> None:
    """
    Renders the 'Stratified by Project' table with interactive filters and CSV download.
    Depends on: analyze_per_project(...), filter_df(...), streamlit as st, pandas as pd.
    """
    show = st.checkbox("Show stratified results table", value=default_open, key=f"{key_prefix}_toggle")
    if not show:
        return

    if 'Project' not in df.columns:
        st.warning("No 'Project' column found in the CSV. Add it to use stratification.")
        return

    st.subheader("Stratified by Project")

    per_proj = analyze_per_project(
        results['cohorts']['before'],
        results['cohorts']['after'],
        trim=results['trim'],
        drop_zero_anomalies=results['drop_zero_anomalies'],
        min_floor=results['min_floor'],
        min_n=min_n
    ).round(3)

    # Filter by minimum N requirement (same as per-project charts)
    per_proj_filtered = per_proj[
        (per_proj["N_before"] >= min_n) & (per_proj["N_after"] >= min_n)
    ]
    
    # Show info about filtering
    if len(per_proj_filtered) < len(per_proj):
        filtered_out = len(per_proj) - len(per_proj_filtered)
        st.info(f"Showing only projects with ≥{min_n} items in both periods. Filtered out {filtered_out} project(s) with insufficient data.")

    filter_cols = [
        "Project", "Verdict", "N_before", "N_after",
        "ΔMedian", "Median_before", "Median_after", "MWU_p_one_sided"
    ]
    filter_cols = [c for c in filter_cols if c in per_proj_filtered.columns]

    filtered = filter_df(per_proj_filtered, include_cols=filter_cols, key_prefix=key_prefix)

    st.dataframe(filtered, use_container_width=True, hide_index=True)
    st.download_button(
        "Download filtered rows (CSV)",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="Flow_Time_YoY_Stratified_Filtered.csv",
        mime="text/csv"
    )
def render_chart_commentary(results: dict) -> None:
    """Explain ECDF, Shift, and X-bar/R plots in plain English using the stats you already computed."""
    d_b   = results["descriptives"]["before"]
    d_a   = results["descriptives"]["after"]
    eff   = results["effects"]
    tests = results["tests"]
    tpw_b = results["throughput"]["before"]
    tpw_a = results["throughput"]["after"]

    def f2(x):
        return "—" if pd.isna(x) else f"{x:.2f}"
    def pct_change(after, before):
        if pd.isna(after) or pd.isna(before) or before == 0:
            return "—"
        return f"{(after/before - 1)*100:.1f}%"

    # Directions (lower flow time is better)
    dm   = eff.get("d_median", np.nan)          # After - Before
    dp85 = eff.get("d_p85", np.nan)
    median_dir = "faster" if (not pd.isna(dm) and dm < 0) else ("slower" if (not pd.isna(dm) and dm > 0) else "no change")
    tail_dir   = "faster" if (not pd.isna(dp85) and dp85 < 0) else ("slower" if (not pd.isna(dp85) and dp85 > 0) else "no change")

    # Significance & effect size
    p_mwu = tests.get("mwu_p", np.nan)
    sig_txt = "statistically significant (p<0.05)" if (not pd.isna(p_mwu) and p_mwu < 0.05) else ("not statistically significant" if not pd.isna(p_mwu) else "tests not run")

    delta = tests.get("cliffs_delta", np.nan)
    # Magnitude bins for |δ| (common conventions)
    mag = "—"
    if not pd.isna(delta):
        a = abs(delta)
        mag = ("negligible" if a < 0.147 else
               "small"       if a < 0.33  else
               "medium"      if a < 0.474 else
               "large")

    # Pattern heuristic for the shift plot
    pattern = ""
    if not pd.isna(dm) and not pd.isna(dp85):
        small = max(0.10, 0.05 * d_b["Median"])  # 5% of baseline or ≥0.10 day
        if (dm < -small and dp85 < -small) or (dm > small and dp85 > small):
            pattern = "Broad, across-the-board shift (curves should be separated)."
        elif abs(dm) <= small and abs(dp85) > small:
            pattern = "Tail-driven change (P85 moved more than the median)."
        elif (dm < -small and dp85 >  small) or (dm > small and dp85 < -small):
            pattern = "Mixed change: different effects at median vs tail (curves likely cross)."

    # Build the commentary
    st.subheader("Chart commentary")
    st.markdown(
        f"""
**Overall:** {results['verdict']}

- **Typical work (median):** {median_dir} by **{f2(abs(dm))} days** ({pct_change(d_a['Median'], d_b['Median'])}) from {f2(d_b['Median'])} → {f2(d_a['Median'])} days; {sig_txt}.
- **Right tail (P85):** {tail_dir} by **{f2(abs(dp85))} days** ({pct_change(d_a['P85'], d_b['P85'])}) from {f2(d_b['P85'])} → {f2(d_a['P85'])} days.
- **Effect size:** Cliff's δ = **{f2(delta)}** ({mag}); HL Δ ≈ **{f2(tests.get('hl', np.nan))}** days.
- **Throughput:** {f2(tpw_a - tpw_b)} per week (from {f2(tpw_b)} → {f2(tpw_a)}).

**Chart interpretations:**
- **ECDF (left):** Shows the full distribution of flow times. Steeper curves = more consistent times.
- **Shift plot (middle):** Shows how each percentile changed. Points below zero = faster at that percentile.
- **X-bar & R charts (right):** Process control view. X-bar shows subgroup means over time; R shows variation within subgroups. Points outside control limits indicate special causes.

{("**Pattern:** " + pattern) if pattern else ""}
{("**Notes:** FAST mode enabled; plots & CIs are capped for stability." if results.get("fast_mode") else "")}
{("**Tests were skipped** due to low N; treat changes as descriptive." if not results.get("do_tests") else "")}
""".strip()
    )
def analyze_per_subdivision(
    b_df: pd.DataFrame,
    a_df: pd.DataFrame,
    trim: bool = False,
    drop_zero_anomalies: bool = False,
    min_floor: float | None = None,
    min_n: int = 5,
) -> pd.DataFrame:
    """Per-subdivision summary with MWU (one-sided: After < Before), large-safe."""
    if 'Subdivision' not in b_df.columns and 'Subdivision' not in a_df.columns:
        return pd.DataFrame(columns=[
            "Subdivision","N_before","N_after","Median_before","Median_after","ΔMedian","MWU_p_one_sided","Verdict"
        ])
    if 'Subdivision' not in b_df.columns:
        b_df = b_df.assign(Subdivision=pd.Categorical([]))
    if 'Subdivision' not in a_df.columns:
        a_df = a_df.assign(Subdivision=pd.Categorical([]))

    rows = []
    subdivisions = sorted(
        set(b_df['Subdivision'].dropna().unique()).union(
            set(a_df['Subdivision'].dropna().unique())
        )
    )

    for subdiv in subdivisions:
        b = b_df.loc[b_df['Subdivision'] == subdiv, 'Flow Time'].astype(float).to_numpy()
        a = a_df.loc[a_df['Subdivision'] == subdiv, 'Flow Time'].astype(float).to_numpy()

        if drop_zero_anomalies:
            b = b[b > 0]; a = a[a > 0]
        if min_floor is not None:
            b = b[b >= float(min_floor)]
            a = a[a >= float(min_floor)]
        if trim:
            b = trim_array(b, 0.02, drop_zeros=False, min_floor=None)
            a = trim_array(a, 0.02, drop_zeros=False, min_floor=None)

        nb, na = len(b), len(a)
        med_b = float(np.median(b)) if nb else np.nan
        med_a = float(np.median(a)) if na else np.nan
        dm = (med_a - med_b) if (nb and na) else np.nan

        if nb >= min_n and na >= min_n:
            try:
                _, p = stats.mannwhitneyu(a, b, alternative='less')
            except Exception:
                p = np.nan

            if not np.isnan(p) and p < 0.05 and med_a < med_b:
                verdict = "✅ Improvement"
            elif not np.isnan(p) and p < 0.05 and med_a >= med_b:
                verdict = "❌ Slowdown"
            elif not np.isnan(p):
                verdict = "➖ No sig. change"
            else:
                verdict = "⚠️ Test error"
        else:
            p = np.nan
            verdict = "⚠️ Low N"

        rows.append(dict(
            Subdivision=subdiv,
            N_before=nb,
            N_after=na,
            Median_before=med_b,
            Median_after=med_a,
            ΔMedian=dm,
            MWU_p_one_sided=p,
            Verdict=verdict
        ))

    return pd.DataFrame(rows)

def render_subdivision_charts_section(
    df: pd.DataFrame,
    results: dict,
    window_months: tuple[int, int],
    min_n: int,
    max_subdivisions: int = 6,
    key_prefix: str = "subdivplots",
    custom_before_start=None,
    custom_before_end=None,
    custom_after_start=None,
    custom_after_end=None,
    show_feature_size_trend: bool = True,
) -> None:
    """
    Show ECDF + Shift plots (and commentary) for selected subdivisions.
    Reuses your existing analyze(), ecdf_plot(), shift_plot(), render_chart_commentary().
    """
    if 'Subdivision' not in df.columns:
        st.info("No 'Subdivision' column in this CSV, so per-subdivision charts are unavailable.")
        return

    st.subheader("Per-subdivision charts")
    with st.expander("Choose which subdivisions to plot", expanded=True):
        # Build a per-subdivision summary once (using same filters as the main run)
        per_subdiv_all = analyze_per_subdivision(
            results['cohorts']['before'],
            results['cohorts']['after'],
            trim=results['trim'],
            drop_zero_anomalies=results['drop_zero_anomalies'],
            min_floor=results['min_floor'],
            min_n=1  # Use 1 to get all subdivisions first, then filter
        ).round(3)

        if per_subdiv_all.empty:
            st.info("No per-subdivision data in the selected window.")
            return

        # Filter by minimum N requirement FIRST (before any other filtering)
        per_subdiv = per_subdiv_all[
            (per_subdiv_all["N_before"] >= min_n) & (per_subdiv_all["N_after"] >= min_n)
        ]
        
        # Show info about filtering
        if len(per_subdiv) < len(per_subdiv_all):
            filtered_out = len(per_subdiv_all) - len(per_subdiv)
            st.info(f"Filtered out {filtered_out} subdivision(s) with insufficient data (need ≥{min_n} items in both periods)")

        if per_subdiv.empty:
            st.warning(f"No subdivisions meet the minimum N requirement of {min_n} items in both periods.")
            return

        # Search box for subdivisions
        search_term = st.text_input(
            "🔍 Search subdivisions (case-insensitive)", 
            placeholder="Type subdivision name to filter...",
            key=f"{key_prefix}_search"
        ).strip()
        
        # Apply search filter
        if search_term:
            search_mask = per_subdiv["Subdivision"].str.contains(search_term, case=False, na=False)
            per_subdiv = per_subdiv[search_mask]
            if per_subdiv.empty:
                st.warning(f"No subdivisions found matching '{search_term}'")
                return

        # UI: pick mode
        mode = st.radio(
            "Selection mode",
            ["Pick manually", "Top-K improvements (by ΔMedian)"],
            key=f"{key_prefix}_mode",
            horizontal=True,
        )

        # Always sort by ΔMedian (most negative = biggest improvement)
        per_subdiv_sorted = per_subdiv.sort_values("ΔMedian", na_position="last")

        # Optional: only verdict "✅ Improvement"
        only_improvements = st.checkbox(
            "Only show subdivisions flagged as improvements",
            value=False,
            key=f"{key_prefix}_onlyimp",
        )
        if only_improvements and "Verdict" in per_subdiv_sorted.columns:
            per_subdiv_sorted = per_subdiv_sorted[per_subdiv_sorted["Verdict"].str.contains("Improvement", na=False)]

        # Show filtered results count
        if search_term:
            st.caption(f"Found {len(per_subdiv_sorted)} subdivision(s) matching '{search_term}'")

        # Choose subdivisions
        if mode == "Pick manually":
            choices = per_subdiv_sorted["Subdivision"].tolist()
            selected = st.multiselect(
                f"Subdivisions (max {max_subdivisions})",
                options=choices,
                default=choices[: min(len(choices), max_subdivisions)],
                key=f"{key_prefix}_pick",
            )[:max_subdivisions]
        else:
            k = st.slider("K (how many to chart)", min_value=1, max_value=max_subdivisions,
                          value=min(3, len(per_subdiv_sorted)), key=f"{key_prefix}_k")
            selected = per_subdiv_sorted["Subdivision"].head(k).tolist()

        if not selected:
            st.info("Select at least one subdivision to plot.")
            return

    # For each chosen subdivision, run a small analyze() on that subset and render plots + commentary
    for subdiv in selected:
        st.markdown("---")
        st.markdown(f"### Subdivision: {subdiv}")

        # Use the same filtered data that was used in the main analysis
        b_df_subdiv = results['cohorts']['before'][results['cohorts']['before']['Subdivision'] == subdiv].copy()
        a_df_subdiv = results['cohorts']['after'][results['cohorts']['after']['Subdivision'] == subdiv].copy()
        
        if b_df_subdiv.empty and a_df_subdiv.empty:
            st.warning("No rows for this subdivision in the selected time window.")
            continue

        # Check if this subdivision meets the minimum N requirement using the actual filtered data
        n_before = len(b_df_subdiv)
        n_after = len(a_df_subdiv)
        
        if n_before < min_n or n_after < min_n:
            st.warning(f"⚠️ Subdivision '{subdiv}' has insufficient data: {n_before} before, {n_after} after (need ≥{min_n} items in both periods). Skipping charts.")
            continue

        # Combine the filtered data for analysis
        df_subdiv = pd.concat([b_df_subdiv, a_df_subdiv], ignore_index=True)

        with st.spinner(f"Analyzing {subdiv}…"):
            res_s = analyze(
                df_subdiv,
                window_months=window_months,
                trim=results['trim'],
                drop_zero_anomalies=results['drop_zero_anomalies'],
                min_floor=results['min_floor'],
                min_n=min_n,
                custom_before_start=custom_before_start,
                custom_before_end=custom_before_end,
                custom_after_start=custom_after_start,
                custom_after_end=custom_after_end,
            )

        # Prepare arrays like in the main view (apply same rule flags)
        b = res_s['cohorts']['before']['Flow Time'].astype(float).values
        a = res_s['cohorts']['after']['Flow Time'].astype(float).values
        if res_s['drop_zero_anomalies']:
            b = b[b > 0]; a = a[a > 0]
        if res_s['min_floor'] is not None:
            b = b[b >= float(res_s['min_floor'])]; a = a[a >= float(res_s['min_floor'])]
        if res_s['trim']:
            b = trim_array(b, 0.02, drop_zeros=False, min_floor=None)
            a = trim_array(a, 0.02, drop_zeros=False, min_floor=None)

        # Display charts in three columns
        col1, col2, col3 = st.columns(3)
        with col1:
            chart_title = "ECDF: Flow Time (Custom Periods)" if res_s['window'].get('use_custom_dates', False) else "ECDF: Flow Time (Seasonally Matched YoY)"
            fig1 = ecdf_plot(b, a, title=chart_title); st.pyplot(fig1, clear_figure=True)
        with col2:
            B_shift = 200 if (len(b)+len(a) > SAFE_ROW_CAP or not res_s.get("do_tests")) else 400
            fig2 = shift_plot(b, a, B=B_shift); st.pyplot(fig2, clear_figure=True)
        with col3:
            # Weekly Feature Size Trend Chart for this subdivision
            if show_feature_size_trend and 'Child Count' in df.columns:
                subdiv_before = res_s['cohorts']['before']
                subdiv_after = res_s['cohorts']['after']
                trend_title = f"Weekly Feature Size Trend - {subdiv} (Median + P75)"
                fig3 = weekly_feature_size_trend(df, title=trend_title, 
                                               before_df=subdiv_before, 
                                               after_df=subdiv_after); st.pyplot(fig3, clear_figure=True)
            elif show_feature_size_trend and 'Child Count' not in df.columns:
                st.info("Child Count column not found")

        # Reuse your interpretation block for the subdivision
        render_chart_commentary(res_s)

def render_project_charts_section(
    df: pd.DataFrame,
    results: dict,
    window_months: tuple[int, int],
    min_n: int,
    max_projects: int = 6,
    key_prefix: str = "projplots",
    custom_before_start=None,
    custom_before_end=None,
    custom_after_start=None,
    custom_after_end=None,
    show_feature_size_trend: bool = True,
) -> None:
    """
    Show ECDF + Shift plots (and commentary) for selected projects.
    Reuses your existing analyze(), ecdf_plot(), shift_plot(), render_chart_commentary().
    """
    if 'Project' not in df.columns:
        st.info("No 'Project' column in this CSV, so per-project charts are unavailable.")
        return

    st.subheader("Per-project charts")
    with st.expander("Choose which projects to plot", expanded=True):
        # Build a per-project summary once (using same filters as the main run)
        per_proj_all = analyze_per_project(
            results['cohorts']['before'],
            results['cohorts']['after'],
            trim=results['trim'],
            drop_zero_anomalies=results['drop_zero_anomalies'],
            min_floor=results['min_floor'],
            min_n=1  # Use 1 to get all projects first, then filter
        ).round(3)

        if per_proj_all.empty:
            st.info("No per-project data in the selected window.")
            return

        # Filter by minimum N requirement FIRST (before any other filtering)
        per_proj = per_proj_all[
            (per_proj_all["N_before"] >= min_n) & (per_proj_all["N_after"] >= min_n)
        ]
        
        # Show info about filtering
        if len(per_proj) < len(per_proj_all):
            filtered_out = len(per_proj_all) - len(per_proj)
            st.info(f"Filtered out {filtered_out} project(s) with insufficient data (need ≥{min_n} items in both periods)")

        if per_proj.empty:
            st.warning(f"No projects meet the minimum N requirement of {min_n} items in both periods.")
            return

        # Search box for projects
        search_term = st.text_input(
            "🔍 Search projects (case-insensitive)", 
            placeholder="Type project name to filter...",
            key=f"{key_prefix}_search"
        ).strip()
        
        # Apply search filter
        if search_term:
            search_mask = per_proj["Project"].str.contains(search_term, case=False, na=False)
            per_proj = per_proj[search_mask]
            if per_proj.empty:
                st.warning(f"No projects found matching '{search_term}'")
                return

        # Checkbox to show only projects with significant improvement in I-MR charts
        show_improved_only = st.checkbox(
            "📈 Show only projects with significant improvement in I-MR charts", 
            value=False,
            key=f"{key_prefix}_improved_only"
        )
        
        if show_improved_only:
            # Analyze each project to check for significant improvement
            improved_projects = []
            for proj in per_proj["Project"].tolist():
                # Get project data from the filtered cohorts
                b_df_proj = results['cohorts']['before'][results['cohorts']['before']['Project'] == proj].copy()
                a_df_proj = results['cohorts']['after'][results['cohorts']['after']['Project'] == proj].copy()
                
                if len(b_df_proj) >= min_n and len(a_df_proj) >= min_n:
                    # Get flow times
                    b_flow_times = b_df_proj['Flow Time'].astype(float).values
                    a_flow_times = a_df_proj['Flow Time'].astype(float).values
                    
                    if len(b_flow_times) >= 2 and len(a_flow_times) >= 2:
                        # Calculate moving ranges
                        b_mr = np.abs(np.diff(b_flow_times))
                        a_mr = np.abs(np.diff(a_flow_times))
                        
                        # Calculate control limits based on before period
                        b_mean = np.mean(b_flow_times)
                        b_mean_mr = np.mean(b_mr) if len(b_mr) > 0 else 0
                        
                        # Check for significant improvement using the same Nelson rules as the I-MR chart
                        if len(a_flow_times) >= 8:
                            # Use the same Nelson rule logic as xbar_r_chart function
                            def check_nelson_rule(values, center_line, above=True):
                                if len(values) < 8:
                                    return False
                                if above:
                                    return np.all(values[-8:] > center_line)
                                else:
                                    return np.all(values[-8:] < center_line)
                            
                            # Check for significant improvement (8 consecutive points below center line)
                            i_shift_down = check_nelson_rule(a_flow_times, b_mean, above=False)
                            
                            # Only include projects that show significant improvement in the I chart
                            if i_shift_down:
                                improved_projects.append(proj)
            
            if improved_projects:
                per_proj = per_proj[per_proj["Project"].isin(improved_projects)]
                st.success(f"Found {len(improved_projects)} project(s) with significant improvement!")
            else:
                st.info("No projects found with significant improvement in I-MR charts.")
                return

        # UI: pick mode
        mode = st.radio(
            "Selection mode",
            ["Pick manually", "Top-K improvements (by ΔMedian)"],
            key=f"{key_prefix}_mode",
            horizontal=True,
        )

        # Always sort by ΔMedian (most negative = biggest improvement)
        per_proj_sorted = per_proj.sort_values("ΔMedian", na_position="last")

        # Optional: only verdict "✅ Improvement"
        only_improvements = st.checkbox(
            "Only show projects flagged as improvements",
            value=False,
            key=f"{key_prefix}_onlyimp",
        )
        if only_improvements and "Verdict" in per_proj_sorted.columns:
            per_proj_sorted = per_proj_sorted[per_proj_sorted["Verdict"].str.contains("Improvement", na=False)]

        # Show filtered results count
        if search_term:
            st.caption(f"Found {len(per_proj_sorted)} project(s) matching '{search_term}'")

        # Choose projects
        if mode == "Pick manually":
            choices = per_proj_sorted["Project"].tolist()
            selected = st.multiselect(
                f"Projects (max {max_projects})",
                options=choices,
                default=choices[: min(len(choices), max_projects)],
                key=f"{key_prefix}_pick",
            )[:max_projects]
        else:
            k = st.slider("K (how many to chart)", min_value=1, max_value=max_projects,
                          value=min(3, len(per_proj_sorted)), key=f"{key_prefix}_k")
            selected = per_proj_sorted["Project"].head(k).tolist()

        if not selected:
            st.info("Select at least one project to plot.")
            return

    # For each chosen project, run a small analyze() on that subset and render plots + commentary
    for proj in selected:
        st.markdown("---")
        st.markdown(f"### Project: {proj}")

        # Use the same filtered data that was used in the main analysis
        # This ensures we're using the exact same cohorts (before/after) as the main analysis
        b_df_proj = results['cohorts']['before'][results['cohorts']['before']['Project'] == proj].copy()
        a_df_proj = results['cohorts']['after'][results['cohorts']['after']['Project'] == proj].copy()
        
        if b_df_proj.empty and a_df_proj.empty:
            st.warning("No rows for this project in the selected time window.")
            continue

        # Check if this project meets the minimum N requirement using the actual filtered data
        n_before = len(b_df_proj)
        n_after = len(a_df_proj)
        
        if n_before < min_n or n_after < min_n:
            st.warning(f"⚠️ Project '{proj}' has insufficient data: {n_before} before, {n_after} after (need ≥{min_n} items in both periods). Skipping charts.")
            continue

        # Combine the filtered data for analysis
        df_proj = pd.concat([b_df_proj, a_df_proj], ignore_index=True)

        with st.spinner(f"Analyzing {proj}…"):
            res_p = analyze(
                df_proj,
                window_months=window_months,
                trim=results['trim'],
                drop_zero_anomalies=results['drop_zero_anomalies'],
                min_floor=results['min_floor'],
                min_n=min_n,
                custom_before_start=custom_before_start,
                custom_before_end=custom_before_end,
                custom_after_start=custom_after_start,
                custom_after_end=custom_after_end,
            )

        # Prepare arrays like in the main view (apply same rule flags)
        b = res_p['cohorts']['before']['Flow Time'].astype(float).values
        a = res_p['cohorts']['after']['Flow Time'].astype(float).values
        if res_p['drop_zero_anomalies']:
            b = b[b > 0]; a = a[a > 0]
        if res_p['min_floor'] is not None:
            b = b[b >= float(res_p['min_floor'])]; a = a[a >= float(res_p['min_floor'])]
        if res_p['trim']:
            b = trim_array(b, 0.02, drop_zeros=False, min_floor=None)
            a = trim_array(a, 0.02, drop_zeros=False, min_floor=None)

        # Display charts in three columns
        col1, col2, col3 = st.columns(3)
        with col1:
            chart_title = "ECDF: Flow Time (Custom Periods)" if res_p['window'].get('use_custom_dates', False) else "ECDF: Flow Time (Seasonally Matched YoY)"
            fig1 = ecdf_plot(b, a, title=chart_title); st.pyplot(fig1, clear_figure=True)
        with col2:
            B_shift = 200 if (len(b)+len(a) > SAFE_ROW_CAP or not res_p.get("do_tests")) else 400
            fig2 = shift_plot(b, a, B=B_shift); st.pyplot(fig2, clear_figure=True)
        with col3:
            # Weekly Feature Size Trend Chart for this project
            if show_feature_size_trend and 'Child Count' in df.columns:
                project_before = res_p['cohorts']['before']
                project_after = res_p['cohorts']['after']
                trend_title = f"Weekly Feature Size Trend - {proj} (Median + P75)"
                fig3 = weekly_feature_size_trend(df, title=trend_title, 
                                               before_df=project_before, 
                                               after_df=project_after); st.pyplot(fig3, clear_figure=True)
            elif show_feature_size_trend and 'Child Count' not in df.columns:
                st.info("Child Count column not found")

        # Reuse your interpretation block for the project
        render_chart_commentary(res_p)

def _fmt_days(x):
    return "—" if pd.isna(x) else f"{x:.1f} days"

def render_executive_summary(
    df: pd.DataFrame,
    results: dict,
    window_months: tuple[int, int],
    min_n: int,
    show_feature_size_trend: bool = True,
) -> None:
    """Single, friendly 'Executive Summary' with period, charts, and plain-English readout."""
    st.header("Executive Summary")

    # Period
    w = results["window"]
    if w.get('use_custom_dates', False):
        st.markdown(f"**Comparing custom date ranges**  \n**Before:** {w['y1_label']}  \n**After:** {w['y2_label']}")
    else:
        p1 = f"{w['start_y1']} → {w['end_y1']}"
        p2 = f"{w['start_y2']} → {w['end_y2']}"
        st.markdown(f"**Comparing the same seasonal window YoY**  \nYear {w['year1']}: {p1}  \nYear {w['year2']}: {p2}")

    # Prep arrays for charts (match main logic)
    b = results['cohorts']['before']['Flow Time'].astype(float).values
    a = results['cohorts']['after']['Flow Time'].astype(float).values
    if results['drop_zero_anomalies']:
        b = b[b > 0]; a = a[a > 0]
    if results['min_floor'] is not None:
        b = b[b >= float(results['min_floor'])]; a = a[a >= float(results['min_floor'])]
    if results['trim']:
        b = trim_array(b, 0.02, drop_zeros=False, min_floor=None)
        a = trim_array(a, 0.02, drop_zeros=False, min_floor=None)

    # Charts - three charts in a row
    c1, c2, c3 = st.columns(3)
    with c1:
        chart_title = "ECDF: Flow Time (Custom Periods)" if w.get('use_custom_dates', False) else "ECDF: Flow Time (Seasonally Matched YoY)"
        st.pyplot(ecdf_plot(b, a, title=chart_title), clear_figure=True)
    with c2:
        B_shift = 200 if (len(b)+len(a) > SAFE_ROW_CAP or not results.get("do_tests")) else 400
        st.pyplot(shift_plot(b, a, B=B_shift), clear_figure=True)
    with c3:
        # Weekly Feature Size Trend Chart
        if show_feature_size_trend and 'Child Count' in df.columns:
            trend_title = "Weekly Feature Size Trend (Median + P75)"
            st.pyplot(weekly_feature_size_trend(df, title=trend_title, 
                                               before_df=results['cohorts']['before'], 
                                               after_df=results['cohorts']['after']), clear_figure=True)
        elif show_feature_size_trend and 'Child Count' not in df.columns:
            st.info("Child Count column not found")

    # Friendly explanation (keep it light)
    d_b   = results["descriptives"]["before"]
    d_a   = results["descriptives"]["after"]
    eff   = results["effects"]
    tests = results["tests"]
    tpw_b = results["throughput"]["before"]
    tpw_a = results["throughput"]["after"]

    dm   = eff.get("d_median", np.nan)   # After - Before (negative = faster)
    dp85 = eff.get("d_p85", np.nan)
    med_pct = (d_a["Median"]/d_b["Median"] - 1)*100 if d_b["Median"] not in (0, np.nan) else np.nan
    pval  = tests.get("mwu_p", np.nan)
    
    def pct_change(after, before):
        if pd.isna(after) or pd.isna(before) or before == 0:
            return "—"
        return f"{(after/before - 1)*100:.1f}%"
    conf  = "We’re confident this is a real change." if (results.get("do_tests") and not pd.isna(pval) and pval < 0.05) else (
            "This pattern isn’t statistically clear yet." if results.get("do_tests") else
            f"Not enough data to test (need ≥ {min_n} items per year).")

    # Pattern hint (what the shapes likely mean)
    small = max(0.10, 0.05 * (d_b["Median"] if not pd.isna(d_b["Median"]) else 0))
    if (not pd.isna(dm) and not pd.isna(dp85)):
        if (dm < -small and dp85 < -small) or (dm > small and dp85 > small):
            pattern = "Change across the board (the whole curve shifted)."
        elif abs(dm) <= small and abs(dp85) > small:
            pattern = "Mainly the slow end changed (tail cleanup)."
        elif (dm < -small and dp85 > small) or (dm > small and dp85 < -small):
            pattern = "Mixed: faster in one area, slower in another (curves likely cross)."
        else:
            pattern = "Only small movements in this window."
    else:
        pattern = "Not enough data in one of the years."

    # Plain-English bullets
    st.markdown("#### What to know at a glance")
    bullets = [
        f"**Typical items** finished **{abs(dm):.1f} days {'faster' if dm < 0 else 'slower'}** "
        f"({('+' if med_pct>0 else '') + f'{med_pct:.1f}%'} vs last year) from {d_b['Median']:.1f} → {d_a['Median']:.1f} days — median.",
        f"**Slow end (P85)** moved by **{abs(dp85):.1f} days** "
        f"{'faster' if dp85 < 0 else ('slower' if dp85 > 0 else '')} ({pct_change(d_a['P85'], d_b['P85'])}) from {d_b['P85']:.1f} → {d_a['P85']:.1f} days.",
        f"**Throughput** changed by **{(tpw_a - tpw_b):.2f} items/week** (from {tpw_b:.2f} → {tpw_a:.2f}).",
        f"**Overall:** {results['verdict'].replace('Statistically ', '')} {conf}",
        f"**Pattern:** {pattern}",
    ]
    st.write("- " + "\n- ".join(bullets))

    # Light context notes
    notes = []
    if results.get("fast_mode"): notes.append("FAST mode on large data: charts and intervals are capped for stability.")
    if results.get("trim"): notes.append("Outliers trimmed (2% on each side).")
    if results.get("drop_zero_anomalies"): notes.append("0-day durations treated as anomalies and removed.")
    if results.get("min_floor") is not None: notes.append(f"Durations under {results['min_floor']} day(s) removed.")
    if notes:
        st.caption(" · ".join(notes))

# =============================================================================
# UI
# =============================================================================
st.title("Flow Time Period Comparison Analyzer")
st.caption("Upload a CSV (must include 'Close' and 'Flow Time'; optional 'Project'). Compare year-over-year seasonal windows or any custom date ranges.")

uploaded = st.file_uploader("Upload CSV", type=["csv"])

def get_default_date_ranges():
    """
    Calculate default date ranges for the last 12 full months.
    Returns: (before_start, before_end, after_start, after_end)
    """
    today = dt.date.today()
    
    # Calculate the last full month (end of previous month)
    if today.month == 1:
        last_full_month = 12
        last_full_year = today.year - 1
    else:
        last_full_month = today.month - 1
        last_full_year = today.year
    
    # After period: last 12 full months
    after_end = dt.date(last_full_year, last_full_month, 1) + dt.timedelta(days=32)
    after_end = after_end.replace(day=1) - dt.timedelta(days=1)  # Last day of last month
    
    after_start = dt.date(after_end.year, after_end.month, 1)
    # Go back 12 months
    for _ in range(11):
        if after_start.month == 1:
            after_start = after_start.replace(year=after_start.year - 1, month=12)
        else:
            after_start = after_start.replace(month=after_start.month - 1)
    
    # Before period: 12 full months before the after period
    before_end = after_start - dt.timedelta(days=1)
    before_start = dt.date(before_end.year, before_end.month, 1)
    # Go back 12 months
    for _ in range(11):
        if before_start.month == 1:
            before_start = before_start.replace(year=before_start.year - 1, month=12)
        else:
            before_start = before_start.replace(month=before_start.month - 1)
    
    return before_start, before_end, after_start, after_end

with st.expander("Window & Analysis Options", expanded=True):
    # Period selection mode
    period_mode = st.radio(
        "Period selection mode",
        ["Custom Date Ranges", "Year-over-Year (Seasonal)"],
        horizontal=True,
        help="Custom allows any date ranges. YoY compares same seasonal windows between years."
    )
    
    if period_mode == "Custom Date Ranges":
        st.markdown("**Select custom date ranges for comparison:**")
        
        # Get default date ranges (last 12 full months)
        default_before_start, default_before_end, default_after_start, default_after_end = get_default_date_ranges()
        
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Before Period:**")
            custom_before_start = st.date_input(
                "Before period start date",
                value=default_before_start,
                key="before_start"
            )
            custom_before_end = st.date_input(
                "Before period end date", 
                value=default_before_end,
                key="before_end"
            )
            
        with col2:
            st.markdown("**After Period:**")
            custom_after_start = st.date_input(
                "After period start date",
                value=default_after_start, 
                key="after_start"
            )
            custom_after_end = st.date_input(
                "After period end date",
                value=default_after_end,
                key="after_end"
            )
        
        # Validation
        if custom_before_start and custom_before_end and custom_after_start and custom_after_end:
            if custom_before_start >= custom_before_end:
                st.error("Before period start date must be before end date")
            elif custom_after_start >= custom_after_end:
                st.error("After period start date must be before end date")
            elif custom_before_end >= custom_after_start:
                st.warning("⚠️ Periods overlap or are not in chronological order. Consider adjusting dates.")
        
        min_n = st.number_input("Minimum N per cohort (verdict threshold)", min_value=1, max_value=50, value=5)
        
        # Set seasonal months to None for custom mode
        start_month = None
        end_month = None
        
    else:  # Year-over-Year (Seasonal)
        c1, c2, c3 = st.columns(3)
        with c1:
            start_month = st.number_input("Window start month", min_value=1, max_value=12, value=5)
        with c2:
            end_month = st.number_input("Window end month", min_value=1, max_value=12, value=8)
        with c3:
            min_n = st.number_input("Minimum N per cohort (verdict threshold)", min_value=1, max_value=50, value=5)
        
        # Set custom dates to None for YoY mode
        custom_before_start = None
        custom_before_end = None
        custom_after_start = None
        custom_after_end = None

    c4, c5, c6 = st.columns(3)
    with c4:
        trim = st.checkbox("Trim outliers (2% symmetric)", value=False)
    with c5:
        drop_zero_anomalies = st.checkbox("Treat 0-day flow times as anomalies (drop)", value=True)
    with c6:
        use_min_floor = st.checkbox("Apply minimum floor (days)", value=False)
    
    # Additional options
    show_feature_size_trend = st.checkbox("Show feature size trend charts", value=True, 
                                        help="Display weekly feature size trend charts showing median and P75 of Child Count over time")

    min_floor = None
    if use_min_floor:
        min_floor = st.number_input("Minimum floor (days)", min_value=0.0, value=0.5, step=0.1)

# ========= CACHED LOAD to avoid re-reading CSV on each rerun ============
@st.cache_data(show_spinner=False)
def _load_df_cached(file_bytes: bytes, needed_cols: list[str] | None):
    bio = io.BytesIO(file_bytes)
    try:
        return pd.read_csv(bio, usecols=needed_cols if needed_cols else None,
                           engine="pyarrow", dtype_backend="pyarrow")
    except Exception:
        bio.seek(0)
        return pd.read_csv(bio, usecols=needed_cols if needed_cols else None, low_memory=False)

if uploaded:
    # Peek header once to know which columns to load
    hdr = pd.read_csv(uploaded, nrows=0)
    needed_cols = [c for c in ["Close", "Flow Time", "Project", "Flow State", "Flow Item Type", "Child Count", "Subdivision", "Type"]  if c in hdr.columns]
    uploaded.seek(0)

    df = _load_df_cached(uploaded.getvalue(), needed_cols)

    # Debug: Show available columns
    with st.expander("Debug: Available Columns", expanded=False):
        st.write("Available columns in CSV:", list(df.columns))
        st.write("Child Count column found:", 'Child Count' in df.columns)

    # Filter by Flow Item Type (if present)
    if 'Flow Item Type' in df.columns:
        try:
            df['Flow Item Type'] = df['Flow Item Type'].astype('category')
        except Exception:
            pass

        all_fit = sorted([t for t in df['Flow Item Type'].dropna().unique().tolist()])
        with st.expander("Filter by Flow Item Type", expanded=True):
            fit_selected = st.multiselect(
                "Include Flow Item Types",
                options=all_fit,
                default=all_fit,   # start with everything included
                help="Rows outside these types are excluded from all calculations."
            )

        # Apply filter only if the user narrowed it down
        if fit_selected and len(fit_selected) < len(all_fit):
            df = df[df['Flow Item Type'].isin(fit_selected)]
    else:
        st.caption("ℹ️ No 'Flow Item Type' column found in this CSV.")

    # Filter by Subdivision (if present)
    if 'Subdivision' in df.columns:
        try:
            df['Subdivision'] = df['Subdivision'].astype('category')
        except Exception:
            pass

        all_subdivisions = sorted([s for s in df['Subdivision'].dropna().unique().tolist()])
        with st.expander("Filter by Subdivision", expanded=True):
            subdivision_selected = st.multiselect(
                "Include Subdivisions",
                options=all_subdivisions,
                default=all_subdivisions,   # start with everything included
                help="Rows outside these subdivisions are excluded from all calculations."
            )

        # Apply filter only if the user narrowed it down
        if subdivision_selected and len(subdivision_selected) < len(all_subdivisions):
            df = df[df['Subdivision'].isin(subdivision_selected)]
    else:
        st.caption("ℹ️ No 'Subdivision' column found in this CSV.")

    # Filter by Type (if present)
    if 'Type' in df.columns:
        try:
            df['Type'] = df['Type'].astype('category')
        except Exception:
            pass

        all_types = sorted([t for t in df['Type'].dropna().unique().tolist()])
        with st.expander("Filter by Type", expanded=True):
            type_selected = st.multiselect(
                "Include Types",
                options=all_types,
                default=all_types,   # start with everything included
                help="Rows outside these types are excluded from all calculations."
            )

        # Apply filter only if the user narrowed it down
        if type_selected and len(type_selected) < len(all_types):
            df = df[df['Type'].isin(type_selected)]
    else:
        st.caption("ℹ️ No 'Type' column found in this CSV.")

    try:
        results = analyze(df,
                          window_months=(start_month, end_month) if start_month is not None else (5, 8),
                          trim=trim,
                          drop_zero_anomalies=drop_zero_anomalies,
                          min_floor=min_floor,
                          min_n=min_n,
                          custom_before_start=custom_before_start,
                          custom_before_end=custom_before_end,
                          custom_after_start=custom_after_start,
                          custom_after_end=custom_after_end)
    except Exception as e:
        st.error(f"Error: {e}")
        st.stop()

    # Diagnostics (so we can see what's happening)
    with st.expander("Diagnostics", expanded=False):
        dbg = results["debug"]
        st.write({
            "n_before": dbg["n_before"],
            "n_after": dbg["n_after"],
            "total_rows": dbg["total_rows"],
            "pairs_estimate": dbg["pairs_est"],
            "HL_mode": dbg["hl_mode"],
            "B_boot": dbg["B_boot"],
            "BOOT_MAX_N": dbg["MAX_N"],
            "fast_mode": results["fast_mode"],
            "tests_ran": results["do_tests"],
        })

    w = results['window']
    st.subheader("Window")
    if w.get('use_custom_dates', False):
        st.write(f"**Before:** {w['y1_label']}  |  **After:** {w['y2_label']}")
    else:
        st.write(f"{w['year1']}: {w['start_y1']} → {w['end_y1']}  |  {w['year2']}: {w['start_y2']} → {w['end_y2']}")
    if results.get("fast_mode"):
        st.info("FAST mode: lighter bootstraps & capped plots for stability.")
    if not results.get("do_tests"):
        st.info(f"Statistical tests/bootstraps run only when both cohorts have ≥ {min_n} items.")

    # Descriptives
    d_b = results['descriptives']['before']; d_a = results['descriptives']['after']
    tpw_b = results['throughput']['before']; tpw_a = results['throughput']['after']

    st.subheader("Descriptives")
    table = pd.DataFrame({
        "Metric": ["N", "Median", "P85", "Mean", "Std", "Min", "Max", "Throughput/week"],
        w.get('y1_label', f"Year {w['year1']}"): [d_b['N'], d_b['Median'], d_b['P85'], d_b['Mean'], d_b['Std'], d_b['Min'], d_b['Max'], tpw_b],
        w.get('y2_label', f"Year {w['year2']}"): [d_a['N'], d_a['Median'], d_a['P85'], d_a['Mean'], d_a['Std'], d_a['Min'], d_a['Max'], tpw_a],
    }).set_index("Metric").round(2)
    st.dataframe(table)

    # Effects & tests
    eff = results['effects']; tests = results['tests']
    f2 = lambda x: "—" if pd.isna(x) else f"{x:.2f}"
    f3 = lambda x: "—" if pd.isna(x) else f"{x:.3f}"

    st.subheader("Effects & Tests")
    st.write(f"Δ Median (After–Before): **{f2(eff['d_median'])}** days  |  95% CI: [{f2(eff['d_median_ci'][0])}, {f2(eff['d_median_ci'][1])}]")
    rmed = f3(eff['ratio_median'])
    st.write(f"Median ratio (After/Before): **{rmed}**  |  95% CI: [{f2(eff['ratio_median_ci'][0])}, {f2(eff['ratio_median_ci'][1])}]")
    st.write(f"Δ P85: **{f2(eff['d_p85'])}** days  |  95% CI: [{f2(eff['d_p85_ci'][0])}, {f2(eff['d_p85_ci'][1])}]")
    st.write(f"Δ Trimmed mean (10% each tail): **{f2(eff['d_tmean'])}** days  |  95% CI: [{f2(eff['d_tmean_ci'][0])}, {f2(eff['d_tmean_ci'][1])}]")
    st.write(f"Brunner–Munzel p: **{f3(tests['bm_p'])}** | Mann–Whitney p: **{f3(tests['mwu_p'])}**")
    st.write(f"Hodges–Lehmann Δ: **{f2(tests['hl'])}** ({tests.get('hl_mode','')}) | Cliff's δ: **{f3(tests['cliffs_delta'])}**")

    # All-in-one: period + charts + plain-English explanation
    render_executive_summary(
        df=df,
        results=results,
        window_months=(start_month, end_month) if start_month is not None else (5, 8),
        min_n=min_n,
        show_feature_size_trend=show_feature_size_trend,
    )

    # Per-project charting
    render_project_charts_section(
        df=df,
        results=results,
        window_months=(start_month, end_month) if start_month is not None else (5, 8),
        min_n=min_n,
        max_projects=20,                # increased from 6 to 20
        key_prefix="projplots",
        custom_before_start=custom_before_start,
        custom_before_end=custom_before_end,
        custom_after_start=custom_after_start,
        custom_after_end=custom_after_end,
        show_feature_size_trend=show_feature_size_trend,
    )

    # Per-subdivision charting
    render_subdivision_charts_section(
        df=df,
        results=results,
        window_months=(start_month, end_month) if start_month is not None else (5, 8),
        min_n=min_n,
        max_subdivisions=20,            # match projects count
        key_prefix="subdivplots",
        custom_before_start=custom_before_start,
        custom_before_end=custom_before_end,
        custom_after_start=custom_after_start,
        custom_after_end=custom_after_end,
        show_feature_size_trend=show_feature_size_trend,
    )

    # PDF
    st.subheader("Download Executive Summary (PDF)")
    pdf_buf = build_pdf(results)
    st.download_button("Download PDF", data=pdf_buf, file_name="Flow_Time_YoY_Executive_Summary.pdf", mime="application/pdf")

    # Stratified section (one-liner)
    render_stratified_section(df, results, min_n, default_open=False, key_prefix="perproj")
else:
    st.info("Upload a CSV to begin. Use the options above to change the seasonal window, trimming, anomaly handling, and stratification.")
