"""
================================================================================
CLUSTER_BASED_MODELING.PY
================================================================================

Research Context & Scientific Task:
-----------------------------------
This module implements longitudinal trajectory and prospective clinical outcome
modeling for behavioral obesity phenotypes (Paper #1).

Building on cluster assignments generated from hybrid Jaccard-Gower dissimilarity
matrices (12 Weight Gain Causes + 6 Eating Behavior variables), this module
evaluates whether behavioral clusters translate into distinct longitudinal weight loss
trajectories and prospective clinical outcomes:

1. Descriptive Trajectory Analysis (Spaghetti Plots):
   - Longitudinal weight curves per patient with LOWESS non-parametric smoothed means.
   - Multi-panel comparison layout: Whole population benchmark, individual cluster panels,
     and an overlay panel.
   - Length-adjusted visualization: Solid trajectory up to the cohort/cluster mean follow-up,
     transitioning to dashed line beyond mean follow-up, accompanied by 95% confidence bands.

2. Model-Based Trajectory Prediction (Linear Mixed-Effects Models - LMM):
   - Repeated-measures model: weight_kg ~ cluster * time_spline (+ baseline covariates).
   - Random intercepts and slopes per patient/medical record account for intra-individual
     correlation of repeated measurements.
   - Natural B-spline time basis functions capture non-linear weight curves (rapid early
     loss followed by plateaus).
   - Generates model-predicted trajectory curves per cluster across a standardized follow-up grid.

3. Regression-Based Outcome Prediction:
   - Multivariable linear regression (OLS) for continuous clinical endpoints:
     * Total weight loss percentage (total_wl_%)
     * 60-day weight loss percentage (60d_wl_%)
     * Total follow-up duration in days (total_followup_days)
   - Multivariable binary logistic regression (Logit) for critical adherence endpoints:
     * 60-day dropout (60d_dropout)
   - Reports effect sizes (Beta coefficients or Odds Ratios), 95% CIs, and p-values.

4. Time-to-Event Survival Analysis (Kaplan-Meier):
   - Evaluates prospective time to achieving clinically meaningful weight loss (10% weight loss).
   - Event: 10%_wl_achieved (1 = achieved, 0 = censored).
   - Duration: days_to_10%_wl (if achieved) or total_followup_days (if censored).
   - Computes Kaplan-Meier survival curves, median time-to-event, and multivariate log-rank tests.

Author: Clinical Bioinformatician & Data Science Pair Programmer
Date: October 2026
Target Environment: Python 3.10+ / SQLite3 / Pandas / NumPy / SciPy / Statsmodels / Lifelines / Matplotlib
================================================================================
"""

import os
import sys
import re
import json
import sqlite3
import warnings
from typing import Dict, List, Optional, Any, Tuple, Union

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnchoredOffsetbox, DrawingArea, HPacker, TextArea, VPacker
import seaborn as sns
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
import patsy
from lifelines import KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test

# Suppress minor statistical and visualization convergence warnings
warnings.filterwarnings("ignore")


def _apply_publication_style() -> None:
    """
    Applies consistent publication-ready Matplotlib defaults for crisp PNG and editable SVG
    output (Arial sans-serif, real text in SVG, clean spines, subtle gridlines).
    """
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({
        "svg.fonttype": "none",          # Keep real editable/hinted text in SVG
        "pdf.fonttype": 42,              # Embed editable TrueType fonts in PDF
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.9,
        "xtick.major.width": 0.9,
        "ytick.major.width": 0.9,
        "grid.color": "#E2E2E2",
        "grid.linewidth": 0.75,
    })


_apply_publication_style()


def _save_publication_figure(
    fig: plt.Figure,
    dest_path: str,
    label: str = "Figure",
    dpi: int = 600,
    save_svg: bool = True,
) -> str:
    """
    Saves a matplotlib Figure at publication resolution (default: 600 DPI PNG) and optionally
    writes a lossless vector SVG copy alongside it for composite journal figure assembly.

    Parameters:
    -----------
    fig : plt.Figure
        Rendered matplotlib figure object.
    dest_path : str
        Destination file path (typically ending in '.png').
    label : str
        Human-readable label for console diagnostics.
    dpi : int
        Raster output resolution in dots per inch (default: 600).
    save_svg : bool
        If True, saves a sibling '.svg' vector file next to dest_path (default: True).

    Returns:
    --------
    str:
        Resolved absolute path to the primary saved figure.
    """
    resolved = _resolve_path(dest_path)
    os.makedirs(os.path.dirname(os.path.abspath(resolved)), exist_ok=True)
    fig.savefig(resolved, dpi=dpi, bbox_inches="tight", pad_inches=0.04, facecolor="white")

    if save_svg and not resolved.lower().endswith(".svg"):
        plt.rcParams["svg.fonttype"] = "none"
        plt.rcParams["pdf.fonttype"] = 42
        svg_path = os.path.splitext(resolved)[0] + ".svg"
        fig.savefig(svg_path, format="svg", bbox_inches="tight", pad_inches=0.04, facecolor="white")
        print(f"  ✓ Saved {label} ({dpi} DPI + SVG): '{resolved}'")
    else:
        print(f"  ✓ Saved {label} ({dpi} DPI): '{resolved}'")
    return resolved


# =============================================================================
# DEFAULT CONSTANTS & COLOR PALETTES
# =============================================================================

def _resolve_path(path: str) -> str:
    """
    Resolves relative file paths to absolute paths, checking script directory
    and current working directory.
    """
    if not path or os.path.isabs(path):
        return path
    script_dir = os.path.dirname(os.path.abspath(__file__))
    candidate1 = os.path.join(script_dir, path)
    if os.path.exists(candidate1):
        return candidate1
    candidate2 = os.path.abspath(path)
    if os.path.exists(candidate2):
        return candidate2
    return candidate1


def _load_default_cluster_palette() -> List[str]:
    """Loads default 10-color publication palette from cluster_color_dict.json if available."""
    fallback_palette = [
        "#1f77b4",  # Cluster 1: Blue
        "#ff7f0e",  # Cluster 2: Orange
        "#2ca02c",  # Cluster 3: Green
        "#d62728",  # Cluster 4: Red
        "#9467bd",  # Cluster 5: Purple
        "#8c564b",  # Cluster 6: Brown
        "#e377c2",  # Cluster 7: Pink
        "#7f7f7f",  # Cluster 8: Gray
        "#bcbd22",  # Cluster 9: Olive / Yellow-green
        "#17becf",  # Cluster 10: Teal
    ]
    script_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(script_dir, "cluster_color_dict.json"),
        os.path.join(os.getcwd(), "cluster_color_dict.json"),
        os.path.join(os.getcwd(), "p1_dir", "p1_scripts", "cluster_color_dict.json"),
    ]
    for c_path in candidates:
        if os.path.exists(c_path):
            try:
                with open(c_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                c_dict = data.get("cluster_colors", data)
                palette = []
                for i in range(1, 11):
                    col = c_dict.get(str(i), c_dict.get(f"Cluster {i}", fallback_palette[i - 1]))
                    palette.append(col)
                return palette
            except Exception:
                pass
    return fallback_palette


DEFAULT_CLUSTER_COLORS = _load_default_cluster_palette()

POPULATION_COLOR = "#7F7F7F"  # gray
NEUTRAL_GRAY = "#7F7F7F"      # Gray for background individual trajectories


# =============================================================================
# PATH & CONFIGURATION RESOLUTION HELPERS
# =============================================================================

def load_cluster_config(config_source: Optional[Union[str, Dict]] = None) -> Dict[str, Any]:
    """
    Loads custom cluster labels and colors from a dictionary or JSON file.
    Automatically merges fixed colors from cluster_color_dict.json by default.
    """
    config: Dict[str, Any] = {"cluster_labels": {}, "cluster_colors": {}}

    # Load base colors from cluster_color_dict.json
    default_json = _resolve_path("cluster_color_dict.json")
    if os.path.exists(default_json):
        try:
            with open(default_json, "r", encoding="utf-8") as f:
                d_colors = json.load(f)
            config["cluster_colors"].update(d_colors.get("cluster_colors", d_colors))
        except Exception:
            pass

    if config_source is None:
        return config

    if isinstance(config_source, dict):
        if "cluster_colors" in config_source:
            config["cluster_colors"].update(config_source["cluster_colors"])
        if "cluster_labels" in config_source:
            config["cluster_labels"].update(config_source["cluster_labels"])
        return config

    if isinstance(config_source, str):
        target = config_source
        if not target.endswith(".json") and os.path.exists(_resolve_path(f"{target}.json")):
            target = f"{target}.json"
        json_path = _resolve_path(target)
        if os.path.exists(json_path):
            try:
                with open(json_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                config["cluster_labels"].update(data.get("cluster_labels", {}))
                config["cluster_colors"].update(data.get("cluster_colors", data))
                print(f"[Config] Loaded cluster configuration from: '{json_path}'")
            except Exception as e:
                print(f"Warning: Failed to parse cluster config JSON '{json_path}': {e}")
    return config


def get_cluster_label(cluster_id: int, cluster_config: Optional[Dict[str, Any]] = None) -> str:
    """Returns human-readable cluster label, falling back to 1-indexed 'Cluster {id + 1}'."""
    if cluster_config:
        labels = cluster_config.get("cluster_labels", {})
        if str(cluster_id) in labels:
            return labels[str(cluster_id)]
        if cluster_id in labels:
            return labels[cluster_id]
    try:
        cid_int = int(cluster_id)
        if cid_int == -1:
            return "Noise / Outliers"
        return f"Cluster {cid_int + 1}"
    except (ValueError, TypeError):
        return f"Cluster {cluster_id}"


def get_cluster_color(cluster_id: Union[int, str], cluster_config: Optional[Dict[str, Any]] = None) -> str:
    """Returns cluster-specific hex color code from fixed cluster_color_dict or default palette."""
    if cluster_config is None:
        cluster_config = load_cluster_config(None)

    colors = cluster_config.get("cluster_colors", {}) if cluster_config else {}

    # 1. Match via human-readable label (e.g. 0-indexed DB ID 0 -> 'Cluster 1')
    c_lbl = get_cluster_label(cluster_id, cluster_config)
    if c_lbl in colors:
        return colors[c_lbl]

    # 2. Match via direct string representation
    str_id = str(cluster_id)
    if str_id in colors:
        return colors[str_id]
    if cluster_id in colors:
        return colors[cluster_id]

    # 3. Numeric conversion & fallback
    try:
        cid_int = int(cluster_id)
        if cid_int == -1:
            return "#7f7f7f"
        return DEFAULT_CLUSTER_COLORS[cid_int % len(DEFAULT_CLUSTER_COLORS)]
    except (ValueError, TypeError):
        match = re.search(r"(\d+)", str_id)
        if match:
            c_num = int(match.group(1))
            if c_num >= 1:
                return DEFAULT_CLUSTER_COLORS[(c_num - 1) % len(DEFAULT_CLUSTER_COLORS)]
        return "#7f7f7f"


def _compute_30day_ticks(max_day: float, step: int = 30) -> np.ndarray:
    """
    Computes standardized 30-day (monthly) x-axis tick positions starting at Day 0.

    Scientific & Visual Rationale:
    ------------------------------
    Clinical follow-up horizons (60, 90, 180, 365 days) correspond to monthly intervals.
    Using 30-day grid steps instead of matplotlib's default 25-day steps ensures that
    trajectory plots, survival curves, and monthly 'numbers in observation' tables align
    cleanly on clinically interpretable month boundaries (0, 30, 60, 90, 120, 150, 180).

    Parameters:
    -----------
    max_day : float
        Maximum observed or cutoff day on the x-axis.
    step : int
        Tick interval in days (default: 30).

    Returns:
    --------
    np.ndarray:
        Integer array of tick locations in days (e.g., [0, 30, 60, 90, 120, 150, 180]).
    """
    if pd.isna(max_day) or max_day <= 0:
        return np.array([0], dtype=int)

    # Snap upward to the next 30-day boundary if within half a step of it
    # (e.g., max observed day = 178 under a 180-day cutoff still displays the 180 tick),
    # otherwise floor to the nearest 30-day multiple (e.g., 365 -> 360).
    remainder = float(max_day) % step
    if remainder == 0:
        upper = int(max_day)
    elif remainder >= (step / 2.0):
        upper = int(np.ceil(float(max_day) / step) * step)
    else:
        upper = int(np.floor(float(max_day) / step) * step)

    upper = max(upper, step)
    return np.arange(0, upper + 1, step, dtype=int)


def _apply_fdr_bh(p_values: Union[List[float], np.ndarray, pd.Series]) -> np.ndarray:
    """
    Applies Benjamini-Hochberg False Discovery Rate (BH-FDR) correction to a family of p-values.
    NaN/non-finite entries are preserved in place and excluded from the adjustment family.

    Parameters:
    -----------
    p_values : Union[List[float], np.ndarray, pd.Series]
        Sequence of raw p-values belonging to a single hypothesis family.

    Returns:
    --------
    np.ndarray:
        Float array of BH-FDR adjusted p-values aligned to input positions.
    """
    arr = np.asarray(p_values, dtype=float)
    adjusted = np.full(arr.shape, np.nan, dtype=float)
    valid_mask = np.isfinite(arr)
    n_valid = int(np.sum(valid_mask))
    if n_valid == 0:
        return adjusted
    if n_valid == 1:
        adjusted[valid_mask] = arr[valid_mask]
        return adjusted
    _, p_adj, _, _ = multipletests(arr[valid_mask], method="fdr_bh")
    adjusted[valid_mask] = p_adj
    return adjusted


def _format_sig_stars(p_val: float, is_ref: bool = False) -> str:
    """Returns standard publication significance stars for a p-value."""
    if is_ref:
        return "Ref"
    if pd.isna(p_val):
        return "N/A"
    if p_val < 0.001:
        return "***"
    if p_val < 0.01:
        return "**"
    if p_val < 0.05:
        return "*"
    if p_val < 0.1:
        return "."
    return "ns"


def _extract_patient_followup_series(
    df: pd.DataFrame,
    group_cols: Union[str, List[str]],
    days_col: str = "days_from_baseline",
    true_followup_col: str = "true_followup_days",
) -> pd.Series:
    """
    Extracts one follow-up duration value per unique patient/record, prioritizing the
    untruncated 'true_followup_days' column computed prior to any cutoff_days filtering.

    Methodological Rationale:
    -------------------------
    When sensitivity analyses restrict model fitting to a shorter time window (e.g., 30, 60,
    or 90 days), truncating rows removes later measurements and artificially deflates each
    patient's apparent follow-up length (creating boundary artifacts at t = cutoff_days).
    Reading from 'true_followup_days' guarantees that cohort retention counts, cluster mean
    follow-up cutoffs (solid-to-dashed transitions), and cluster median follow-up markers
    remain invariant and scientifically consistent across all time cutoffs.

    Parameters:
    -----------
    df : pd.DataFrame
        Trajectory DataFrame containing patient identifiers and follow-up columns.
    group_cols : Union[str, List[str]]
        Column name(s) identifying unique patient trajectories (e.g., 'medical_record_id'
        or ['patient_id', 'medical_record_id']).
    days_col : str
        Fallback measurement-day column if true_followup_col is absent.
    true_followup_col : str
        Untruncated patient follow-up column name (default: 'true_followup_days').

    Returns:
    --------
    pd.Series:
        Series indexed by group_cols containing each patient's follow-up duration in days.
    """
    source_col = true_followup_col if true_followup_col in df.columns else days_col
    return df.groupby(group_cols, observed=True)[source_col].max()


def compute_patients_in_observation_table(
    df_model: pd.DataFrame,
    timepoints: Union[List[int], np.ndarray],
    cluster_col: str = "cluster_id",
    patient_id_col: str = "medical_record_id",
    days_col: str = "days_from_baseline",
    true_followup_col: str = "true_followup_days",
    cluster_config: Optional[Dict[str, Any]] = None,
    include_overall: bool = True,
) -> pd.DataFrame:
    """
    Computes the number and percentage of patients remaining in observation at each
    specified follow-up day, overall and stratified by cluster.

    Methodological Definition:
    --------------------------
    A patient (identified by patient_id_col) is counted as 'in observation' at day t if
    their true untruncated follow-up duration ('true_followup_days', computed across their
    complete measurement history prior to any cutoff_days truncation) is >= t. If
    'true_followup_days' is not present in df_model, falls back to max(days_col).
    At Day 0, all included patients are in observation (100%). This functions analogously
    to a Kaplan-Meier 'number at risk' table and remains invariant across cutoff windows.

    Parameters:
    -----------
    df_model : pd.DataFrame
        Longitudinal dataset used to fit the mixed-effects model.
    timepoints : Union[List[int], np.ndarray]
        Follow-up day landmarks at which to evaluate observation counts (e.g., 0, 30, ..., 180).
    cluster_col : str
        Column name containing cluster IDs (default: 'cluster_id').
    patient_id_col : str
        Column name identifying unique patient records (default: 'medical_record_id').
    days_col : str
        Fallback column name containing days from baseline (default: 'days_from_baseline').
    true_followup_col : str
        Column containing untruncated patient follow-up duration (default: 'true_followup_days').
    cluster_config : Optional[Dict[str, Any]]
        Cluster labels and hex colors configuration dictionary.
    include_overall : bool
        If True, includes an 'Overall' cohort summary row at the top of the table.

    Returns:
    --------
    pd.DataFrame:
        Table with columns ['group_id', 'group_label', 'color', 'Day 0', 'Day 30', ...].
    """
    # 1. Verify required dataframe columns before processing
    fu_col = true_followup_col if true_followup_col in df_model.columns else days_col
    required_cols = [patient_id_col, cluster_col, fu_col]
    missing_cols = [c for c in required_cols if c not in df_model.columns]
    if missing_cols:
        raise ValueError(
            f"Missing required columns in df_model for observation table: {missing_cols}"
        )

    # 2. Extract one untruncated follow-up duration per patient/record
    pt_max_df = (
        _extract_patient_followup_series(
            df=df_model,
            group_cols=[patient_id_col, cluster_col],
            days_col=days_col,
            true_followup_col=true_followup_col,
        )
        .reset_index(name="followup_days")
    )

    timepoints_int = [int(t) for t in timepoints]
    rows = []

    # 3. Overall population row
    if include_overall:
        n_total = len(pt_max_df)
        overall_row: Dict[str, Any] = {
            "group_id": "overall",
            "group_label": "Overall",
            "color": "#333333",
        }
        for t in timepoints_int:
            n_obs = int((pt_max_df["followup_days"] >= t).sum())
            pct_obs = (n_obs / n_total * 100.0) if n_total > 0 else 0.0
            overall_row[f"Day {t}"] = f"{n_obs} ({pct_obs:.0f}%)"
        rows.append(overall_row)

    # 4. Per-cluster rows
    clusters = sorted(pt_max_df[cluster_col].unique())
    for cid in clusters:
        c_sub = pt_max_df[pt_max_df[cluster_col] == cid]
        n_c = len(c_sub)
        c_row: Dict[str, Any] = {
            "group_id": cid,
            "group_label": get_cluster_label(cid, cluster_config),
            "color": get_cluster_color(cid, cluster_config),
        }
        for t in timepoints_int:
            n_obs = int((c_sub["followup_days"] >= t).sum())
            pct_obs = (n_obs / n_c * 100.0) if n_c > 0 else 0.0
            c_row[f"Day {t}"] = f"{n_obs} ({pct_obs:.0f}%)"
        rows.append(c_row)

    obs_table_df = pd.DataFrame(rows)

    # 5. Print diagnostic table to console
    source_desc = "untruncated total follow-up" if fu_col == true_followup_col else "window-observed follow-up"
    print("\n" + "-" * 80)
    print(f"PATIENTS IN OBSERVATION BY FOLLOW-UP MONTH, n (%) [{source_desc}]")
    print("-" * 80)
    disp_cols = ["group_label"] + [f"Day {t}" for t in timepoints_int]
    print(obs_table_df[disp_cols].rename(columns={"group_label": "Group"}).to_string(index=False))
    print("-" * 80)

    return obs_table_df


# =============================================================================
# DATA LOADING & PREPARATION FUNCTIONS
# =============================================================================

def resolve_cluster_column_name(
    weight: str = "wgc067_eb033",
    algorithm: str = "pam",
    k: int = 5,
    available_columns: Optional[List[str]] = None,) -> str:
    """
    Constructs the canonical cluster column name stored in the SQLite labels table.
    """
    clean_weight = weight.replace("hybrid_", "")
    algo_key = "pam" if "pam" in algorithm.lower() else "hclust_complete"
    target_col = f"hybrid_{clean_weight}_{algo_key}_k{k}"

    if available_columns and target_col not in available_columns:
        # Fallback search for partial matches
        candidates = [c for c in available_columns if f"k{k}" in c and algo_key in c and clean_weight in c]
        if candidates:
            return candidates[0]
        # More flexible fallback
        candidates = [c for c in available_columns if f"k{k}" in c and algo_key in c]
        if candidates:
            return candidates[0]
    return target_col


def load_and_prepare_trajectory_data(
    cluster_db_path: str,
    measurements_db_path: Optional[str] = None,
    cluster_table: str = "jaccard_gower_cluster_labels",
    measurements_table: str = "measurements_p1",
    cohort_table: str = "timetoevent_eb_wgc_compl",
    cluster_column: Optional[str] = None,
    weight: str = "wgc067_eb033",
    algorithm: str = "pam",
    k: int = 5,
    cutoff_days: Optional[int] = 365,
    patient_id_col: str = "patient_id",
    medical_record_id_col: str = "medical_record_id",
    measurement_date_col: str = "measurement_date",
    body_weight_col: str = "weight_kg",) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Loads, merges, and prepares longitudinal measurement trajectories and cross-sectional
    cohort outcome data with cluster labels.

    Parameters:
    -----------
    cluster_db_path : str
        Path to SQLite database containing cluster assignments.
    measurements_db_path : Optional[str]
        Path to SQLite database containing measurements and outcomes (defaults to cluster_db_path).
    cluster_table : str
        Table name containing cluster labels (default: 'jaccard_gower_cluster_labels').
    measurements_table : str
        Table name containing repeated weight measurements (default: 'measurements_p1').
    cohort_table : str
        Table name containing prospective clinical outcomes (default: 'timetoevent_eb_wgc_compl').
    cluster_column : Optional[str]
        Explicit cluster column name (inferred if None).
    weight : str
        Distance weighting scheme (default: 'wgc07_eb03').
    algorithm : str
        Clustering algorithm ('pam' or 'hclust_complete').
    k : int
        Number of clusters (default: 7).
    cutoff_days : Optional[int]
        Maximum follow-up days to retain (e.g. 365, or None for full timespan).
    patient_id_col : str
        Patient ID column name (default: 'patient_id').
    medical_record_id_col : str
        Medical record ID column name (default: 'medical_record_id').
    measurement_date_col : str
        Date of measurement column name (default: 'measurement_date').
    body_weight_col : str
        Weight in kg column name (default: 'weight_kg').

    Returns:
    --------
    Tuple[pd.DataFrame, pd.DataFrame]:
        - trajectory_df: Longitudinal repeated measurements with 'days_from_baseline' and 'cluster_id'.
        - cohort_df: Cross-sectional patient cohort with outcomes and 'cluster_id'.
    """
    cluster_db = _resolve_path(cluster_db_path)
    meas_db = _resolve_path(measurements_db_path or cluster_db_path)

    print("\n" + "=" * 80)
    print("LOADING & PREPARING LONGITUDINAL TRAJECTORY & OUTCOME COHORT")
    print("=" * 80)
    print(f"Cluster Database:      {cluster_db}")
    print(f"Measurements Database: {meas_db}")
    print(f"Clustering Scheme:     Algorithm={algorithm}, Weight={weight}, k={k}")

    # 1. Load Cluster Labels
    with sqlite3.connect(cluster_db) as conn:
        label_cols = [r[1] for r in conn.execute(f"PRAGMA table_info(`{cluster_table}`)").fetchall()]
        if cluster_column is None:
            cluster_column = resolve_cluster_column_name(
                weight=weight, algorithm=algorithm, k=k, available_columns=label_cols
            )
        print(f"  ✓ Resolved Cluster Column: '{cluster_column}'")

        query_labels = (
            f"SELECT `{patient_id_col}`, `{medical_record_id_col}`, `{cluster_column}` AS cluster_id "
            f"FROM `{cluster_table}` WHERE `{cluster_column}` IS NOT NULL AND `{cluster_column}` != -1"
        )
        labels_df = pd.read_sql_query(query_labels, conn)
    labels_df["cluster_id"] = labels_df["cluster_id"].astype(int)
    print(f"  ✓ Loaded {len(labels_df)} valid patient cluster assignments across {labels_df['cluster_id'].nunique()} clusters.")

    # 2. Load Patient Cross-Sectional Outcome Cohort
    with sqlite3.connect(meas_db) as conn:
        cohort_raw = pd.read_sql_query(f"SELECT * FROM `{cohort_table}`", conn)
    cohort_df = pd.merge(
        cohort_raw,
        labels_df[[patient_id_col, medical_record_id_col, "cluster_id"]],
        on=[patient_id_col, medical_record_id_col],
        how="inner",
    )
    print(f"  ✓ Merged Cross-Sectional Cohort: {len(cohort_df)} patients.")

    # 3. Load Longitudinal Repeated Measurements
    with sqlite3.connect(meas_db) as conn:
        labels_df.to_sql("temp_cluster_patients", conn, if_exists="replace", index=False)
        query_meas = f"""
            SELECT m.`{patient_id_col}`, m.`{medical_record_id_col}`,
                   m.`{measurement_date_col}`, m.`{body_weight_col}`
            FROM `{measurements_table}` m
            JOIN temp_cluster_patients tcp
              ON m.`{patient_id_col}` = tcp.`{patient_id_col}`
             AND m.`{medical_record_id_col}` = tcp.`{medical_record_id_col}`
            WHERE m.`{body_weight_col}` IS NOT NULL AND m.`{body_weight_col}` > 20
            ORDER BY m.`{patient_id_col}`, m.`{medical_record_id_col}`, m.`{measurement_date_col}`
        """
        meas_df = pd.read_sql_query(query_meas, conn)

    # 4. Calculate Days from Baseline
    meas_df[measurement_date_col] = pd.to_datetime(meas_df[measurement_date_col])
    meas_df["days_from_baseline"] = (
        meas_df.groupby([patient_id_col, medical_record_id_col])[measurement_date_col]
        .transform(lambda x: (x - x.min()).dt.days)
    )

    # 5. Merge Measurements with Cluster Labels and Baseline Covariates
    covariate_cols = [c for c in ["age", "sex_f", "baseline_bmi", "baseline_weight_kg"] if c in cohort_df.columns]
    covariates_df = cohort_df[[patient_id_col, medical_record_id_col, "cluster_id"] + covariate_cols].drop_duplicates()

    trajectory_df = pd.merge(
        meas_df,
        covariates_df,
        on=[patient_id_col, medical_record_id_col],
        how="inner",
    )

    # 5b. Compute Patient Baseline Weight & Percentage Weight Loss per Measurement
    first_weight = (
        trajectory_df.sort_values(["days_from_baseline", measurement_date_col])
        .groupby([patient_id_col, medical_record_id_col])[body_weight_col]
        .transform("first")
    )
    trajectory_df["baseline_weight_measured"] = first_weight
    trajectory_df["weight_loss_pct"] = (
        (trajectory_df[body_weight_col] - first_weight) / first_weight * 100.0
    )

    # 5c. Compute True Untruncated Follow-Up Duration per Patient BEFORE Cutoff Filtering
    # Calculating total follow-up prior to cutoff_days ensures retention tables, mean/median
    # follow-up metrics, and solid-to-dashed boundaries remain identical across all cutoffs.
    trajectory_df["true_followup_days"] = (
        trajectory_df.groupby([patient_id_col, medical_record_id_col])["days_from_baseline"]
        .transform("max")
    )
    pt_true_fu = trajectory_df.groupby([patient_id_col, medical_record_id_col])["true_followup_days"].first()
    print(
        f"  ✓ Computed Untruncated Follow-Up (n={len(pt_true_fu)} records): "
        f"Mean = {pt_true_fu.mean():.1f} d | Median = {pt_true_fu.median():.1f} d | Max = {pt_true_fu.max():.0f} d"
    )

    # 6. Optional Time Cutoff Filtering
    if cutoff_days is not None:
        raw_count = len(trajectory_df)
        trajectory_df = trajectory_df[trajectory_df["days_from_baseline"] <= cutoff_days].copy()
        print(f"  ✓ Applied {cutoff_days}-day cutoff: {len(trajectory_df)} rows retained (from {raw_count}).")

    print(f"  ✓ Prepared Trajectory Dataset: {len(trajectory_df)} measurements for {trajectory_df[patient_id_col].nunique()} patients.")
    print("=" * 80 + "\n")

    return trajectory_df, cohort_df


# =============================================================================
# PART 1: RAW TRAJECTORY SPAGHETTI PLOTS (LENGTH-ADJUSTED & LOWESS SMOOTHED)
# =============================================================================

def _plot_trajectory_panel(
    ax: plt.Axes,
    sub_df: pd.DataFrame,
    title: str,
    color: str,
    smoothing_frac: float = 0.3,
    patient_id_col: str = "patient_id",
    medical_record_id_col: str = "medical_record_id",
    body_weight_col: str = "weight_kg",
    use_pct: bool = True,
) -> Tuple[float, float, Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Internal helper to render individual faint lines and a length-adjusted LOWESS smoothed mean.
    Solid line is plotted up to untruncated mean follow-up duration; dashed line beyond mean
    follow-up; a black dot marker indicates untruncated median follow-up duration.
    """
    n_trajectories = sub_df[[patient_id_col, medical_record_id_col]].drop_duplicates().shape[0]

    y_col = "weight_loss_pct" if (use_pct and "weight_loss_pct" in sub_df.columns) else body_weight_col
    unit_str = "%" if y_col == "weight_loss_pct" else " kg"
    ylabel = "Weight Loss (%)" if y_col == "weight_loss_pct" else "Body Weight (kg)"

    # 1. Plot individual patient trajectories
    for _, grp in sub_df.groupby([patient_id_col, medical_record_id_col]):
        ax.plot(
            grp["days_from_baseline"],
            grp[y_col],
            alpha=0.35,
            linewidth=1.0,
            color=color if color != "red" else NEUTRAL_GRAY,
        )

    # 2. Compute untruncated follow-up duration (mean & median) and total weight delta
    followup_times = _extract_patient_followup_series(
        df=sub_df,
        group_cols=[patient_id_col, medical_record_id_col],
        days_col="days_from_baseline",
        true_followup_col="true_followup_days",
    )
    mean_followup = float(followup_times.mean()) if len(followup_times) > 0 else 0.0
    median_followup = float(followup_times.median()) if len(followup_times) > 0 else 0.0

    if y_col == "weight_loss_pct":
        # In percentage mode, baseline is 0%, so delta is final observed percentage
        deltas = sub_df.groupby([patient_id_col, medical_record_id_col])[y_col].last()
    else:
        deltas = sub_df.groupby([patient_id_col, medical_record_id_col])[y_col].apply(
            lambda x: x.iloc[-1] - x.iloc[0] if len(x) > 1 else 0.0
        )
    avg_delta = float(deltas.mean()) if len(deltas) > 0 else 0.0

    # 3. Compute Daily Aggregations and LOWESS Smoothed Mean
    daily_stats = (
        sub_df.groupby("days_from_baseline")[y_col]
        .agg(["mean", "count", "std"])
        .reset_index()
    )
    daily_stats["sem"] = daily_stats["std"] / np.sqrt(daily_stats["count"])

    smoothed, sem_smooth_full = None, None
    if len(daily_stats) > 3:
        smoothed = sm.nonparametric.lowess(
            daily_stats["mean"],
            daily_stats["days_from_baseline"],
            frac=smoothing_frac,
            return_sorted=True,
        )
        sem_smooth_full = sm.nonparametric.lowess(
            daily_stats["sem"].fillna(0),
            daily_stats["days_from_baseline"],
            frac=smoothing_frac,
            return_sorted=False,
        )

        # Split into solid (<= untruncated mean follow-up) and dashed (> mean follow-up) portions
        mask_solid = smoothed[:, 0] <= mean_followup
        mask_dashed = smoothed[:, 0] > mean_followup

        x_solid, y_solid = smoothed[:, 0][mask_solid], smoothed[:, 1][mask_solid]
        sem_solid = sem_smooth_full[mask_solid]

        x_dashed, y_dashed = smoothed[:, 0][mask_dashed], smoothed[:, 1][mask_dashed]
        sem_dashed = sem_smooth_full[mask_dashed]

        # Seamlessly anchor dashed start to the last solid point to avoid visual breaks
        if len(x_solid) > 0 and len(x_dashed) > 0:
            x_dashed = np.concatenate([[x_solid[-1]], x_dashed])
            y_dashed = np.concatenate([[y_solid[-1]], y_dashed])
            sem_dashed = np.concatenate([[sem_solid[-1]], sem_dashed])

        # Draw solid line with 95% CI using cluster-specific color
        line_color = color
        ax.plot(x_solid, y_solid, color=line_color, linewidth=2.8, label="Smoothed Mean", zorder=3)
        ax.fill_between(
            x_solid,
            y_solid - 1.96 * sem_solid,
            y_solid + 1.96 * sem_solid,
            color=line_color,
            alpha=0.25,
            label="95% CI",
            zorder=2,
        )

        # Draw dashed line beyond untruncated mean follow-up
        if len(x_dashed) > 0:
            ax.plot(x_dashed, y_dashed, color=line_color, linewidth=2.8, linestyle="--", zorder=3)
            ax.fill_between(
                x_dashed,
                y_dashed - 1.96 * sem_dashed,
                y_dashed + 1.96 * sem_dashed,
                color=line_color,
                alpha=0.15,
                zorder=1,
            )

        # Place black dot marker at untruncated median follow-up if within plotted x-range
        if smoothed[:, 0].min() <= median_followup <= smoothed[:, 0].max():
            y_at_median = float(np.interp(median_followup, smoothed[:, 0], smoothed[:, 1]))
            ax.plot(
                median_followup,
                y_at_median,
                marker="o",
                markersize=6.0,
                color="#111111",
                markeredgecolor="#ffffff",
                markeredgewidth=0.9,
                linestyle="None",
                label="Median Follow-up",
                zorder=5,
            )

    # Reference clinical thresholds for percentage weight loss
    if y_col == "weight_loss_pct":
        ax.axhline(0, color="#666666", linestyle="-", linewidth=0.8, alpha=0.6)
        ax.axhline(-5, color="#888888", linestyle="--", linewidth=0.7, alpha=0.5)
        ax.axhline(-10, color="#888888", linestyle=":", linewidth=0.7, alpha=0.5)

    ax.set_title(
        f"{title} (n={n_trajectories})\n"
        f"Avg Δ: {avg_delta:+.1f}{unit_str} | Follow-up Mean: {mean_followup:.0f} d, Med: {median_followup:.0f} d",
        fontsize=12.5,
        fontweight="bold",
    )
    ax.set_xlabel("Days from Baseline", fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.tick_params(axis="both", labelsize=11)
    ax.legend(loc="upper right", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.5)

    return mean_followup, median_followup, smoothed, sem_smooth_full


def plot_cluster_spaghetti(
    trajectory_df: pd.DataFrame,
    output_filepath: Optional[str] = None,
    output_dir: Optional[str] = None,
    cluster_config_path: Optional[Union[str, Dict]] = None,
    smoothing_frac: float = 0.3,
    title_suffix: str = "",
    figsize: Tuple[int, int] = (20, 12),
    use_pct: bool = True,
    patient_id_col: str = "patient_id",
    medical_record_id_col: str = "medical_record_id",
    body_weight_col: str = "weight_kg",
    show_n_in_observation: bool = True,
    dpi: int = 600,
    save_svg: bool = True,
) -> plt.Figure:
    """
    Renders multi-panel length-adjusted spaghetti plots for the whole population,
    individual clusters, and a consolidated overlay comparison panel.

    Parameters:
    -----------
    trajectory_df : pd.DataFrame
        Longitudinal trajectory DataFrame.
    output_filepath : Optional[str]
        Exact path to save the generated figure PNG.
    output_dir : Optional[str]
        Directory to save figure if output_filepath is not given.
    cluster_config_path : Optional[Union[str, Dict]]
        Config mapping cluster IDs to custom titles and colors.
    smoothing_frac : float
        LOWESS smoothing fraction parameter (default: 0.3).
    title_suffix : str
        Additional suffix for the figure super-title.
    figsize : Tuple[int, int]
        Overall figure size (width, height).
    use_pct : bool
        If True, plots percentage weight loss (%) relative to baseline (default: True).
        If False, plots absolute body weight in kg.
    patient_id_col : str
        Patient ID column name (default: 'patient_id').
    medical_record_id_col : str
        Medical record ID column name (default: 'medical_record_id').
    body_weight_col : str
        Weight column in kg (default: 'weight_kg').

    Returns:
    --------
    plt.Figure: The rendered matplotlib figure object.
    """
    _apply_publication_style()
    # Ensure weight_loss_pct column exists if use_pct is True
    if use_pct and "weight_loss_pct" not in trajectory_df.columns:
        first_w = (
            trajectory_df.sort_values("days_from_baseline")
            .groupby([patient_id_col, medical_record_id_col])[body_weight_col]
            .transform("first")
        )
        trajectory_df["weight_loss_pct"] = (
            (trajectory_df[body_weight_col] - first_w) / first_w * 100.0
        )

    y_col = "weight_loss_pct" if (use_pct and "weight_loss_pct" in trajectory_df.columns) else body_weight_col
    ylabel = "Weight Loss (%)" if y_col == "weight_loss_pct" else "Body Weight (kg)"

    cluster_config = load_cluster_config(cluster_config_path)
    clusters = sorted(trajectory_df["cluster_id"].unique())

    # Calculate grid dimensions: Panel 0 (Population) + K Clusters + Overlay Panel
    n_panels = len(clusters) + 2
    n_cols = min(3, len(clusters) + 1)
    n_rows = int(np.ceil(n_panels / n_cols))

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(figsize[0], (figsize[1] / 3) * n_rows),
        sharey=True,
        sharex=True,
        squeeze=False,
    )
    axes_flat = axes.flatten()

    print(f"\n[Spaghetti Plot] Rendering {n_panels}-panel trajectory overview ({len(clusters)} clusters + population + overlay, {ylabel})...")

    # Panel 0: Whole Population
    pop_followup, pop_median_fu, pop_smoothed, pop_sem = _plot_trajectory_panel(
        ax=axes_flat[0],
        sub_df=trajectory_df,
        title="Whole Population",
        color=POPULATION_COLOR,
        smoothing_frac=smoothing_frac,
        patient_id_col=patient_id_col,
        medical_record_id_col=medical_record_id_col,
        body_weight_col=body_weight_col,
        use_pct=use_pct,
    )

    # Panels 1..K: Individual Clusters
    cluster_followups: Dict[int, float] = {}
    cluster_median_followups: Dict[int, float] = {}
    for idx, cid in enumerate(clusters):
        c_label = get_cluster_label(cid, cluster_config)
        c_color = get_cluster_color(cid, cluster_config)
        c_data = trajectory_df[trajectory_df["cluster_id"] == cid]

        followup, med_followup, _, _ = _plot_trajectory_panel(
            ax=axes_flat[idx + 1],
            sub_df=c_data,
            title=c_label,
            color=c_color,
            smoothing_frac=smoothing_frac,
            patient_id_col=patient_id_col,
            medical_record_id_col=medical_record_id_col,
            body_weight_col=body_weight_col,
            use_pct=use_pct,
        )
        cluster_followups[cid] = followup
        cluster_median_followups[cid] = med_followup

    # Final Panel: Overlay of Smoothed Mean Curves
    overlay_ax = axes_flat[len(clusters) + 1]
    overlay_ax.set_title("Overlay of Smoothed Mean Trajectories", fontsize=13.5, fontweight="bold")

    # Reference clinical thresholds on overlay
    if y_col == "weight_loss_pct":
        overlay_ax.axhline(0, color="#666666", linestyle="-", linewidth=0.8, alpha=0.6)
        overlay_ax.axhline(-5, color="#888888", linestyle="--", linewidth=0.7, alpha=0.5)
        overlay_ax.axhline(-10, color="#888888", linestyle=":", linewidth=0.7, alpha=0.5)

    any_overlay_median = False

    # Draw population line on overlay
    if pop_smoothed is not None:
        mask_solid_pop = pop_smoothed[:, 0] <= pop_followup
        mask_dashed_pop = pop_smoothed[:, 0] > pop_followup
        x_sp, y_sp = pop_smoothed[:, 0][mask_solid_pop], pop_smoothed[:, 1][mask_solid_pop]
        x_dp, y_dp = pop_smoothed[:, 0][mask_dashed_pop], pop_smoothed[:, 1][mask_dashed_pop]
        if len(x_sp) > 0 and len(x_dp) > 0:
            x_dp = np.concatenate([[x_sp[-1]], x_dp])
            y_dp = np.concatenate([[y_sp[-1]], y_dp])

        overlay_ax.plot(
            x_sp,
            y_sp,
            color=POPULATION_COLOR,
            linewidth=3.0,
            linestyle="--",
            label="Population Benchmark",
            zorder=3,
        )
        if len(x_dp) > 0:
            overlay_ax.plot(
                x_dp,
                y_dp,
                color=POPULATION_COLOR,
                linewidth=1.8,
                linestyle=":",
                zorder=3,
            )
        if pop_smoothed[:, 0].min() <= pop_median_fu <= pop_smoothed[:, 0].max():
            y_pop_med = float(np.interp(pop_median_fu, pop_smoothed[:, 0], pop_smoothed[:, 1]))
            overlay_ax.plot(
                pop_median_fu,
                y_pop_med,
                marker="o",
                markersize=5.5,
                color="#111111",
                markeredgecolor="#ffffff",
                markeredgewidth=0.9,
                linestyle="None",
                zorder=5,
            )
            any_overlay_median = True

    # Draw each cluster trajectory on overlay
    for cid in clusters:
        c_label = get_cluster_label(cid, cluster_config)
        c_color = get_cluster_color(cid, cluster_config)
        c_data = trajectory_df[trajectory_df["cluster_id"] == cid]

        daily = c_data.groupby("days_from_baseline")[y_col].agg(["mean"]).reset_index()
        if len(daily) > 3:
            c_smoothed = sm.nonparametric.lowess(
                daily["mean"],
                daily["days_from_baseline"],
                frac=smoothing_frac,
                return_sorted=True,
            )
            mask_solid = c_smoothed[:, 0] <= cluster_followups[cid]
            mask_dashed = c_smoothed[:, 0] > cluster_followups[cid]
            x_sc, y_sc = c_smoothed[:, 0][mask_solid], c_smoothed[:, 1][mask_solid]
            x_dc, y_dc = c_smoothed[:, 0][mask_dashed], c_smoothed[:, 1][mask_dashed]
            if len(x_sc) > 0 and len(x_dc) > 0:
                x_dc = np.concatenate([[x_sc[-1]], x_dc])
                y_dc = np.concatenate([[y_sc[-1]], y_dc])

            overlay_ax.plot(
                x_sc,
                y_sc,
                color=c_color,
                linewidth=2.5,
                label=c_label,
                zorder=3,
            )
            if len(x_dc) > 0:
                overlay_ax.plot(
                    x_dc,
                    y_dc,
                    color=c_color,
                    linewidth=2.5,
                    linestyle="--",
                    zorder=3,
                )

            c_med = cluster_median_followups[cid]
            if c_smoothed[:, 0].min() <= c_med <= c_smoothed[:, 0].max():
                y_c_med = float(np.interp(c_med, c_smoothed[:, 0], c_smoothed[:, 1]))
                overlay_ax.plot(
                    c_med,
                    y_c_med,
                    marker="o",
                    markersize=5.5,
                    color="#111111",
                    markeredgecolor="#ffffff",
                    markeredgewidth=0.9,
                    linestyle="None",
                    zorder=5,
                )
                any_overlay_median = True

    if any_overlay_median:
        overlay_ax.plot(
            [],
            [],
            marker="o",
            markersize=5.5,
            color="#111111",
            markeredgecolor="#ffffff",
            markeredgewidth=0.9,
            linestyle="None",
            label="Median Follow-up",
        )

    overlay_ax.set_xlabel("Days from Baseline", fontsize=12)
    overlay_ax.set_ylabel(ylabel, fontsize=12)
    overlay_ax.tick_params(axis="both", labelsize=11)
    overlay_ax.legend(loc="upper right", fontsize=10)
    overlay_ax.grid(True, linestyle="--", alpha=0.5)

    # Apply standardized 30-day (monthly) x-axis grid steps across all active panels
    day_ticks = _compute_30day_ticks(float(trajectory_df["days_from_baseline"].max()), step=30)
    x_pad = max(3.0, float(day_ticks[-1]) * 0.03)
    for ax_panel in axes_flat[: n_panels]:
        ax_panel.set_xticks(day_ticks)
        ax_panel.set_xlim(-x_pad, float(day_ticks[-1]) + x_pad)

    # Ensure bottom-most active panels above empty slots still show x-axis tick labels
    n_empty = (n_rows * n_cols) - n_panels
    if n_empty >= 1 and n_rows >= 2:
        start_empty_col = n_cols - n_empty
        for col_idx in range(start_empty_col, n_cols):
            above_idx = (n_rows - 2) * n_cols + col_idx
            if above_idx < n_panels:
                axes_flat[above_idx].tick_params(axis="x", labelbottom=True)

    spaghetti_note = (
        "Note: Solid lines show LOWESS smoothed means up to untruncated mean follow-up; "
        "dashed lines indicate post-mean follow-up;\n"
        "black dots mark untruncated median follow-up; shaded bands represent ±1.96 × SEM."
    )

    # Place untruncated 'In observation, n (%)' table + explanatory Note in empty trailing panel(s)
    if show_n_in_observation and n_empty >= 1:
        gs = axes[0, 0].get_gridspec()
        for i in range(n_panels, len(axes_flat)):
            axes_flat[i].remove()

        start_empty_col = n_cols - n_empty
        ax_info = fig.add_subplot(gs[n_rows - 1, start_empty_col:])
        ax_info.set_xlim(0.0, 1.0)
        ax_info.set_ylim(0.0, 1.0)
        for spine in ax_info.spines.values():
            spine.set_visible(False)
        ax_info.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
        ax_info.grid(False)
        ax_info.set_facecolor("none")

        obs_table_df = compute_patients_in_observation_table(
            df_model=trajectory_df,
            timepoints=day_ticks,
            cluster_col="cluster_id",
            patient_id_col=medical_record_id_col,
            days_col="days_from_baseline",
            true_followup_col="true_followup_days",
            cluster_config=cluster_config,
            include_overall=True,
        )

        # Panel title & column header layout scaled gracefully to available width
        n_cols_tbl = len(day_ticks)
        font_hdr = 12.0 if n_empty >= 2 and n_cols_tbl <= 8 else 10.5
        font_cell = 11.5 if n_empty >= 2 and n_cols_tbl <= 8 else 9.5

        ax_info.text(
            0.02,
            0.94,
            "Patients in observation, n (%)  [untruncated total follow-up]",
            ha="left",
            va="top",
            fontsize=font_hdr + 1.0,
            fontweight="bold",
            color="#222222",
        )

        # Evenly space monthly day columns from x = 0.22 to x = 0.96
        x_positions = np.linspace(0.22, 0.96, n_cols_tbl) if n_cols_tbl > 1 else np.array([0.50])
        y_header = 0.82
        ax_info.text(0.02, y_header, "Group", ha="left", va="center", fontsize=font_hdr, fontweight="bold", color="#222222")
        for x_pos, t_day in zip(x_positions, day_ticks):
            ax_info.text(
                float(x_pos),
                y_header,
                f"Day {int(t_day)}",
                ha="center",
                va="center",
                fontsize=font_hdr,
                fontweight="bold",
                color="#222222",
            )
        ax_info.plot([0.01, 0.99], [0.77, 0.77], color="#aaaaaa", linewidth=1.0)

        # Render Overall + per-cluster rows colored by cluster palette
        n_tbl_rows = len(obs_table_df)
        y_rows = np.linspace(0.70, 0.27, n_tbl_rows) if n_tbl_rows > 1 else np.array([0.55])
        for r_idx, (_, row) in enumerate(obs_table_df.iterrows()):
            y_r = float(y_rows[r_idx])
            r_color = row["color"]
            r_label = row["group_label"]
            is_overall = (row["group_id"] == "overall")

            ax_info.text(
                0.02,
                y_r,
                r_label,
                ha="left",
                va="center",
                fontsize=font_cell,
                fontweight="bold",
                color=r_color,
            )
            for x_pos, t_day in zip(x_positions, day_ticks):
                ax_info.text(
                    float(x_pos),
                    y_r,
                    row[f"Day {int(t_day)}"],
                    ha="center",
                    va="center",
                    fontsize=font_cell,
                    fontweight="bold" if is_overall else "normal",
                    color=r_color,
                )
            if is_overall and n_tbl_rows > 1:
                y_div = 0.5 * (y_rows[0] + y_rows[1])
                ax_info.plot([0.01, 0.99], [y_div, y_div], color="#dddddd", linewidth=0.9)

        # Render boxed explanatory Note cleanly below the table inside the merged panel
        ax_info.text(
            0.02,
            0.04,
            spaghetti_note,
            ha="left",
            va="bottom",
            fontsize=10.5 if n_empty >= 2 else 9.5,
            fontstyle="italic",
            color="#333333",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#ffffff", edgecolor="#cccccc", alpha=0.95),
        )
    else:
        # Hide any unused subplots and place Note along figure bottom
        for i in range(n_panels, len(axes_flat)):
            axes_flat[i].set_visible(False)
        fig.text(
            0.5,
            0.008,
            spaghetti_note.replace("\n", " "),
            ha="center",
            va="bottom",
            fontsize=11.0,
            fontstyle="italic",
            color="#333333",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#ffffff", edgecolor="#cccccc", alpha=0.92),
        )

    metric_name = "Percentage Weight Loss" if y_col == "weight_loss_pct" else "Weight Loss"
    fig.suptitle(
        f"{metric_name} trajectories by cluster {title_suffix}".strip(),
        fontsize=18,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0.04 if (not show_n_in_observation or n_empty == 0) else 0.02, 1, 0.96])

    # Save figure if path specified
    dest_path = output_filepath
    if dest_path is None and output_dir is not None:
        dest_path = os.path.join(_resolve_path(output_dir), f"spaghetti_trajectories_{title_suffix.strip(' ()')}.png")

    if dest_path is not None:
        _save_publication_figure(
            fig=fig,
            dest_path=dest_path,
            label="Spaghetti Trajectory Figure",
            dpi=dpi,
            save_svg=save_svg,
        )

    return fig


# =============================================================================
# PART 1B: CLUSTER-BASED NADIR & WEIGHT REGAIN ANALYSIS
# =============================================================================

def compute_nadir_weight_loss_metrics(
    trajectory_df: pd.DataFrame,
    cluster_col: str = "cluster_id",
    patient_id_col: str = "patient_id",
    medical_record_id_col: str = "medical_record_id",
    body_weight_col: str = "weight_kg",
    days_col: str = "days_from_baseline",
    cluster_config_path: Optional[Union[str, Dict]] = None,
    fdr_adjust: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Computes patient-level nadir and weight regain metrics and performs a statistical
    comparison across behavioral phenotype clusters.

    Scientific Task & Clinical Rationale:
    -------------------------------------
    Weight loss trajectories in clinical cohorts generally exhibit three dynamic phases:
      1. Maximum Weight Loss (%): Initial baseline to lowest achieved body weight (nadir).
         Formula: ((W_nadir - W_baseline) / W_baseline) * 100
      2. Weight Regain (%): Percentage weight recidivism from nadir to final follow-up.
         Formula: ((W_final - W_nadir) / W_nadir) * 100
      3. Total Weight Loss (%): Overall net change from baseline to final follow-up.
         Formula: ((W_final - W_baseline) / W_baseline) * 100

    This function tests between-cluster differences using:
      - One-way ANOVA (parametric F-test for differences in cluster means)
      - Kruskal-Wallis test (non-parametric rank-sum test for differences in cluster medians)

    Parameters:
    -----------
    trajectory_df : pd.DataFrame
        Longitudinal measurements containing patient identifiers, cluster assignments,
        days from baseline, and body weight.
    cluster_col : str
        Column containing cluster labels (default: 'cluster_id').
    patient_id_col : str
        Patient identifier column.
    medical_record_id_col : str
        Medical record identifier column.
    body_weight_col : str
        Body weight in kg column.
    days_col : str
        Days from baseline column.
    cluster_config_path : Optional[Union[str, Dict]]
        Path or dictionary mapping cluster IDs to names/colors.

    Returns:
    --------
    Tuple[pd.DataFrame, pd.DataFrame]:
        - summary_df: Consolidated comparison table across clusters with p-values.
        - patient_df: Patient-level dataset containing computed nadir and regain metrics.
    """
    cluster_config = load_cluster_config(cluster_config_path)

    # 1. Sort observations chronologically per patient
    sorted_df = trajectory_df.sort_values(
        [patient_id_col, medical_record_id_col, days_col]
    )

    # 2. Extract baseline, nadir, and final weights per patient
    patient_records = []
    for (pid, mid), grp in sorted_df.groupby([patient_id_col, medical_record_id_col]):
        cid = grp[cluster_col].iloc[0]
        w_bl = grp[body_weight_col].iloc[0]
        w_nadir = grp[body_weight_col].min()
        w_final = grp[body_weight_col].iloc[-1]

        max_wl = ((w_nadir - w_bl) / w_bl) * 100.0 if w_bl > 0 else np.nan
        regain = ((w_final - w_nadir) / w_nadir) * 100.0 if w_nadir > 0 else np.nan
        total_wl = ((w_final - w_bl) / w_bl) * 100.0 if w_bl > 0 else np.nan

        patient_records.append({
            patient_id_col: pid,
            medical_record_id_col: mid,
            cluster_col: cid,
            "max_wl_%": max_wl,
            "regain_%": regain,
            "total_wl_%": total_wl,
        })

    patient_df = pd.DataFrame(patient_records)
    clusters = sorted(patient_df[cluster_col].unique())

    metrics_meta = [
        {"id": "max_wl_%", "name": "Max Weight Loss (%) [Baseline to Nadir]"},
        {"id": "regain_%", "name": "Weight Regain (%) [Nadir to Final]"},
        {"id": "total_wl_%", "name": "Total Weight Loss (%) [Baseline to Final]"},
    ]

    summary_rows = []
    raw_anova_ps = []
    raw_kw_ps = []
    for m in metrics_meta:
        m_id = m["id"]
        row: Dict[str, Any] = {"Metric": m["name"]}

        # Whole population summary
        pop_vals = patient_df[m_id].dropna()
        row["Whole Population"] = f"{pop_vals.mean():+.2f}% (+/-{pop_vals.std():.2f}%)"

        # Per-cluster summary
        cluster_groups = []
        for cid in clusters:
            c_label = get_cluster_label(cid, cluster_config)
            c_vals = patient_df.loc[patient_df[cluster_col] == cid, m_id].dropna()
            cluster_groups.append(c_vals.values)
            row[f"{c_label} (n={len(c_vals)})"] = f"{c_vals.mean():+.2f}% (+/-{c_vals.std():.2f}%)"

        # Statistical tests across clusters
        valid_groups = [g for g in cluster_groups if len(g) > 0]
        f_p, kw_p = np.nan, np.nan
        if len(valid_groups) > 1:
            try:
                _, f_p = stats.f_oneway(*valid_groups)
                _, kw_p = stats.kruskal(*valid_groups)
            except Exception:
                f_p, kw_p = np.nan, np.nan

        raw_anova_ps.append(f_p)
        raw_kw_ps.append(kw_p)
        summary_rows.append(row)

    # Apply Benjamini-Hochberg FDR adjustment across the 3 evaluated nadir/regain metrics if enabled
    adj_anova_ps = _apply_fdr_bh(raw_anova_ps) if fdr_adjust else np.asarray(raw_anova_ps, dtype=float)
    adj_kw_ps = _apply_fdr_bh(raw_kw_ps) if fdr_adjust else np.asarray(raw_kw_ps, dtype=float)
    anova_col = "ANOVA p-val (FDR)" if fdr_adjust else "ANOVA p-val"
    kw_col = "Kruskal p-val (FDR)" if fdr_adjust else "Kruskal p-val"

    for i, row in enumerate(summary_rows):
        row[anova_col] = f"{adj_anova_ps[i]:.4f}" if pd.notna(adj_anova_ps[i]) else "N/A"
        row[kw_col] = f"{adj_kw_ps[i]:.4f}" if pd.notna(adj_kw_ps[i]) else "N/A"

    summary_df = pd.DataFrame(summary_rows)

    # 3. Print clean diagnostics summary table
    print("\n" + "=" * 80)
    print("CLUSTER-BASED NADIR & WEIGHT REGAIN STATISTICAL COMPARISON")
    print("=" * 80)
    print(f"Cohort Size:        {len(patient_df)} patients across {len(clusters)} clusters")
    print("Metrics Evaluated:  Max Weight Loss (%), Weight Regain (%), Total Weight Loss (%)")
    p_adj_note = " | Multiple Testing: BH-FDR across 3 metrics" if fdr_adjust else " | Unadjusted p-values"
    print(f"Statistical Tests:  One-way ANOVA (F-test) & Kruskal-Wallis (H-test){p_adj_note}")
    print("=" * 80)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 1000)
    print(summary_df.to_string(index=False))
    print("=" * 80 + "\n")

    return summary_df, patient_df


# =============================================================================
# PART 2: LINEAR MIXED-EFFECTS MODEL (LMM) FOR TRAJECTORY ESTIMATION
# =============================================================================

def fit_trajectory_mixed_model(
    trajectory_df: pd.DataFrame,
    use_deviation_coding: bool = True,
    reference_cluster: int = 0,
    adjust_for_covariates: bool = False,
    time_degree: int = 2,
    patient_id_col: str = "patient_id",
    medical_record_id_col: str = "medical_record_id",
    body_weight_col: str = "weight_kg",) -> Tuple[Any, pd.DataFrame]:
    """
    Fits a Linear Mixed-Effects Model (LMM) with non-linear spline time curves and random effects.

    Model Formula:
      weight_kg ~ cluster_term * bs(days_from_baseline, df=3, degree=2) [+ age + C(sex_f) + baseline_bmi]
      Random effects: ~days_from_baseline grouped by medical_record_id (patient level).

    Parameters:
    -----------
    trajectory_df : pd.DataFrame
        Longitudinal trajectory DataFrame.
    use_deviation_coding : bool
        If True, contrasts clusters against the grand mean (Sum coding).
        If False, uses reference coding against reference_cluster.
    reference_cluster : int
        Reference cluster index when use_deviation_coding=False.
    adjust_for_covariates : bool
        Whether to adjust for age, sex_f, and baseline_bmi.
    time_degree : int
        Polynomial degree for the time spline (default: 2, quadratic B-spline).
        Degree=2 with df=3 prevents runaway cubic tail extrapolations in sparse dropout clusters.

    Returns:
    --------
    Tuple[MixedLMResults, pd.DataFrame]:
        Fitted statsmodels MixedLMResults object and model-ready DataFrame.
    """
    df_model = trajectory_df.copy()
    df_model["cluster_id"] = pd.Categorical(df_model["cluster_id"])

    # Spline time curves:
    # In clinical cohorts with substantial attrition, cubic splines (degree=3) can extrapolate
    # violently in sparse clusters beyond the knot boundary. Quadratic B-splines (degree=2, df=3)
    # capture rapid early weight loss, nadir, and stabilization while maintaining numerical stability.
    if time_degree == 2:
        time_spline = f"patsy.bs(days_from_baseline, df=3, degree={time_degree})"
    else:
        unique_days = df_model["days_from_baseline"].unique()
        knots = np.quantile(unique_days, [0.25, 0.5, 0.75])
        time_spline = f"patsy.bs(days_from_baseline, knots={tuple(knots)}, degree={time_degree})"

    if use_deviation_coding:
        coding_str = "Deviation Coding (contrasts vs. Grand Mean)"
        cluster_term = "C(cluster_id, Sum)"
    else:
        coding_str = f"Reference Coding (vs. Cluster {reference_cluster + 1})"
        cats = sorted(df_model["cluster_id"].cat.categories)
        if reference_cluster in cats:
            cats.remove(reference_cluster)
            new_order = [reference_cluster] + cats
            df_model["cluster_id"] = df_model["cluster_id"].cat.reorder_categories(new_order, ordered=True)
        cluster_term = "cluster_id"

    formula = f"{body_weight_col} ~ {cluster_term} * {time_spline}"

    covariates_included = False
    if adjust_for_covariates:
        available_covs = [c for c in ["age", "sex_f", "baseline_bmi"] if c in df_model.columns]
        if available_covs:
            cov_terms = []
            for c in available_covs:
                cov_terms.append(f"C({c})" if c == "sex_f" else c)
            formula += " + " + " + ".join(cov_terms)
            covariates_included = True

    print("\n" + "-" * 80)
    print("FITTING LINEAR MIXED-EFFECTS MODEL (LMM)")
    print("-" * 80)
    print(f"Strategy:     {coding_str}")
    print(f"Formula:      {formula}")
    print(f"Grouping:     Random intercept & slope (time scaled to 30-day months) per '{medical_record_id_col}'")
    print(f"Covariates:   {'Adjusted (' + ', '.join(available_covs) + ')' if covariates_included else 'Unadjusted'}")
    print("Fitting model via two-stage Powell + L-BFGS optimizer (this may take a few moments)...")

    # Scale random-slope time to 30-day months (days / 30.0) for numerical conditioning of the
    # random-effects covariance matrix; this is mathematically equivalent to raw days.
    df_model["_re_time_months"] = df_model["days_from_baseline"] / 30.0

    re_structure = "RI+RS"
    rs_fallback_reason = "None (RI+RS converged cleanly)"
    try:
        # First attempt: Random intercept and random slope (RI+RS)
        model = smf.mixedlm(
            formula,
            data=df_model,
            groups=df_model[medical_record_id_col],
            re_formula="~_re_time_months",
        )
        result = model.fit(method=["powell", "lbfgs"], maxiter=500)

        # Diagnose exact covariance & convergence validity of the RI+RS fit
        is_cov_valid = False
        diag_reasons = []
        if not result.converged:
            diag_reasons.append("Powell+L-BFGS optimizer did not converge within maxiter=500")
        try:
            cov = result.cov_params()
            eigs = np.linalg.eigvals(cov)
            min_eig = float(np.min(np.real(eigs)))
            has_nan_bse = bool(np.any(np.isnan(result.bse)))
            if min_eig <= 0:
                diag_reasons.append(f"non-positive-definite covariance (min eigenvalue = {min_eig:.2e})")
            if has_nan_bse:
                diag_reasons.append("NaN standard errors")
            if hasattr(result, "cov_re") and result.cov_re is not None and result.cov_re.shape[0] >= 2:
                re_vals = np.asarray(result.cov_re, dtype=float)
                slope_var = float(re_vals[1, 1])
                if slope_var < 1e-8:
                    diag_reasons.append(f"boundary random-slope variance ({slope_var:.2e})")
            if min_eig > 0 and not has_nan_bse:
                is_cov_valid = True
        except Exception as cov_e:
            diag_reasons.append(f"covariance inspection failed ({cov_e})")
            is_cov_valid = False

        if not result.converged or not is_cov_valid:
            re_structure = "RI"
            rs_fallback_reason = "; ".join(diag_reasons) if diag_reasons else "singular/non-positive-definite covariance"
            print(f"  ⚠️ Random slope model rejected ({rs_fallback_reason}). Falling back to random intercept only (RI)...")
            model = smf.mixedlm(
                formula,
                data=df_model,
                groups=df_model[medical_record_id_col],
                re_formula="~1",
            )
            result = model.fit(method=["powell", "lbfgs"], maxiter=500)
    except Exception as e:
        re_structure = "RI"
        rs_fallback_reason = f"optimizer exception: {e}"
        print(f"  Note: Random slope optimization encountered: {e}. Falling back to random intercept only (RI)...")
        model = smf.mixedlm(
            formula,
            data=df_model,
            groups=df_model[medical_record_id_col],
            re_formula="~1",
        )
        result = model.fit(method=["powell", "lbfgs"], maxiter=500)

    # Persist exact random-effects specification on the result object for figures and tables
    result.random_effects_structure = re_structure
    result.rs_fallback_reason = rs_fallback_reason
    re_desc = "RI+RS (Random Intercept + Slope)" if re_structure == "RI+RS" else "RI (Random Intercept Only)"
    print(f"  ✓ LMM Fitting Complete! Structure: {re_desc} | Converged: {result.converged} | Log-Likelihood: {result.llf:.2f}")
    return result, df_model


def analyze_trajectory_mixed_model(
    lmm_result: Any,
    df_model: pd.DataFrame,
    use_deviation_coding: bool = True,
    reference_cluster: int = 0,
    patient_id_col: str = "medical_record_id",
    cluster_config_path: Optional[Union[str, Dict]] = None,
    body_weight_col: Optional[str] = None,
    fdr_adjust: bool = True,
) -> Dict[str, Any]:
    """
    Performs rigorous hypothesis testing on Linear Mixed-Effects Model (LMM) trajectories.

    Statistical Testing Strategy:
    -----------------------------
    1. Omnibus Trajectory Difference Test (Cluster x Time Spline Interaction):
       Joint Wald test across all interaction coefficients:
         H0: beta_{cluster x time} = 0
       Tests whether non-linear weight trajectories differ significantly across clusters.

    2. Omnibus Baseline Difference Test (Cluster Main Effects):
       Joint Wald test across cluster main effect coefficients:
         H0: beta_{cluster} = 0
       Tests whether baseline body weight differs significantly across clusters.

    3. Per-Cluster Trajectory Contrasts:
       - Deviation Coding (use_deviation_coding=True):
         Contrasts each cluster's trajectory shape against the grand mean population trajectory.
       - Reference Coding (use_deviation_coding=False):
         Contrasts each non-reference cluster against reference_cluster (e.g. Cluster 0).

    Parameters:
    -----------
    lmm_result : MixedLMResults
        Fitted MixedLM results object.
    df_model : pd.DataFrame
        DataFrame used to fit the model.
    use_deviation_coding : bool
        Whether deviation coding (Sum) or reference coding was used.
    reference_cluster : int
        Reference cluster index if reference coding was used.
    patient_id_col : str
        Column identifying individual patients (default: 'medical_record_id').
    cluster_config_path : Optional[Union[str, Dict]]
        Path to cluster config JSON or dictionary for human-readable labels.
    body_weight_col : Optional[str]
        Dependent variable column name ('weight_kg' or 'weight_loss_pct').
        If None, automatically inferred from model.

    Returns:
    --------
    Dict[str, Any]:
        Dictionary containing:
        - 'omnibus_trajectory': dict(chi2, df, p_value)
        - 'omnibus_baseline': dict(chi2, df, p_value)
        - 'cluster_contrasts_df': pd.DataFrame with per-cluster metrics & tests
    """
    if body_weight_col is None:
        endog = getattr(lmm_result.model, "endog_names", "")
        body_weight_col = endog if endog in df_model.columns else "weight_kg"

    is_pct = (body_weight_col == "weight_loss_pct")
    delta_col_name = "observed_mean_delta_%" if is_pct else "observed_mean_delta_kg"

    cluster_config = load_cluster_config(cluster_config_path)
    clusters = sorted(df_model["cluster_id"].unique())
    k = len(clusters)
    param_names = lmm_result.params.index.tolist()

    # 1. Omnibus Trajectory Test (Cluster x Time Spline interaction terms)
    inter_terms = [p for p in param_names if ":" in p and "patsy.bs" in p]
    if len(inter_terms) > 0:
        w_traj = lmm_result.wald_test(inter_terms)
        chi2_traj = float(np.squeeze(w_traj.statistic))
        df_traj = len(inter_terms)
        p_traj = float(w_traj.pvalue)
    else:
        chi2_traj, df_traj, p_traj = np.nan, 0, np.nan

    # 2. Omnibus Baseline Test (Cluster main terms)
    cluster_main = [p for p in param_names if "cluster_id" in p and ":" not in p]
    if len(cluster_main) > 0:
        w_base = lmm_result.wald_test(cluster_main)
        chi2_base = float(np.squeeze(w_base.statistic))
        df_base = len(cluster_main)
        p_base = float(w_base.pvalue)
    else:
        chi2_base, df_base, p_base = np.nan, 0, np.nan

    # Identify spline degrees from parameter names
    spline_indices = sorted(list(set([
        re.findall(r"patsy\.bs.*?\[(\d+)\]", t)[0]
        for t in inter_terms if re.search(r"patsy\.bs.*?\[(\d+)\]", t)
    ])))
    n_spline = len(spline_indices) if len(spline_indices) > 0 else 3

    # 3. Per-Cluster Trajectory Contrasts
    rows = []
    for cid in clusters:
        sub_c = df_model[df_model["cluster_id"].astype(str) == str(cid)]
        pt_fus = _extract_patient_followup_series(
            df=sub_c,
            group_cols=patient_id_col,
            days_col="days_from_baseline",
            true_followup_col="true_followup_days",
        )
        n_pts = len(pt_fus)
        mean_fu = float(pt_fus.mean()) if n_pts > 0 else np.nan
        median_fu = float(pt_fus.median()) if n_pts > 0 else np.nan

        # Observed weight change
        if is_pct and "weight_loss_pct" in sub_c.columns:
            delta_val = float(sub_c.sort_values("days_from_baseline").groupby(patient_id_col)["weight_loss_pct"].last().mean())
        else:
            bw_col = body_weight_col if body_weight_col in sub_c.columns else "weight_kg"
            w_first = sub_c.sort_values("days_from_baseline").groupby(patient_id_col)[bw_col].first().mean()
            w_last = sub_c.sort_values("days_from_baseline").groupby(patient_id_col)[bw_col].last().mean()
            delta_val = float(w_last - w_first) if (pd.notna(w_last) and pd.notna(w_first)) else np.nan

        c_label = get_cluster_label(cid, cluster_config)

        if use_deviation_coding:
            contrast_type = "vs. Grand Mean"
            if cid < k - 1:
                # Explicit level in Sum coding: trajectory interaction terms (df = n_spline)
                terms = [p for p in inter_terms if f"[S.{cid}]" in p]
                if terms:
                    w_c = lmm_result.wald_test(terms)
                    stat_c = float(np.squeeze(w_c.statistic))
                    pval_c = float(w_c.pvalue)
                else:
                    stat_c, pval_c = np.nan, np.nan

                # Per-cluster baseline main effect vs. grand mean (df = 1)
                b_terms = [p for p in cluster_main if f"[S.{cid}]" in p]
                if b_terms:
                    w_b = lmm_result.wald_test(b_terms)
                    stat_b = float(np.squeeze(w_b.statistic))
                    pval_b = float(w_b.pvalue)
                else:
                    stat_b, pval_b = np.nan, np.nan
            else:
                # Omitted level in Sum coding: beta_{k-1} = -sum(beta_0 ... beta_{k-2})
                R = np.zeros((n_spline, len(param_names)))
                for i_s, s_idx in enumerate(spline_indices):
                    for c_other in clusters[:-1]:
                        p_matches = [p for p in inter_terms if f"[S.{c_other}]" in p and f"[{s_idx}]" in p]
                        for p_m in p_matches:
                            R[i_s, param_names.index(p_m)] = 1.0
                try:
                    w_c = lmm_result.wald_test(R)
                    stat_c = float(np.squeeze(w_c.statistic))
                    pval_c = float(w_c.pvalue)
                except Exception:
                    stat_c, pval_c = np.nan, np.nan

                # Omitted level baseline main effect: beta_{k-1} = -sum(beta_0 ... beta_{k-2}) (df = 1)
                R_base = np.zeros((1, len(param_names)))
                for c_other in clusters[:-1]:
                    b_matches = [p for p in cluster_main if f"[S.{c_other}]" in p]
                    for p_m in b_matches:
                        R_base[0, param_names.index(p_m)] = 1.0
                try:
                    if np.any(R_base != 0):
                        w_b = lmm_result.wald_test(R_base)
                        stat_b = float(np.squeeze(w_b.statistic))
                        pval_b = float(w_b.pvalue)
                    else:
                        stat_b, pval_b = np.nan, np.nan
                except Exception:
                    stat_b, pval_b = np.nan, np.nan
        else:
            contrast_type = f"vs. {get_cluster_label(reference_cluster, cluster_config)}"
            if cid == reference_cluster:
                stat_c, pval_c = np.nan, np.nan
                stat_b, pval_b = np.nan, np.nan
            else:
                terms = [p for p in inter_terms if f"[{cid}]" in p or f"[T.{cid}]" in p]
                if terms:
                    w_c = lmm_result.wald_test(terms)
                    stat_c = float(np.squeeze(w_c.statistic))
                    pval_c = float(w_c.pvalue)
                else:
                    stat_c, pval_c = np.nan, np.nan

                b_terms = [p for p in cluster_main if f"[{cid}]" in p or f"[T.{cid}]" in p]
                if b_terms:
                    w_b = lmm_result.wald_test(b_terms)
                    stat_b = float(np.squeeze(w_b.statistic))
                    pval_b = float(w_b.pvalue)
                else:
                    stat_b, pval_b = np.nan, np.nan

        rows.append({
            "cluster_id": cid,
            "cluster_label": c_label,
            "contrast_type": contrast_type,
            "n_patients": n_pts,
            "mean_followup_days": round(mean_fu, 1) if not np.isnan(mean_fu) else np.nan,
            "median_followup_days": round(median_fu, 1) if not np.isnan(median_fu) else np.nan,
            delta_col_name: round(delta_val, 2) if not np.isnan(delta_val) else np.nan,
            "baseline_wald_chi2": round(stat_b, 2) if not np.isnan(stat_b) else np.nan,
            "baseline_p_raw": pval_b,
            "wald_chi2": round(stat_c, 2) if not np.isnan(stat_c) else np.nan,
            "df": n_spline,
            "p_value_raw": pval_c,
            "is_ref": (not use_deviation_coding and cid == reference_cluster),
        })

    contrast_df = pd.DataFrame(rows)

    # Apply Benjamini-Hochberg FDR across per-cluster baseline contrasts (df=1) and trajectory contrasts (df=n_spline)
    contrast_df["baseline_p_fdr"] = _apply_fdr_bh(contrast_df["baseline_p_raw"].values)
    contrast_df["baseline_p_value"] = contrast_df["baseline_p_fdr"] if fdr_adjust else contrast_df["baseline_p_raw"]
    contrast_df["baseline_significance"] = [
        _format_sig_stars(p_v, is_ref=bool(is_r))
        for p_v, is_r in zip(contrast_df["baseline_p_value"], contrast_df["is_ref"])
    ]

    contrast_df["p_value_fdr"] = _apply_fdr_bh(contrast_df["p_value_raw"].values)
    contrast_df["p_value"] = contrast_df["p_value_fdr"] if fdr_adjust else contrast_df["p_value_raw"]
    contrast_df["significance"] = [
        _format_sig_stars(p_v, is_ref=bool(is_r))
        for p_v, is_r in zip(contrast_df["p_value"], contrast_df["is_ref"])
    ]
    contrast_df = contrast_df.drop(columns=["is_ref"])

    # Infer random-effects structure if not explicitly attached
    re_struct = getattr(lmm_result, "random_effects_structure", None)
    if re_struct is None:
        cov_re = getattr(lmm_result, "cov_re", None)
        re_struct = "RI+RS" if (cov_re is not None and cov_re.shape[0] >= 2) else "RI"

    # Print publication-grade diagnostics
    print("\n" + "=" * 80)
    print(f"LONGITUDINAL TRAJECTORY STATISTICAL ANALYSIS (LMM WALD TESTS | {re_struct})")
    print("=" * 80)
    p_traj_str = "< 0.0001" if p_traj < 0.0001 else f"= {p_traj:.4f}"
    p_base_str = "< 0.0001" if p_base < 0.0001 else f"= {p_base:.4f}"
    print(f"1. Trajectory Shape Differences (Cluster x Time Interaction):")
    print(f"   Omnibus Wald Chi2 = {chi2_traj:.2f} (df={df_traj}), p-value {p_traj_str}")
    if p_traj < 0.05:
        print("   -> Conclusion: Longitudinal weight loss trajectories differ significantly between clusters.")
    else:
        print("   -> Conclusion: Trajectories do not differ significantly between clusters (parallel profiles).")

    print(f"\n2. Baseline Differences (Cluster Main Effect):")
    print(f"   Omnibus Wald Chi2 = {chi2_base:.2f} (df={df_base}), p-value {p_base_str}")

    fdr_label = " [BH-FDR Adjusted]" if fdr_adjust else " [Unadjusted]"
    print(f"\n3. Per-Cluster Contrasts ({contrast_type}){fdr_label}:")
    base_disp = (
        ["baseline_p_fdr", "baseline_significance"] if fdr_adjust else ["baseline_p_value", "baseline_significance"]
    ) if not is_pct else []
    traj_disp = (
        ["wald_chi2", "p_value_raw", "p_value_fdr", "significance"] if fdr_adjust else ["wald_chi2", "p_value", "significance"]
    )
    disp_cols = [
        "cluster_id",
        "cluster_label",
        "n_patients",
        "mean_followup_days",
        "median_followup_days",
        delta_col_name,
    ] + base_disp + traj_disp
    print(contrast_df[disp_cols].to_string(index=False))
    print("=" * 80 + "\n")

    return {
        "omnibus_trajectory": {"chi2": chi2_traj, "df": df_traj, "p_value": p_traj},
        "omnibus_baseline": {"chi2": chi2_base, "df": df_base, "p_value": p_base},
        "cluster_contrasts_df": contrast_df,
        "fdr_adjusted": fdr_adjust,
        "random_effects_structure": re_struct,
    }


def plot_lmm_predicted_trajectories(
    lmm_result: Any,
    df_model: pd.DataFrame,
    output_filepath: Optional[str] = None,
    output_dir: Optional[str] = None,
    cluster_config_path: Optional[Union[str, Dict]] = None,
    title_suffix: str = "",
    figsize: Tuple[int, int] = (12, 8),
    stats_summary: Optional[Dict[str, Any]] = None,
    dashing_cutoff: str = "cluster_mean",
    annotate_statistics: bool = True,
    show_ci: bool = True,
    use_pct: Optional[bool] = None,
    patient_id_col: str = "medical_record_id",
    show_n_in_observation: bool = True,
    fdr_adjust: bool = True,
    dpi: int = 600,
    save_svg: bool = True,
) -> plt.Figure:
    """
    Renders model-predicted mean weight loss trajectories per cluster over a standardized time grid.

    Follow-Up Length Adjustment:
    ----------------------------
    Solid curves are plotted across the high-density observation window (<= cluster mean follow-up).
    Dashed curves indicate sparse cohort extrapolation (> cluster mean follow-up).

    Confidence Bands:
    -----------------
    Shaded 95% confidence bands (+/- 1.96 * SE) illustrate pointwise estimation precision when show_ci=True.

    Numbers in Observation Table:
    -----------------------------
    When show_n_in_observation=True, a Kaplan-Meier-style table is rendered directly beneath
    the trajectory plot, aligned to 30-day (monthly) x-axis grid steps, reporting n (%) of
    patients remaining in observation (max observed follow-up >= day t) overall and per cluster.

    Statistical Significance Annotation:
    -----------------------------------
    If annotate_statistics is True, the omnibus trajectory difference Wald test is annotated
    under the figure title, and per-cluster contrast p-values are annotated in the legend.

    Parameters:
    -----------
    lmm_result : MixedLMResults
        Fitted MixedLM model results from fit_trajectory_mixed_model.
    df_model : pd.DataFrame
        DataFrame used to fit the model.
    output_filepath : Optional[str]
        Exact path to save the generated figure.
    output_dir : Optional[str]
        Directory to save figure if output_filepath is not given.
    cluster_config_path : Optional[Union[str, Dict]]
        Cluster titles/colors configuration.
    title_suffix : str
        Additional title suffix.
    figsize : Tuple[int, int]
        Figure size dimensions for the main trajectory panel. When show_n_in_observation=True,
        figure height is expanded automatically to accommodate the table rows below.
    stats_summary : Optional[Dict[str, Any]]
        Pre-computed trajectory statistical analysis (from analyze_trajectory_mixed_model).
        If None and annotate_statistics is True, computed automatically.
    dashing_cutoff : str
        Threshold where solid trajectory transitions to dashed line:
        - 'cluster_mean': Each cluster's mean follow-up duration (default).
        - 'cohort_mean': Whole cohort's mean follow-up duration.
        - 'max': Last observed measurement in each cluster.
        - numeric value: Specific fixed day cutoff.
    annotate_statistics : bool
        Whether to annotate Wald test statistics in title and legend.
    show_ci : bool
        Whether to render shaded 95% confidence intervals around trajectory curves (default: True).
    use_pct : Optional[bool]
        If True, plots percentage weight loss (%) relative to baseline.
        If False, plots absolute body weight in kg.
        If None, automatically inferred from model dependent variable.
    patient_id_col : str
        Patient ID column name (default: 'medical_record_id').
    show_n_in_observation : bool
        Whether to render the monthly n (%) in-observation table underneath the trajectory plot (default: True).

    Returns:
    --------
    plt.Figure: The rendered matplotlib figure object.
    """
    _apply_publication_style()
    if use_pct is None:
        endog = getattr(lmm_result.model, "endog_names", "")
        use_pct = (endog == "weight_loss_pct") or ("weight_loss_pct" in str(getattr(lmm_result.model.data, "ynames", "")))

    cluster_config = load_cluster_config(cluster_config_path)
    clusters = sorted(df_model["cluster_id"].unique())
    max_obs_day = float(df_model["days_from_baseline"].max())
    day_ticks = _compute_30day_ticks(max_obs_day, step=30)
    x_pad = max(3.0, float(day_ticks[-1]) * 0.03)

    time_grid = np.linspace(
        df_model["days_from_baseline"].min(),
        max_obs_day,
        200,
    )

    # Compute trajectory statistical tests if not already provided
    if annotate_statistics and stats_summary is None:
        try:
            stats_summary = analyze_trajectory_mixed_model(
                lmm_result=lmm_result,
                df_model=df_model,
                patient_id_col=patient_id_col,
                cluster_config_path=cluster_config_path,
                fdr_adjust=fdr_adjust,
            )
        except Exception as e:
            print(f"Warning: Could not compute trajectory statistics for annotation: {e}")
            stats_summary = None

    # Calculate overall untruncated cohort mean follow-up
    all_pt_fus = _extract_patient_followup_series(
        df=df_model,
        group_cols=patient_id_col,
        days_col="days_from_baseline",
        true_followup_col="true_followup_days",
    )
    cohort_mean_fu = float(all_pt_fus.mean()) if len(all_pt_fus) > 0 else 0.0

    # Extract design info and covariance for analytical standard errors
    orig_di = getattr(lmm_result.model.data, "design_info", None)
    cov_fe = None
    fe_names = []
    if show_ci and orig_di is not None:
        try:
            fe_names = lmm_result.fe_params.index.tolist()
            cov_fe = lmm_result.cov_params().loc[fe_names, fe_names].values
        except Exception:
            cov_fe = None

    # Prepare monthly 'patients in observation' table and figure layout
    obs_table_df = None
    ax_tbl = None
    if show_n_in_observation:
        obs_table_df = compute_patients_in_observation_table(
            df_model=df_model,
            timepoints=day_ticks,
            cluster_col="cluster_id",
            patient_id_col=patient_id_col,
            days_col="days_from_baseline",
            true_followup_col="true_followup_days",
            cluster_config=cluster_config,
            include_overall=True,
        )
        n_tbl_rows = len(obs_table_df)
        fig_w, fig_h = figsize
        # Allocate proportional vertical height below the main axes so curves are not compressed
        tbl_height_in = 0.60 + 0.38 * n_tbl_rows
        fig, (ax, ax_tbl) = plt.subplots(
            2,
            1,
            figsize=(fig_w, fig_h + tbl_height_in),
            sharex=True,
            gridspec_kw={"height_ratios": [fig_h, tbl_height_in], "hspace": 0.24},
        )
    else:
        fig, ax = plt.subplots(figsize=figsize)

    any_median_plotted = False

    # Check whether to render compact 2-column table legend (Baseline + Trajectory p-values)
    # Used for absolute weight (kg) models where baseline differences are clinically meaningful.
    use_two_col_legend = (
        (not use_pct)
        and annotate_statistics
        and (stats_summary is not None)
        and ("baseline_p_value" in stats_summary["cluster_contrasts_df"].columns)
    )
    two_col_rows: List[Tuple[str, str, str, str]] = []

    def _fmt_compact_p(p_val: float, stars: str) -> str:
        if pd.isna(p_val) or stars == "Ref":
            return "Ref" if stars == "Ref" else "N/A"
        star_s = stars if stars not in ("ns", "Ref", "N/A") else ""
        if p_val < 0.001:
            return f"<0.001{star_s}"
        return f"{p_val:.3f}{star_s}"

    for cid in clusters:
        pred_df = pd.DataFrame({
            "days_from_baseline": time_grid,
            "cluster_id": pd.Series([cid] * len(time_grid), dtype="category").cat.set_categories(
                df_model["cluster_id"].cat.categories
            ),
        })

        # Set covariates at median / reference values if present in model
        if "age" in lmm_result.model.exog_names:
            pred_df["age"] = df_model["age"].median()
        if "C(sex_f)[T.1]" in lmm_result.model.exog_names or "C(sex_f)[T.1.0]" in lmm_result.model.exog_names:
            pred_df["sex_f"] = 1
        if "baseline_bmi" in lmm_result.model.exog_names:
            pred_df["baseline_bmi"] = df_model["baseline_bmi"].median()

        try:
            preds = lmm_result.predict(pred_df)
        except Exception:
            # Fallback direct design matrix multiplication
            exog = patsy.dmatrix(lmm_result.model.data.orig_fe_formula, pred_df, return_type="dataframe")
            preds = np.dot(exog, lmm_result.fe_params)

        # Analytical pointwise standard errors for mean curve
        se_pred = None
        if show_ci and cov_fe is not None and orig_di is not None:
            try:
                exog_mat = patsy.build_design_matrices([orig_di], pred_df)[0]
                X = np.asarray(exog_mat)
                var_pred = np.sum((X @ cov_fe) * X, axis=1)
                if np.all(var_pred >= 0) and not np.any(np.isnan(var_pred)):
                    se_pred = np.sqrt(var_pred)
            except Exception:
                se_pred = None

        c_label = get_cluster_label(cid, cluster_config)
        c_color = get_cluster_color(cid, cluster_config)

        # Statistical annotation in legend
        legend_lbl = c_label
        if annotate_statistics and stats_summary is not None:
            c_df = stats_summary["cluster_contrasts_df"]
            is_fdr = bool(stats_summary.get("fdr_adjusted", False))
            p_tag = "p_FDR" if is_fdr else "p"
            c_row = c_df[c_df["cluster_id"].astype(str) == str(cid)]
            if not c_row.empty:
                pval_c = c_row.iloc[0]["p_value"]
                stars_c = c_row.iloc[0]["significance"]
                if use_two_col_legend:
                    pval_b = c_row.iloc[0]["baseline_p_value"]
                    stars_b = c_row.iloc[0]["baseline_significance"]
                    base_str = _fmt_compact_p(pval_b, stars_b)
                    traj_str = _fmt_compact_p(pval_c, stars_c)
                    two_col_rows.append((c_color, c_label, base_str, traj_str))
                    legend_lbl = "_nolegend_"
                else:
                    if pd.isna(pval_c) or stars_c == "Ref":
                        legend_lbl = f"{c_label} (Ref)"
                    elif pval_c < 0.001:
                        legend_lbl = f"{c_label} ({p_tag} < 0.001***)"
                    else:
                        star_suffix = f"{stars_c}" if stars_c != "ns" else ""
                        legend_lbl = f"{c_label} ({p_tag} = {pval_c:.3f}{star_suffix})"

        # Determine untruncated mean & median follow-up for solid/dashed split and median marker
        sub_c = df_model[df_model["cluster_id"].astype(str) == str(cid)]
        pt_fus = _extract_patient_followup_series(
            df=sub_c,
            group_cols=patient_id_col,
            days_col="days_from_baseline",
            true_followup_col="true_followup_days",
        )
        c_mean_fu = float(pt_fus.mean()) if len(pt_fus) > 0 else cohort_mean_fu
        c_median_fu = float(pt_fus.median()) if len(pt_fus) > 0 else np.nan

        if dashing_cutoff == "cluster_mean":
            cutoff_day = c_mean_fu
        elif dashing_cutoff == "cohort_mean":
            cutoff_day = cohort_mean_fu
        elif dashing_cutoff == "max":
            cutoff_day = float(pt_fus.max()) if len(pt_fus) > 0 else max_obs_day
        elif isinstance(dashing_cutoff, (int, float)):
            cutoff_day = float(dashing_cutoff)
        else:
            cutoff_day = c_mean_fu

        pred_vals = np.asarray(preds)
        ci_low = pred_vals - 1.96 * se_pred if (show_ci and se_pred is not None) else None
        ci_high = pred_vals + 1.96 * se_pred if (show_ci and se_pred is not None) else None

        # 1. High-density observed follow-up window (solid line & confidence band)
        obs_mask = time_grid <= cutoff_day
        x_obs, y_obs = time_grid[obs_mask], pred_vals[obs_mask]
        ax.plot(
            x_obs,
            y_obs,
            color=c_color,
            linewidth=2.8,
            label=legend_lbl,
            zorder=3,
        )
        if ci_low is not None and ci_high is not None and len(x_obs) > 0:
            ax.fill_between(
                x_obs,
                ci_low[obs_mask],
                ci_high[obs_mask],
                color=c_color,
                alpha=0.20 if use_pct else 0.18,
                zorder=2,
            )

        # 2. Sparse cohort extrapolation window (dashed line & light band)
        ext_mask = time_grid > cutoff_day
        x_ext, y_ext = time_grid[ext_mask], pred_vals[ext_mask]
        if len(x_ext) > 0:
            # Seamlessly connect dashed segment to last solid point to prevent visual break
            if len(x_obs) > 0:
                x_ext_plot = np.concatenate([[x_obs[-1]], x_ext])
                y_ext_plot = np.concatenate([[y_obs[-1]], y_ext])
                ci_low_ext = np.concatenate([[ci_low[obs_mask][-1]], ci_low[ext_mask]]) if ci_low is not None else None
                ci_high_ext = np.concatenate([[ci_high[obs_mask][-1]], ci_high[ext_mask]]) if ci_high is not None else None
            else:
                x_ext_plot, y_ext_plot = x_ext, y_ext
                ci_low_ext = ci_low[ext_mask] if ci_low is not None else None
                ci_high_ext = ci_high[ext_mask] if ci_high is not None else None

            ax.plot(
                x_ext_plot,
                y_ext_plot,
                color=c_color,
                linewidth=1.8,
                linestyle="--",
                alpha=0.75,
                zorder=3,
            )
            if ci_low_ext is not None and ci_high_ext is not None:
                ax.fill_between(
                    x_ext_plot,
                    ci_low_ext,
                    ci_high_ext,
                    color=c_color,
                    alpha=0.08 if use_pct else 0.07,
                    zorder=1,
                )

        # 3. Black dot marker at untruncated cluster median follow-up (if inside plotted range)
        if pd.notna(c_median_fu) and (time_grid.min() <= c_median_fu <= time_grid.max()):
            y_med = float(np.interp(c_median_fu, time_grid, pred_vals))
            ax.plot(
                c_median_fu,
                y_med,
                marker="o",
                markersize=6.0,
                color="#111111",
                markeredgecolor="#ffffff",
                markeredgewidth=0.9,
                linestyle="None",
                zorder=5,
            )
            any_median_plotted = True

    # Always indicate random-effects structure (RI vs. RI+RS) as a standard legend entry
    re_struct = getattr(lmm_result, "random_effects_structure", None)
    if re_struct is None and stats_summary is not None:
        re_struct = stats_summary.get("random_effects_structure", None)
    if re_struct is None:
        cov_re = getattr(lmm_result, "cov_re", None)
        re_struct = "RI+RS" if (cov_re is not None and cov_re.shape[0] >= 2) else "RI"
    re_legend_lbl = "Random effects: RI+RS" if re_struct == "RI+RS" else "Random effects: RI only"

    if not use_two_col_legend:
        if any_median_plotted:
            ax.plot(
                [],
                [],
                marker="o",
                markersize=6.0,
                color="#111111",
                markeredgecolor="#ffffff",
                markeredgewidth=0.9,
                linestyle="None",
                label="Cluster median follow-up",
            )
        ax.plot([], [], linestyle="None", marker="", label=re_legend_lbl)

    # Reference clinical thresholds for percentage weight loss mode
    if use_pct:
        ax.axhline(0, color="#666666", linestyle="-", linewidth=0.8, alpha=0.6)
        ax.axhline(-5, color="#888888", linestyle="--", linewidth=0.7, alpha=0.5)
        ax.axhline(-10, color="#888888", linestyle=":", linewidth=0.7, alpha=0.5)
        ax.axhline(-15, color="#aaaaaa", linestyle="-.", linewidth=0.7, alpha=0.5)

    metric_name = "Percentage weight loss" if use_pct else "Weight"
    ylabel = "Predicted weight loss (%)" if use_pct else "Predicted body weight (kg)"
    legend_loc = "upper right"

    # Title & Subtitle with statistical test results
    if annotate_statistics and stats_summary is not None:
        omni = stats_summary["omnibus_trajectory"]
        p_val = omni["p_value"]
        p_str = "p < 0.001" if p_val < 0.001 else f"p = {p_val:.4f}"
        stars = _format_sig_stars(p_val)
        if (not use_pct) and ("omnibus_baseline" in stats_summary):
            omni_b = stats_summary["omnibus_baseline"]
            pb_val = omni_b["p_value"]
            pb_str = "p < 0.001" if pb_val < 0.001 else f"p = {pb_val:.4f}"
            b_stars = _format_sig_stars(pb_val)
            sub_title = (
                f"Baseline: Wald χ² = {omni_b['chi2']:.2f} (df={omni_b['df']}), {pb_str} [{b_stars}]  |  "
                f"Trajectory (Cluster × Time): Wald χ² = {omni['chi2']:.2f} (df={omni['df']}), {p_str} [{stars}]"
            )
        else:
            sub_title = (
                f"Trajectory Differences (Cluster × Time Spline): Omnibus Wald χ² = {omni['chi2']:.2f} "
                f"(df={omni['df']}), {p_str} [{stars}]"
            )
        full_title = f"LMM-predicted {metric_name} trajectories by cluster {title_suffix}\n{sub_title}".strip()
    else:
        full_title = f"LMM-predicted {metric_name} trajectories by cluster {title_suffix}".strip()

    ax.set_title(full_title, fontsize=13.5 if (not use_pct and annotate_statistics) else 14.5, fontweight="bold", pad=12)
    ax.set_xlabel("Follow-up length (days)", fontsize=13.5)
    ax.set_ylabel(ylabel, fontsize=13.5)
    ax.set_xticks(day_ticks)
    ax.set_xlim(-x_pad, float(day_ticks[-1]) + x_pad)
    ax.tick_params(axis="both", labelsize=12)
    ax.tick_params(axis="x", labelbottom=True)

    if use_two_col_legend and two_col_rows:
        # Build borderless, default sans-serif 2-column legend matching %WL plot aesthetics exactly
        is_fdr_leg = bool(stats_summary.get("fdr_adjusted", False)) if stats_summary is not None else False
        leg_title = f"Cluster vs. grand mean ({'p_FDR' if is_fdr_leg else 'p'})"
        text_color = plt.rcParams.get("text.color", "#262626")
        tp = dict(size=11.5, color=text_color)

        def _line_da(col: str) -> DrawingArea:
            da = DrawingArea(20, 10, 0, 0)
            da.add_artist(Line2D([0, 20], [5, 5], color=col, linewidth=2.8))
            return da

        def _dot_da() -> DrawingArea:
            da = DrawingArea(20, 10, 0, 0)
            da.add_artist(
                Line2D(
                    [10],
                    [5],
                    marker="o",
                    markersize=6.0,
                    color="#111111",
                    markeredgecolor="#ffffff",
                    markeredgewidth=0.9,
                    linestyle="None",
                )
            )
            return da

        def _blank_da() -> DrawingArea:
            return DrawingArea(20, 10, 0, 0)

        # Header + Cluster rows packed with matched row heights in default sans-serif font
        col_hl = [
            HPacker(children=[_blank_da(), TextArea(" ", textprops=tp)], align="center", pad=0, sep=6)
        ] + [
            HPacker(children=[_line_da(r[0]), TextArea(r[1], textprops=tp)], align="center", pad=0, sep=6)
            for r in two_col_rows
        ]
        col_base = [TextArea("Baseline", textprops=tp)] + [TextArea(r[2], textprops=tp) for r in two_col_rows]
        col_traj = [TextArea("Trajectory", textprops=tp)] + [TextArea(r[3], textprops=tp) for r in two_col_rows]

        v_hl = VPacker(children=col_hl, align="left", pad=0, sep=5.0)
        v_base = VPacker(children=col_base, align="left", pad=0, sep=5.0)
        v_traj = VPacker(children=col_traj, align="left", pad=0, sep=5.0)

        table_hbox = HPacker(children=[v_hl, v_base, v_traj], align="top", pad=0, sep=14)

        footer_rows = []
        if any_median_plotted:
            footer_rows.append(
                HPacker(
                    children=[_dot_da(), TextArea("Cluster median follow-up", textprops=tp)],
                    align="center",
                    pad=0,
                    sep=6,
                )
            )
        footer_rows.append(
            HPacker(
                children=[_blank_da(), TextArea(re_legend_lbl, textprops=tp)],
                align="center",
                pad=0,
                sep=6,
            )
        )
        footer_vbox = VPacker(children=footer_rows, align="left", pad=0, sep=4.5)

        body_vbox = VPacker(children=[table_hbox, footer_vbox], align="left", pad=0, sep=4.5)
        title_ta = TextArea(leg_title, textprops=tp)
        main_vbox = VPacker(children=[title_ta, body_vbox], align="center", pad=0, sep=5)

        anchored_leg = AnchoredOffsetbox(
            loc=legend_loc,
            child=main_vbox,
            pad=0.4,
            borderpad=0.5,
            frameon=False,
        )
        ax.add_artist(anchored_leg)
    else:
        ax.legend(title="Cluster vs. grand mean", loc=legend_loc, fontsize=11.5, title_fontsize=12, frameon=False)
    ax.grid(True, linestyle="--", alpha=0.6)

    # Informative footnote explaining confidence bands, untruncated mean split, and median markers
    ci_note = "Shaded bands indicate 95% confidence intervals (±1.96 × SE). " if show_ci and cov_fe is not None else ""
    med_note = "; black dots mark cluster median follow-up" if any_median_plotted else ""
    ax.text(
        0.015,
        0.025,
        f"{ci_note}Solid lines represent trajectories up to cluster mean follow-up; dashed lines indicate extrapolation beyond mean{med_note}.",
        transform=ax.transAxes,
        fontsize=10.0,
        fontstyle="italic",
        color="#333333",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ffffff", edgecolor="#cccccc", alpha=0.90),
    )

    # Render aligned monthly 'Patients in observation, n (%)' table directly beneath trajectory plot
    if show_n_in_observation and ax_tbl is not None and obs_table_df is not None:
        n_rows = len(obs_table_df)
        ax_tbl.set_xlim(-x_pad, float(day_ticks[-1]) + x_pad)
        # Inverted y-axis: header at y = -0.85, Overall at y = 0, Cluster 1..K at y = 1..K
        ax_tbl.set_ylim(n_rows - 0.35, -1.25)

        # Hide all spines, ticks, and gridlines in the table panel
        for spine in ax_tbl.spines.values():
            spine.set_visible(False)
        ax_tbl.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
        ax_tbl.grid(False)
        ax_tbl.set_facecolor("none")

        # Adjust cell font size if many monthly columns (e.g., 365-day horizon)
        cell_fontsize = 9.5 if len(day_ticks) > 8 else 11.0
        label_fontsize = 10.5 if len(day_ticks) > 8 else 11.5

        # Table header aligned with the left margin of the row labels
        ax_tbl.text(
            -0.015,
            -0.85,
            "In observation, n (%)",
            transform=ax_tbl.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=label_fontsize,
            fontweight="bold",
            color="#222222",
        )

        # Subtle top rule separating table header from rows
        ax_tbl.axhline(-0.48, color="#bbbbbb", linewidth=0.9, linestyle="-")

        for r_idx, row in obs_table_df.iterrows():
            r_color = row["color"]
            r_label = row["group_label"]
            is_overall = (row["group_id"] == "overall")

            # Row label in left margin, colored by cluster (dark charcoal for Overall)
            ax_tbl.text(
                -0.015,
                r_idx,
                r_label,
                transform=ax_tbl.get_yaxis_transform(),
                ha="right",
                va="center",
                fontsize=label_fontsize,
                fontweight="bold",
                color=r_color,
            )

            # Monthly n (%) values centered directly under each 30-day grid tick
            for t in day_ticks:
                col_key = f"Day {int(t)}"
                val_str = row[col_key]
                ax_tbl.text(
                    float(t),
                    r_idx,
                    val_str,
                    ha="center",
                    va="center",
                    fontsize=cell_fontsize,
                    fontweight="bold" if is_overall else "normal",
                    color=r_color,
                )

            # Thin horizontal divider separating Overall row from cluster rows
            if is_overall and n_rows > 1:
                ax_tbl.axhline(0.5, color="#dddddd", linewidth=0.8, linestyle="-")

        fig.subplots_adjust(left=0.16, right=0.97, top=0.91, bottom=0.05)
    else:
        plt.tight_layout()

    dest_path = output_filepath
    if dest_path is None and output_dir is not None:
        dest_path = os.path.join(_resolve_path(output_dir), f"lmm_predicted_trajectories_{title_suffix.strip(' ()')}.png")

    if dest_path is not None:
        _save_publication_figure(
            fig=fig,
            dest_path=dest_path,
            label="LMM Predicted Trajectory Figure",
            dpi=dpi,
            save_svg=save_svg,
        )

    return fig


# =============================================================================
# PART 3: REGRESSION-BASED PROSPECTIVE OUTCOME PREDICTIONS
# =============================================================================

def fit_outcome_regressions(
    cohort_df: pd.DataFrame,
    cluster_col: str = "cluster_id",
    reference_cluster: int = 0,
    adjust_for_covariates: bool = False,
    output_db_path: Optional[str] = None,
    output_table_name: Optional[str] = "cluster_outcome_regressions",
    cluster_config_path: Optional[Union[str, Dict]] = None,
    save_to_db: bool = True,
    fdr_adjust: bool = True,
) -> pd.DataFrame:
    """
    Fits multivariable regression models predicting key prospective clinical outcomes:
    1. total_wl_% (OLS Linear Regression)
    2. 60d_wl_% (OLS Linear Regression)
    3. total_followup_days (OLS Linear Regression)
    4. 60d_dropout (Binary Logistic Regression)

    Parameters:
    -----------
    cohort_df : pd.DataFrame
        Patient cohort with clinical outcomes and cluster assignments.
    cluster_col : str
        Cluster assignment column name (default: 'cluster_id').
    reference_cluster : int
        Cluster to use as reference benchmark.
    adjust_for_covariates : bool
        Whether to adjust for age, sex_f, and baseline_bmi.
    output_db_path : Optional[str]
        Path to SQLite database to persist summary table.
    output_table_name : Optional[str]
        Database table name for saved results.
    cluster_config_path : Optional[Union[str, Dict]]
        Cluster title/color configuration.
    save_to_db : bool
        Whether to save results to SQLite.

    Returns:
    --------
    pd.DataFrame:
        Consolidated summary table reporting effect sizes, 95% CIs, and p-values for each outcome.
    """
    cluster_config = load_cluster_config(cluster_config_path)
    clusters = sorted(cohort_df[cluster_col].unique())
    clusters_non_ref = [c for c in clusters if c != reference_cluster]

    ref_label = get_cluster_label(reference_cluster, cluster_config)
    cov_str = " + age + C(sex_f) + baseline_bmi" if adjust_for_covariates else ""

    print("\n" + "=" * 80)
    print("REGRESSION OUTCOME PREDICTION PER CLUSTER")
    print("=" * 80)
    print(f"Reference Cluster:  {ref_label} (ID: {reference_cluster})")
    print(f"Comparison Groups:  {[get_cluster_label(c, cluster_config) for c in clusters_non_ref]}")
    print(f"Covariate Control:  {'Adjusted (age, sex, baseline BMI)' if adjust_for_covariates else 'Unadjusted'}")
    print(f"Multiple Testing:   {'BH-FDR adjusted (omnibus across outcomes; contrasts within each outcome)' if fdr_adjust else 'Unadjusted p-values'}")
    print("=" * 80)

    # Reorder cluster categories so reference_cluster is baseline
    df_reg = cohort_df.copy()
    df_reg["cluster_cat"] = pd.Categorical(
        df_reg[cluster_col],
        categories=[reference_cluster] + clusters_non_ref,
        ordered=True,
    )

    models_spec = [
        {"var": "total_wl_%", "type": "ols", "name": "Total Weight Loss (%)"},
        {"var": "60d_wl_%", "type": "ols", "name": "60-Day Weight Loss (%)"},
        {"var": "total_followup_days", "type": "ols", "name": "Follow-Up Duration (Days)"},
        {"var": "60d_dropout", "type": "logit", "name": "60-Day Early Dropout (Binary)"},
    ]

    results_rows = []

    for spec in models_spec:
        v = spec["var"]
        if v not in df_reg.columns:
            continue

        clean_sub = df_reg.dropna(subset=[v, "cluster_cat"])
        if adjust_for_covariates:
            clean_sub = clean_sub.dropna(subset=["age", "sex_f", "baseline_bmi"])

        # Patsy formula with Q() syntax to handle variables with %, digits, or special characters
        formula = f"Q('{v}') ~ C(cluster_cat){cov_str}"
        row: Dict[str, Any] = {
            "Outcome": spec["name"],
            "Outcome_Variable": v,
            "Model_Type": "OLS Linear" if spec["type"] == "ols" else "Logistic (Logit)",
            "Sample_N": len(clean_sub),
        }

        try:
            if spec["type"] == "ols":
                fit = smf.ols(formula, data=clean_sub).fit()
                row["Omnibus_p_value"] = float(fit.f_pvalue) if hasattr(fit, "f_pvalue") and fit.f_pvalue else np.nan
                row["Fit_Metric (R2)"] = f"{fit.rsquared:.3f}"

                for cid in clusters_non_ref:
                    c_term = f"C(cluster_cat)[T.{cid}]"
                    c_lbl = get_cluster_label(cid, cluster_config)
                    if c_term in fit.params:
                        b = fit.params[c_term]
                        ci_l, ci_u = fit.conf_int().loc[c_term]
                        p = fit.pvalues[c_term]
                        row[f"{c_lbl}: Beta [95% CI]"] = f"{b:+.2f} [{ci_l:+.2f}, {ci_u:+.2f}]"
                        row[f"{c_lbl}: p-value"] = p
                    else:
                        row[f"{c_lbl}: Beta [95% CI]"] = "N/A"
                        row[f"{c_lbl}: p-value"] = np.nan
            else:
                fit = smf.logit(formula, data=clean_sub).fit(disp=False)
                row["Omnibus_p_value"] = float(fit.llr_pvalue) if hasattr(fit, "llr_pvalue") else np.nan
                row["Fit_Metric (R2)"] = f"{fit.prsquared:.3f}"

                for cid in clusters_non_ref:
                    c_term = f"C(cluster_cat)[T.{cid}]"
                    c_lbl = get_cluster_label(cid, cluster_config)
                    if c_term in fit.params:
                        b = fit.params[c_term]
                        or_val = np.exp(b)
                        ci_l = np.exp(fit.conf_int().loc[c_term][0])
                        ci_u = np.exp(fit.conf_int().loc[c_term][1])
                        p = fit.pvalues[c_term]
                        row[f"{c_lbl}: Beta [95% CI]"] = f"OR {or_val:.2f} [{ci_l:.2f}, {ci_u:.2f}]"
                        row[f"{c_lbl}: p-value"] = p
                    else:
                        row[f"{c_lbl}: Beta [95% CI]"] = "N/A"
                        row[f"{c_lbl}: p-value"] = np.nan

        except Exception as e:
            row["Omnibus_p_value"] = np.nan
            row["Fit_Metric (R2)"] = f"Error: {e}"

        results_rows.append(row)

    results_df = pd.DataFrame(results_rows)

    # Apply Benjamini-Hochberg FDR adjustment when enabled
    if fdr_adjust and not results_df.empty:
        # 1. Adjust omnibus p-values across the evaluated clinical outcome models
        if "Omnibus_p_value" in results_df.columns:
            results_df["Omnibus_p_raw"] = results_df["Omnibus_p_value"]
            results_df["Omnibus_p_value"] = _apply_fdr_bh(results_df["Omnibus_p_raw"].values)

        # 2. Within each outcome model, adjust the per-cluster contrast p-values across non-reference clusters
        p_cols = [f"{get_cluster_label(cid, cluster_config)}: p-value" for cid in clusters_non_ref]
        p_cols_present = [c for c in p_cols if c in results_df.columns]
        if len(p_cols_present) > 1:
            for idx in results_df.index:
                raw_row_p = [results_df.loc[idx, c] for c in p_cols_present]
                adj_row_p = _apply_fdr_bh(raw_row_p)
                for c_name, p_adj in zip(p_cols_present, adj_row_p):
                    results_df.loc[idx, c_name] = p_adj

    # Print clean diagnostics table
    print(f"\nREGRESSION OUTCOME SUMMARY ({'BH-FDR Adjusted p-values' if fdr_adjust else 'Unadjusted p-values'}):")
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 1000)
    print(results_df.to_string(index=False))
    print("=" * 80 + "\n")

    # Persist to SQLite
    if save_to_db and output_db_path and output_table_name:
        out_db = _resolve_path(output_db_path)
        os.makedirs(os.path.dirname(os.path.abspath(out_db)), exist_ok=True)
        with sqlite3.connect(out_db) as conn:
            results_df.to_sql(output_table_name, conn, if_exists="replace", index=False)
        print(f"  ✓ Saved Outcome Regressions Table: '{output_table_name}' in '{out_db}'")

    return results_df


# =============================================================================
# PART 4: SURVIVAL ANALYSIS FOR 10% WEIGHT LOSS (KAPLAN-MEIER & LOG-RANK)
# =============================================================================

def plot_cluster_kaplan_meier(
    cohort_df: pd.DataFrame,
    cluster_col: str = "cluster_id",
    output_filepath: Optional[str] = None,
    output_dir: Optional[str] = None,
    cluster_config_path: Optional[Union[str, Dict]] = None,
    max_days: Optional[int] = 365,
    cumulative_event: bool = True,
    figsize: Tuple[int, int] = (12, 8),
    dpi: int = 600,
    save_svg: bool = True,
) -> Tuple[plt.Figure, pd.DataFrame]:
    """
    Renders publication-ready Kaplan-Meier curves assessing time to achieving
    10% weight loss across behavioral phenotype clusters.

    Parameters:
    -----------
    cohort_df : pd.DataFrame
        Cohort dataframe with '10%_wl_achieved', 'days_to_10%_wl', and 'total_followup_days'.
    cluster_col : str
        Cluster assignment column (default: 'cluster_id').
    output_filepath : Optional[str]
        Exact path to save figure PNG.
    output_dir : Optional[str]
        Directory to save figure if output_filepath is not given.
    cluster_config_path : Optional[Union[str, Dict]]
        Cluster titles/colors configuration.
    max_days : Optional[int]
        Censoring time horizon (default: 365 days).
    cumulative_event : bool
        If True, plots Cumulative Incidence (1 - S(t)), showing % of patients achieving 10% WL.
        If False, plots survival curve S(t) (proportion remaining without 10% WL).
    figsize : Tuple[int, int]
        Figure size dimensions.

    Returns:
    --------
    Tuple[plt.Figure, pd.DataFrame]:
        - fig: Rendered matplotlib figure.
        - summary_df: Summary metrics per cluster (events, median time to 10% WL, 60d/90d rates).
    """
    cluster_config = load_cluster_config(cluster_config_path)
    clusters = sorted(cohort_df[cluster_col].unique())

    # 1. Prepare Survival Duration and Event Status
    df_surv = cohort_df.copy()
    event_raw = df_surv["10%_wl_achieved"].fillna(0).astype(int)
    duration_raw = np.where(event_raw == 1, df_surv["days_to_10%_wl"], df_surv["total_followup_days"])
    duration_raw = pd.Series(duration_raw, index=df_surv.index).fillna(df_surv["total_followup_days"]).fillna(1.0)

    # Apply right-censoring at max_days horizon
    if max_days is not None:
        event = np.where((duration_raw > max_days) | (event_raw == 0), 0, 1)
        duration = np.minimum(duration_raw, max_days)
    else:
        event = event_raw.values
        duration = duration_raw.values

    df_surv["duration"] = duration
    df_surv["event"] = event

    # 2. Multivariate Log-Rank Test across all clusters
    valid_mask = df_surv["duration"].notna() & df_surv["event"].notna()
    logrank_res = multivariate_logrank_test(
        df_surv.loc[valid_mask, "duration"],
        df_surv.loc[valid_mask, cluster_col],
        df_surv.loc[valid_mask, "event"],
    )
    logrank_p = logrank_res.p_value
    logrank_stat = logrank_res.test_statistic

    print("\n" + "=" * 80)
    print("SURVIVAL ANALYSIS: TIME TO 10% WEIGHT LOSS (KAPLAN-MEIER)")
    print("=" * 80)
    print(f"Cohort Size:             {len(df_surv)} patients")
    print(f"Total 10% WL Events:     {int(df_surv['event'].sum())} ({df_surv['event'].mean() * 100:.1f}%)")
    print(f"Multivariate Log-Rank:   Chi2 = {logrank_stat:.2f}, p = {logrank_p:.4f} (Omnibus across {len(clusters)} clusters)")
    print("=" * 80)

    # 3. Fit KM Curves per cluster and compile summary statistics
    _apply_publication_style()
    fig, ax = plt.subplots(figsize=figsize)
    summary_rows = []

    for cid in clusters:
        c_lbl = get_cluster_label(cid, cluster_config)
        c_col = get_cluster_color(cid, cluster_config)
        c_mask = df_surv[cluster_col] == cid
        c_dur = df_surv.loc[c_mask, "duration"]
        c_evt = df_surv.loc[c_mask, "event"]

        kmf = KaplanMeierFitter()
        kmf.fit(c_dur, event_observed=c_evt, label=c_lbl)

        # Plot curve
        if cumulative_event:
            # 1 - S(t) = Cumulative incidence of achieving 10% weight loss
            cum_inc = (1.0 - kmf.survival_function_) * 100
            ax.step(
                cum_inc.index,
                cum_inc.iloc[:, 0],
                where="post",
                color=c_col,
                linewidth=2.5,
                label=f"{c_lbl} (Events: {c_evt.sum()}/{len(c_evt)})",
            )
        else:
            kmf.plot_survival_function(ax=ax, color=c_col, linewidth=2.5)

        # Extract survival statistics
        median_time = kmf.median_survival_time_
        median_str = f"{median_time:.0f} d" if pd.notna(median_time) and median_time < np.inf else "Not Reached"

        # 60-day and 90-day rates
        s60 = kmf.predict(60) if 60 <= c_dur.max() else np.nan
        s90 = kmf.predict(90) if 90 <= c_dur.max() else np.nan
        rate_60 = (1.0 - s60) * 100 if pd.notna(s60) else np.nan
        rate_90 = (1.0 - s90) * 100 if pd.notna(s90) else np.nan

        summary_rows.append({
            "Cluster": c_lbl,
            "Cluster_ID": cid,
            "Total_N": len(c_evt),
            "Events_Achieved": int(c_evt.sum()),
            "Event_Rate_%": f"{(c_evt.sum() / len(c_evt)) * 100:.1f}%",
            "Median_Days_to_10%_WL": median_str,
            "60d_Achieved_%": f"{rate_60:.1f}%" if pd.notna(rate_60) else "N/A",
            "90d_Achieved_%": f"{rate_90:.1f}%" if pd.notna(rate_90) else "N/A",
        })

    summary_df = pd.DataFrame(summary_rows)

    # 4. Styling & Annotations
    p_format = f"{logrank_p:.2E}" if logrank_p < 0.001 else f"{logrank_p:.3f}"
    ax.set_title(
        f"Time to achieving 10% weight loss by cluster\n"
        f"Log-Rank Omnibus Test: Chi2 = {logrank_stat:.2f}, p = {p_format}",
        fontsize=15,
        fontweight="bold",
    )
    ax.set_xlabel("Days from Baseline", fontsize=13.5)
    y_label = "Cumulative Probability of Achieving 10% Weight Loss (%)" if cumulative_event else "Probability of Remaining Without 10% Weight Loss"
    ax.set_ylabel(y_label, fontsize=13.5)
    ax.tick_params(axis="both", labelsize=12)
    ax.set_ylim(0, 105 if cumulative_event else 1.05)

    # Apply standardized 30-day (monthly) x-axis grid steps
    km_max_day = float(max_days) if max_days is not None else float(df_surv["duration"].max())
    km_ticks = _compute_30day_ticks(km_max_day, step=30)
    km_x_pad = max(3.0, float(km_ticks[-1]) * 0.03)
    ax.set_xticks(km_ticks)
    ax.set_xlim(-km_x_pad, float(km_ticks[-1]) + km_x_pad)

    ax.legend(title="Clusters", loc="lower right" if cumulative_event else "lower left", fontsize=11.5, title_fontsize=12)
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()

    print("\nKAPLAN-MEIER 10% WEIGHT LOSS SUMMARY TABLE:")
    print(summary_df.to_string(index=False))
    print("=" * 80 + "\n")

    dest_path = output_filepath
    if dest_path is None and output_dir is not None:
        dest_path = os.path.join(_resolve_path(output_dir), "kaplan_meier_10pct_wl.png")

    if dest_path is not None:
        _save_publication_figure(
            fig=fig,
            dest_path=dest_path,
            label="Kaplan-Meier Figure",
            dpi=dpi,
            save_svg=save_svg,
        )

    return fig, summary_df


# =============================================================================
# PART 5: END-TO-END PIPELINE WRAPPER (NOTEBOOK CALLABLE)
# =============================================================================

def run_cluster_modeling_pipeline(
    source_db_path: str = "../p1_dbs/pnk_db2_p1_in_2025.sqlite",
    labels_db_path: Optional[str] = None,
    output_db_path: Optional[str] = "../p1_dbs/pnk_db2_p1_out_2025.sqlite",
    output_dir: Optional[str] = "../p1_outputs/cluster_modeling",
    cluster_table: str = "jaccard_gower_cluster_labels",
    measurements_table: str = "measurements_p1",
    cohort_table: str = "timetoevent_eb_wgc_compl",
    distance_config: str = "wgc067_eb033",
    algorithm: str = "pam",
    k: int = 5,
    cutoff_days: int = 180,
    reference_cluster: int = 0,
    adjust_for_covariates: bool = False,
    time_degree: int = 2,
    cluster_config_path: Optional[Union[str, Dict]] = None,
    save_to_db: bool = True,
    ci_bands: bool = True,
    show_n_in_observation: bool = True,
    fdr_adjust: bool = True,
    dpi: int = 600,
    save_svg: bool = True,
) -> Dict[str, Any]:
    """
    End-to-end execution pipeline conducting:
    1. Trajectory spaghetti plots (both absolute body weight kg and percentage weight loss %).
    2. Linear mixed-effects trajectory prediction (both absolute kg and zero-centered percentage %).
    3. Configurable toggle for 95% confidence bands (ci_bands).
    4. Multivariable regression outcome models (total WL, 60d WL, follow-up length, 60d dropout).
    5. Kaplan-Meier survival curves for time to 10% weight loss.

    Can be executed directly from a single notebook cell.

    Parameters:
    -----------
    source_db_path : str
        Path to database containing measurements and cohort outcomes.
    labels_db_path : Optional[str]
        Path to database containing cluster labels (defaults to source_db_path).
    output_db_path : Optional[str]
        Path to output SQLite database for persisting regression and KM summary tables.
    output_dir : Optional[str]
        Directory where figures will be saved (300 DPI PNGs).
    cluster_table : str
        Cluster labels table name.
    measurements_table : str
        Longitudinal measurements table name.
    cohort_table : str
        Cross-sectional outcomes table name.
    distance_config : str
        Dissimilarity weighting scheme (default: 'wgc07_eb03').
    algorithm : str
        Clustering algorithm ('pam' or 'hclust_complete').
    k : int
        Number of clusters (default: 7).
    cutoff_days : int
        Time cutoff horizon for trajectory analysis (default: 365 days).
    reference_cluster : int
        Reference cluster index for regressions.
    adjust_for_covariates : bool
        Whether to adjust models for age, sex_f, and baseline_bmi.
    time_degree : int
        Polynomial degree for spline time curves (default: 2, quadratic).
    cluster_config_path : Optional[Union[str, Dict]]
        Cluster titles/colors configuration.
    save_to_db : bool
        Whether to save output tables to SQLite.
    ci_bands : bool
        Whether to render 95% confidence interval bands on LMM trajectory curves (default: True).
    show_n_in_observation : bool
        Whether to render the monthly n (%) in-observation table below LMM trajectory plots (default: True).
    fdr_adjust : bool
        Whether to apply Benjamini-Hochberg FDR correction to p-value families across nadir
        comparisons, per-cluster LMM contrasts, and outcome regressions (default: True).

    Returns:
    --------
    Dict[str, Any]:
        Dictionary containing trajectory dataframes, models, figures, and summary tables.
    """
    if labels_db_path is None:
        labels_db_path = source_db_path

    out_dir = _resolve_path(output_dir) if output_dir else None
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    clean_dist = distance_config.replace("hybrid_", "")
    prefix = f"{algorithm}_{clean_dist}_k{k}"

    print("\n" + "#" * 80)
    print(f"STARTING CLUSTER-BASED TRAJECTORY & OUTCOME MODELING PIPELINE: {prefix.upper()}")
    print("#" * 80)

    # 1. Load Data
    trajectory_df, cohort_df = load_and_prepare_trajectory_data(
        cluster_db_path=labels_db_path,
        measurements_db_path=source_db_path,
        cluster_table=cluster_table,
        measurements_table=measurements_table,
        cohort_table=cohort_table,
        weight=distance_config,
        algorithm=algorithm,
        k=k,
        cutoff_days=cutoff_days,
    )

    cutoff_tag = f"{cutoff_days}d" if cutoff_days is not None else "full"
    cutoff_label = f"{cutoff_days}-Day Cutoff" if cutoff_days is not None else "Full Follow-Up"

    # 2. Descriptive Spaghetti Plots (Absolute kg & Percentage %)
    fig_spaghetti_kg = plot_cluster_spaghetti(
        trajectory_df=trajectory_df,
        output_filepath=os.path.join(out_dir, f"spaghetti_kg_{prefix}_{cutoff_tag}.png") if out_dir else None,
        cluster_config_path=cluster_config_path,
        title_suffix=f"({cutoff_label}, Absolute kg)",
        use_pct=False,
        show_n_in_observation=show_n_in_observation,
        dpi=dpi,
        save_svg=save_svg,
    )
    fig_spaghetti_pct = plot_cluster_spaghetti(
        trajectory_df=trajectory_df,
        output_filepath=os.path.join(out_dir, f"spaghetti_pct_{prefix}_{cutoff_tag}.png") if out_dir else None,
        cluster_config_path=cluster_config_path,
        title_suffix=f"({cutoff_label}, % Weight Loss)",
        use_pct=True,
        show_n_in_observation=show_n_in_observation,
        dpi=dpi,
        save_svg=save_svg,
    )

    # 2b. Cluster-Based Nadir & Weight Regain Metrics Comparison
    nadir_summary_df, patient_nadir_df = compute_nadir_weight_loss_metrics(
        trajectory_df=trajectory_df,
        cluster_col="cluster_id",
        cluster_config_path=cluster_config_path,
        fdr_adjust=fdr_adjust,
    )

    # 3. Linear Mixed-Effects Models (LMM)
    adj_label = "Adjusted" if adjust_for_covariates else "Unadjusted"

    # 3a. Absolute Body Weight (kg)
    lmm_result_kg, df_model_kg = fit_trajectory_mixed_model(
        trajectory_df=trajectory_df,
        body_weight_col="weight_kg",
        use_deviation_coding=True,
        adjust_for_covariates=adjust_for_covariates,
        time_degree=time_degree,
    )
    trajectory_analysis_kg = analyze_trajectory_mixed_model(
        lmm_result=lmm_result_kg,
        df_model=df_model_kg,
        use_deviation_coding=True,
        patient_id_col="medical_record_id",
        cluster_config_path=cluster_config_path,
        body_weight_col="weight_kg",
        fdr_adjust=fdr_adjust,
    )
    fig_lmm_kg = plot_lmm_predicted_trajectories(
        lmm_result=lmm_result_kg,
        df_model=df_model_kg,
        output_filepath=os.path.join(out_dir, f"lmm_predicted_kg_{prefix}_{cutoff_tag}.png") if out_dir else None,
        cluster_config_path=cluster_config_path,
        title_suffix=f"({prefix}, {cutoff_label}, {adj_label}, Absolute kg)",
        stats_summary=trajectory_analysis_kg,
        dashing_cutoff="cluster_mean",
        show_ci=ci_bands,
        use_pct=False,
        patient_id_col="medical_record_id",
        show_n_in_observation=show_n_in_observation,
        fdr_adjust=fdr_adjust,
        dpi=dpi,
        save_svg=save_svg,
    )

    # 3b. Percentage Weight Loss (%) - Centered at Zero
    lmm_result_pct, df_model_pct = fit_trajectory_mixed_model(
        trajectory_df=trajectory_df,
        body_weight_col="weight_loss_pct",
        use_deviation_coding=True,
        adjust_for_covariates=adjust_for_covariates,
        time_degree=time_degree,
    )
    trajectory_analysis_pct = analyze_trajectory_mixed_model(
        lmm_result=lmm_result_pct,
        df_model=df_model_pct,
        use_deviation_coding=True,
        patient_id_col="medical_record_id",
        cluster_config_path=cluster_config_path,
        body_weight_col="weight_loss_pct",
        fdr_adjust=fdr_adjust,
    )
    fig_lmm_pct = plot_lmm_predicted_trajectories(
        lmm_result=lmm_result_pct,
        df_model=df_model_pct,
        output_filepath=os.path.join(out_dir, f"lmm_predicted_pct_{prefix}_{cutoff_tag}.png") if out_dir else None,
        cluster_config_path=cluster_config_path,
        title_suffix=f"({prefix}, {cutoff_label}, {adj_label}, % Weight Loss)",
        stats_summary=trajectory_analysis_pct,
        dashing_cutoff="cluster_mean",
        show_ci=ci_bands,
        use_pct=True,
        patient_id_col="medical_record_id",
        show_n_in_observation=show_n_in_observation,
        fdr_adjust=fdr_adjust,
        dpi=dpi,
        save_svg=save_svg,
    )

    # Save trajectory statistical test results to SQLite
    if save_to_db and output_db_path:
        try:
            with sqlite3.connect(_resolve_path(output_db_path)) as conn:
                trajectory_analysis_kg["cluster_contrasts_df"].to_sql(
                    f"{prefix}_trajectory_lmm_tests_kg", conn, if_exists="replace", index=False
                )
                trajectory_analysis_pct["cluster_contrasts_df"].to_sql(
                    f"{prefix}_trajectory_lmm_tests_pct", conn, if_exists="replace", index=False
                )
                trajectory_analysis_pct["cluster_contrasts_df"].to_sql(
                    f"{prefix}_trajectory_lmm_tests", conn, if_exists="replace", index=False
                )
            print(f"  ✓ Saved LMM Trajectory Tests to DB: '{prefix}_trajectory_lmm_tests_kg' & '{prefix}_trajectory_lmm_tests_pct'")
        except Exception as e:
            print(f"Warning: Failed to save trajectory test table to database: {e}")

    # 4. Regression Outcome Models
    reg_table_name = f"{prefix}_outcome_regressions"
    reg_df = fit_outcome_regressions(
        cohort_df=cohort_df,
        cluster_col="cluster_id",
        reference_cluster=reference_cluster,
        adjust_for_covariates=adjust_for_covariates,
        output_db_path=output_db_path,
        output_table_name=reg_table_name,
        cluster_config_path=cluster_config_path,
        save_to_db=save_to_db,
        fdr_adjust=fdr_adjust,
    )

    # 5. Kaplan-Meier Survival Analysis for 10% Weight Loss
    fig_km, km_summary_df = plot_cluster_kaplan_meier(
        cohort_df=cohort_df,
        cluster_col="cluster_id",
        output_filepath=os.path.join(out_dir, f"kaplan_meier_10pct_wl_{prefix}_{cutoff_tag}.png") if out_dir else None,
        cluster_config_path=cluster_config_path,
        max_days=cutoff_days,
        cumulative_event=True,
        dpi=dpi,
        save_svg=save_svg,
    )

    # Save KM summary table to SQLite
    if save_to_db and output_db_path:
        km_table_name = f"{prefix}_km_10pct_wl_summary"
        with sqlite3.connect(_resolve_path(output_db_path)) as conn:
            km_summary_df.to_sql(km_table_name, conn, if_exists="replace", index=False)
        print(f"  ✓ Saved Kaplan-Meier Summary Table: '{km_table_name}' in '{output_db_path}'")

    print("\n" + "=" * 80)
    print("CLUSTER MODELING PIPELINE EXECUTION COMPLETED SUCCESSFULLY!")
    print("=" * 80 + "\n")

    return {
        "trajectory_df": trajectory_df,
        "cohort_df": cohort_df,
        "lmm_result_kg": lmm_result_kg,
        "lmm_result_pct": lmm_result_pct,
        "lmm_result": lmm_result_pct,
        "trajectory_analysis_kg": trajectory_analysis_kg,
        "trajectory_analysis_pct": trajectory_analysis_pct,
        "trajectory_statistical_analysis": trajectory_analysis_pct,
        "trajectory_tests_df": trajectory_analysis_pct["cluster_contrasts_df"],
        "nadir_metrics_df": nadir_summary_df,
        "patient_nadir_df": patient_nadir_df,
        "regression_results_df": reg_df,
        "km_summary_df": km_summary_df,
        "figures": {
            "spaghetti_kg": fig_spaghetti_kg,
            "spaghetti_pct": fig_spaghetti_pct,
            "lmm_predicted_kg": fig_lmm_kg,
            "lmm_predicted_pct": fig_lmm_pct,
            "kaplan_meier": fig_km,
        },
    }


# =============================================================================
# PART 6: LMM SENSITIVITY ANALYSES (MEASUREMENT AVAILABILITY, DROPOUT & BINNING)
# =============================================================================

def _format_median_iqr(series: pd.Series, decimals: int = 1) -> str:
    """Formats a numeric pandas Series as 'Median [Q1 - Q3]'."""
    clean = series.dropna()
    if len(clean) == 0:
        return "N/A"
    med = float(clean.median())
    q1 = float(clean.quantile(0.25))
    q3 = float(clean.quantile(0.75))
    return f"{med:.{decimals}f} [{q1:.{decimals}f} - {q3:.{decimals}f}]"


def compute_measurement_availability_summary(
    trajectory_df: pd.DataFrame,
    cluster_col: str = "cluster_id",
    patient_id_col: str = "medical_record_id",
    days_col: str = "days_from_baseline",
    true_followup_col: str = "true_followup_days",
    cluster_config_path: Optional[Union[str, Dict]] = None,
    fdr_adjust: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Computes patient-level and cluster-level measurement availability and follow-up metrics
    (Median [IQR] and Kruskal-Wallis between-cluster comparison).

    Scientific Rationale:
    ---------------------
    In real-world longitudinal cohorts with self-weighing, irregular visit density and
    differential follow-up duration across clusters can influence linear mixed-effects model
    precision and Wald statistics. This function audits three patient-level metrics per cluster:
      1. Measurements per patient (count within the analyzed observation window).
      2. Weighing frequency / interval (patient-level median days between consecutive weigh-ins).
      3. Untruncated follow-up duration (total observed follow-up length in days).

    Parameters:
    -----------
    trajectory_df : pd.DataFrame
        Longitudinal trajectory DataFrame containing patient records, clusters, and visit days.
    cluster_col : str
        Cluster assignment column name (default: 'cluster_id').
    patient_id_col : str
        Unique patient/record identifier column (default: 'medical_record_id').
    days_col : str
        Measurement day relative to baseline column (default: 'days_from_baseline').
    true_followup_col : str
        Untruncated follow-up duration column computed prior to cutoff filtering.
    cluster_config_path : Optional[Union[str, Dict]]
        Cluster labels/colors config path or dict.

    Returns:
    --------
    Tuple[pd.DataFrame, pd.DataFrame]:
        - summary_df: Publication-ready table (Overall, per cluster, and Kruskal-Wallis p-values).
        - patient_metrics_df: Patient-level metrics dataframe for downstream auditing/export.
    """
    # 1. Verify required columns before processing
    required_cols = [patient_id_col, cluster_col, days_col]
    missing = [c for c in required_cols if c not in trajectory_df.columns]
    if missing:
        raise ValueError(f"Missing required columns for measurement availability summary: {missing}")

    cluster_config = load_cluster_config(cluster_config_path)
    fu_col = true_followup_col if true_followup_col in trajectory_df.columns else days_col

    # 2. Compute patient-level measurement count, median inter-measurement interval, and follow-up
    patient_rows = []
    sorted_df = trajectory_df.sort_values([patient_id_col, days_col])
    for pid, grp in sorted_df.groupby(patient_id_col, observed=True):
        cid = grp[cluster_col].iloc[0]
        days_vals = grp[days_col].dropna().sort_values().values
        n_meas = int(len(days_vals))

        # Consecutive day gaps between measurements (requires >= 2 measurements)
        if n_meas >= 2:
            diffs = np.diff(days_vals)
            # Retain non-negative consecutive intervals
            valid_diffs = diffs[diffs >= 0]
            med_interval = float(np.median(valid_diffs)) if len(valid_diffs) > 0 else np.nan
        else:
            med_interval = np.nan

        fu_days = float(grp[fu_col].max())
        patient_rows.append({
            patient_id_col: pid,
            cluster_col: cid,
            "cluster_label": get_cluster_label(cid, cluster_config),
            "n_measurements": n_meas,
            "median_interval_days": med_interval,
            "followup_days": fu_days,
        })

    patient_metrics_df = pd.DataFrame(patient_rows)
    clusters = sorted(patient_metrics_df[cluster_col].unique())

    def _summarize_group(sub: pd.DataFrame, label: str) -> Dict[str, Any]:
        n_pts = len(sub)
        n_with_int = int(sub["median_interval_days"].notna().sum())
        return {
            "Group": label,
            "N_Patients": n_pts,
            "Total_Measurements": int(sub["n_measurements"].sum()),
            "Measurements_per_Patient_Median_IQR": _format_median_iqr(sub["n_measurements"], decimals=1),
            "Meas_Median": round(float(sub["n_measurements"].median()), 2) if n_pts > 0 else np.nan,
            "Meas_Q1": round(float(sub["n_measurements"].quantile(0.25)), 2) if n_pts > 0 else np.nan,
            "Meas_Q3": round(float(sub["n_measurements"].quantile(0.75)), 2) if n_pts > 0 else np.nan,
            "N_Patients_With_Intervals": n_with_int,
            "Interval_Days_Median_IQR": _format_median_iqr(sub["median_interval_days"], decimals=1),
            "Interval_Median": round(float(sub["median_interval_days"].median()), 2) if n_with_int > 0 else np.nan,
            "Interval_Q1": round(float(sub["median_interval_days"].quantile(0.25)), 2) if n_with_int > 0 else np.nan,
            "Interval_Q3": round(float(sub["median_interval_days"].quantile(0.75)), 2) if n_with_int > 0 else np.nan,
            "Followup_Days_Median_IQR": _format_median_iqr(sub["followup_days"], decimals=1),
            "Followup_Median": round(float(sub["followup_days"].median()), 2) if n_pts > 0 else np.nan,
            "Followup_Q1": round(float(sub["followup_days"].quantile(0.25)), 2) if n_pts > 0 else np.nan,
            "Followup_Q3": round(float(sub["followup_days"].quantile(0.75)), 2) if n_pts > 0 else np.nan,
            "Followup_Mean_SD": (
                f"{sub['followup_days'].mean():.1f} (+/- {sub['followup_days'].std():.1f})"
                if n_pts > 0
                else "N/A"
            ),
        }

    # 3. Build Overall + Per-Cluster rows
    summary_rows = [_summarize_group(patient_metrics_df, "Overall Population")]
    for cid in clusters:
        c_sub = patient_metrics_df[patient_metrics_df[cluster_col] == cid]
        summary_rows.append(_summarize_group(c_sub, get_cluster_label(cid, cluster_config)))

    # 4. Kruskal-Wallis omnibus tests across clusters for each metric
    def _kw_raw_p(col: str) -> float:
        groups = [
            patient_metrics_df.loc[patient_metrics_df[cluster_col] == cid, col].dropna().values
            for cid in clusters
        ]
        groups = [g for g in groups if len(g) > 0]
        if len(groups) < 2:
            return np.nan
        try:
            _, pval = stats.kruskal(*groups)
            return float(pval)
        except Exception:
            return np.nan

    def _fmt_p(pval: float, prefix: str = "p") -> str:
        if pd.isna(pval):
            return "N/A"
        return f"{prefix} < 0.0001" if pval < 0.0001 else f"{prefix} = {pval:.4f}"

    kw_cols = ["n_measurements", "median_interval_days", "followup_days"]
    kw_raw_ps = [_kw_raw_p(c) for c in kw_cols]
    kw_final_ps = _apply_fdr_bh(kw_raw_ps) if fdr_adjust else np.asarray(kw_raw_ps, dtype=float)
    p_prefix = "p_FDR" if fdr_adjust else "p"
    kw_label = (
        "Kruskal-Wallis p_FDR (BH-FDR across 3 metrics)"
        if fdr_adjust
        else "Kruskal-Wallis p-value (across clusters)"
    )

    summary_rows.append({
        "Group": kw_label,
        "N_Patients": np.nan,
        "Total_Measurements": np.nan,
        "Measurements_per_Patient_Median_IQR": _fmt_p(kw_final_ps[0], prefix=p_prefix),
        "Meas_Median": np.nan,
        "Meas_Q1": np.nan,
        "Meas_Q3": np.nan,
        "N_Patients_With_Intervals": np.nan,
        "Interval_Days_Median_IQR": _fmt_p(kw_final_ps[1], prefix=p_prefix),
        "Interval_Median": np.nan,
        "Interval_Q1": np.nan,
        "Interval_Q3": np.nan,
        "Followup_Days_Median_IQR": _fmt_p(kw_final_ps[2], prefix=p_prefix),
        "Followup_Median": np.nan,
        "Followup_Q1": np.nan,
        "Followup_Q3": np.nan,
        "Followup_Mean_SD": "",
    })

    summary_df = pd.DataFrame(summary_rows)

    # 5. Print diagnostics
    print("\n" + "=" * 80)
    print("MEASUREMENT AVAILABILITY & FOLLOW-UP DURATION SUMMARY (MEDIAN [IQR])")
    print("=" * 80)
    disp_cols = [
        "Group",
        "N_Patients",
        "Total_Measurements",
        "Measurements_per_Patient_Median_IQR",
        "Interval_Days_Median_IQR",
        "Followup_Days_Median_IQR",
        "Followup_Mean_SD",
    ]
    print(summary_df[disp_cols].to_string(index=False))
    print("=" * 80 + "\n")

    return summary_df, patient_metrics_df


def compare_dropout_vs_retainer_trajectories(
    trajectory_df: pd.DataFrame,
    retention_threshold_days: int = 60,
    body_weight_col: str = "weight_kg",
    adjust_for_covariates: bool = False,
    time_degree: int = 2,
    patient_id_col: str = "medical_record_id",
    days_col: str = "days_from_baseline",
    true_followup_col: str = "true_followup_days",
    output_filepath: Optional[str] = None,
    title_suffix: str = "",
    show_ci: bool = True,
    figsize: Tuple[int, int] = (10, 6.5),
    dpi: int = 600,
    save_svg: bool = True,
) -> Dict[str, Any]:
    """
    Pattern-mixture informative dropout sensitivity analysis: directly compares early weight
    trajectories (0 to retention_threshold_days) between Early Dropouts
    (true_followup_days < retention_threshold_days) and Retainers
    (true_followup_days >= retention_threshold_days) using a linear mixed-effects model.

    Scientific Rationale:
    ---------------------
    Standard LMMs rely on the Missing At Random (MAR) assumption. Comparing the early
    weight-change curves of patients who subsequently drop out before day T against patients
    retained to day T or beyond directly tests whether attrition is associated with worse
    (or different) early weight-loss trajectories (informative dropout).

    Parameters:
    -----------
    trajectory_df : pd.DataFrame
        Longitudinal trajectory DataFrame (must contain patient_id_col, days_col, body_weight_col).
    retention_threshold_days : int
        Follow-up threshold in days separating Early Dropouts (< T) from Retainers (>= T) (default: 60).
    body_weight_col : str
        Outcome variable ('weight_kg' or 'weight_loss_pct').
    adjust_for_covariates : bool
        Whether to adjust for age, sex_f, and baseline_bmi.
    time_degree : int
        Polynomial degree for the B-spline time basis (default: 2, quadratic).
    patient_id_col : str
        Grouping ID column for random effects (default: 'medical_record_id').
    days_col : str
        Follow-up day column (default: 'days_from_baseline').
    true_followup_col : str
        Untruncated follow-up duration column (default: 'true_followup_days').
    output_filepath : Optional[str]
        Destination path to save 300 DPI PNG plot.
    title_suffix : str
        Extra descriptor appended to figure title.
    show_ci : bool
        Whether to render 95% confidence bands around each group curve.
    figsize : Tuple[int, int]
        Figure size dimensions.

    Returns:
    --------
    Dict[str, Any]:
        Dictionary containing fitted 'lmm_result', 'stats_row' (dict), 'figure',
        'n_retainers', and 'n_dropouts'.
    """
    # 1. Verify required columns
    fu_col = true_followup_col if true_followup_col in trajectory_df.columns else days_col
    required_cols = [patient_id_col, days_col, body_weight_col, fu_col]
    missing = [c for c in required_cols if c not in trajectory_df.columns]
    if missing:
        raise ValueError(f"Missing required columns for dropout vs. retainer analysis: {missing}")

    # 2. Restrict to the shared early window (0..retention_threshold_days) and classify patients
    df_early = trajectory_df[trajectory_df[days_col] <= retention_threshold_days].copy()
    pt_fu_map = _extract_patient_followup_series(
        df=trajectory_df,
        group_cols=patient_id_col,
        days_col=days_col,
        true_followup_col=true_followup_col,
    )
    df_early["_pt_true_fu"] = df_early[patient_id_col].map(pt_fu_map)

    ret_label = f"Retainers (>={retention_threshold_days}d)"
    drop_label = f"Early Dropouts (<{retention_threshold_days}d)"
    df_early["retention_group"] = np.where(
        df_early["_pt_true_fu"] >= retention_threshold_days, ret_label, drop_label
    )
    df_early["retention_group"] = pd.Categorical(
        df_early["retention_group"], categories=[ret_label, drop_label], ordered=True
    )

    n_ret = int(df_early.loc[df_early["retention_group"] == ret_label, patient_id_col].nunique())
    n_drop = int(df_early.loc[df_early["retention_group"] == drop_label, patient_id_col].nunique())

    # 3. Build LMM formula matching the primary trajectory specification
    if time_degree == 2:
        time_spline = f"patsy.bs({days_col}, df=3, degree={time_degree})"
    else:
        unique_days = df_early[days_col].unique()
        knots = np.quantile(unique_days, [0.25, 0.5, 0.75])
        time_spline = f"patsy.bs({days_col}, knots={tuple(knots)}, degree={time_degree})"

    formula = f"{body_weight_col} ~ C(retention_group) * {time_spline}"
    if adjust_for_covariates:
        available_covs = [c for c in ["age", "sex_f", "baseline_bmi"] if c in df_early.columns]
        if available_covs:
            cov_terms = [f"C({c})" if c == "sex_f" else c for c in available_covs]
            formula += " + " + " + ".join(cov_terms)

    print("\n" + "-" * 80)
    print(f"INFORMATIVE DROPOUT CHECK: EARLY DROPOUTS vs. RETAINERS (0-{retention_threshold_days}d, {body_weight_col})")
    print("-" * 80)
    print(f"Retainers (>={retention_threshold_days}d):     n = {n_ret} patients")
    print(f"Early Dropouts (<{retention_threshold_days}d): n = {n_drop} patients")
    print(f"Formula:      {formula}")

    # 4. Fit LMM with random slope (RI+RS, time scaled to 30-day months) -> RI fallback
    df_early["_re_time_months"] = df_early[days_col] / 30.0
    re_structure = "RI+RS"
    rs_fallback_reason = "None (RI+RS converged cleanly)"
    try:
        model = smf.mixedlm(
            formula,
            data=df_early,
            groups=df_early[patient_id_col],
            re_formula="~_re_time_months",
        )
        result = model.fit(method=["powell", "lbfgs"], maxiter=500)
        is_cov_valid = False
        diag_reasons = []
        if not result.converged:
            diag_reasons.append("Powell+L-BFGS optimizer did not converge within maxiter=500")
        try:
            cov = result.cov_params()
            eigs = np.linalg.eigvals(cov)
            min_eig = float(np.min(np.real(eigs)))
            has_nan_bse = bool(np.any(np.isnan(result.bse)))
            if min_eig <= 0:
                diag_reasons.append(f"non-positive-definite covariance (min eigenvalue = {min_eig:.2e})")
            if has_nan_bse:
                diag_reasons.append("NaN standard errors")
            if hasattr(result, "cov_re") and result.cov_re is not None and result.cov_re.shape[0] >= 2:
                slope_var = float(np.asarray(result.cov_re, dtype=float)[1, 1])
                if slope_var < 1e-8:
                    diag_reasons.append(f"boundary random-slope variance ({slope_var:.2e})")
            if min_eig > 0 and not has_nan_bse:
                is_cov_valid = True
        except Exception as cov_e:
            diag_reasons.append(f"covariance inspection failed ({cov_e})")
            is_cov_valid = False
        if not result.converged or not is_cov_valid:
            re_structure = "RI"
            rs_fallback_reason = "; ".join(diag_reasons) if diag_reasons else "singular/non-positive-definite covariance"
            print(f"  ⚠️ Random slope model rejected ({rs_fallback_reason}). Falling back to random intercept only (RI)...")
            model = smf.mixedlm(formula, data=df_early, groups=df_early[patient_id_col], re_formula="~1")
            result = model.fit(method=["powell", "lbfgs"], maxiter=500)
    except Exception as e:
        re_structure = "RI"
        rs_fallback_reason = f"optimizer exception: {e}"
        print(f"  Note: Random slope optimization encountered: {e}. Falling back to random intercept only (RI)...")
        model = smf.mixedlm(formula, data=df_early, groups=df_early[patient_id_col], re_formula="~1")
        result = model.fit(method=["powell", "lbfgs"], maxiter=500)

    result.random_effects_structure = re_structure
    result.rs_fallback_reason = rs_fallback_reason
    re_desc = "RI+RS (Random Intercept + Slope)" if re_structure == "RI+RS" else "RI (Random Intercept Only)"
    print(f"  ✓ Model Structure: {re_desc} | Converged: {result.converged}")

    # 5. Wald tests for interaction (trajectory shape difference) and main effect (baseline difference)
    param_names = result.params.index.tolist()
    inter_terms = [p for p in param_names if ":" in p and "patsy.bs" in p]
    main_terms = [p for p in param_names if "retention_group" in p and ":" not in p]

    if inter_terms:
        w_int = result.wald_test(inter_terms)
        chi2_int, df_int, p_int = float(np.squeeze(w_int.statistic)), len(inter_terms), float(w_int.pvalue)
    else:
        chi2_int, df_int, p_int = np.nan, 0, np.nan

    if main_terms:
        w_main = result.wald_test(main_terms)
        chi2_main, df_main, p_main = float(np.squeeze(w_main.statistic)), len(main_terms), float(w_main.pvalue)
    else:
        chi2_main, df_main, p_main = np.nan, 0, np.nan

    p_int_str = "< 0.0001" if p_int < 0.0001 else f"= {p_int:.4f}"
    p_main_str = "< 0.0001" if p_main < 0.0001 else f"= {p_main:.4f}"
    print(f"  ✓ Trajectory Shape Difference (Group x Time): Wald Chi2 = {chi2_int:.2f} (df={df_int}), p {p_int_str}")
    print(f"  ✓ Baseline Difference (Group Main Effect):    Wald Chi2 = {chi2_main:.2f} (df={df_main}), p {p_main_str}")

    # 6. Render clean comparison figure
    use_pct = (body_weight_col == "weight_loss_pct")
    max_obs_day = float(df_early[days_col].max())
    day_ticks = _compute_30day_ticks(max_obs_day, step=30)
    x_pad = max(2.0, float(day_ticks[-1]) * 0.03)
    time_grid = np.linspace(df_early[days_col].min(), max_obs_day, 150)

    orig_di = getattr(result.model.data, "design_info", None)
    cov_fe = None
    if show_ci and orig_di is not None:
        try:
            fe_names = result.fe_params.index.tolist()
            cov_fe = result.cov_params().loc[fe_names, fe_names].values
        except Exception:
            cov_fe = None

    _apply_publication_style()
    fig, ax = plt.subplots(figsize=figsize)
    group_specs = [
        (ret_label, "#1f77b4", n_ret),
        (drop_label, "#d62728", n_drop),
    ]
    any_med = False

    for grp_lbl, grp_col, grp_n in group_specs:
        pred_df = pd.DataFrame({
            days_col: time_grid,
            "retention_group": pd.Categorical([grp_lbl] * len(time_grid), categories=[ret_label, drop_label], ordered=True),
        })
        if "age" in result.model.exog_names:
            pred_df["age"] = df_early["age"].median()
        if "C(sex_f)[T.1]" in result.model.exog_names or "C(sex_f)[T.1.0]" in result.model.exog_names:
            pred_df["sex_f"] = 1
        if "baseline_bmi" in result.model.exog_names:
            pred_df["baseline_bmi"] = df_early["baseline_bmi"].median()

        preds = np.asarray(result.predict(pred_df))
        se_pred = None
        if show_ci and cov_fe is not None and orig_di is not None:
            try:
                X = np.asarray(patsy.build_design_matrices([orig_di], pred_df)[0])
                var_pred = np.sum((X @ cov_fe) * X, axis=1)
                if np.all(var_pred >= 0) and not np.any(np.isnan(var_pred)):
                    se_pred = np.sqrt(var_pred)
            except Exception:
                se_pred = None

        sub_g = df_early[df_early["retention_group"] == grp_lbl]
        g_fus = _extract_patient_followup_series(sub_g, patient_id_col, days_col=days_col, true_followup_col=true_followup_col)
        g_mean_fu = float(g_fus.mean()) if len(g_fus) > 0 else max_obs_day
        g_med_fu = float(g_fus.median()) if len(g_fus) > 0 else np.nan

        ci_low = preds - 1.96 * se_pred if se_pred is not None else None
        ci_high = preds + 1.96 * se_pred if se_pred is not None else None

        obs_mask = time_grid <= g_mean_fu
        ext_mask = time_grid > g_mean_fu
        x_obs, y_obs = time_grid[obs_mask], preds[obs_mask]

        ax.plot(x_obs, y_obs, color=grp_col, linewidth=2.8, label=f"{grp_lbl} (n={grp_n})", zorder=3)
        if ci_low is not None and len(x_obs) > 0:
            ax.fill_between(x_obs, ci_low[obs_mask], ci_high[obs_mask], color=grp_col, alpha=0.18, zorder=2)

        if np.any(ext_mask):
            x_ext, y_ext = time_grid[ext_mask], preds[ext_mask]
            if len(x_obs) > 0:
                x_ext = np.concatenate([[x_obs[-1]], x_ext])
                y_ext = np.concatenate([[y_obs[-1]], y_ext])
                ci_l_ext = np.concatenate([[ci_low[obs_mask][-1]], ci_low[ext_mask]]) if ci_low is not None else None
                ci_h_ext = np.concatenate([[ci_high[obs_mask][-1]], ci_high[ext_mask]]) if ci_high is not None else None
            else:
                ci_l_ext = ci_low[ext_mask] if ci_low is not None else None
                ci_h_ext = ci_high[ext_mask] if ci_high is not None else None
            ax.plot(x_ext, y_ext, color=grp_col, linewidth=1.8, linestyle="--", alpha=0.75, zorder=3)
            if ci_l_ext is not None:
                ax.fill_between(x_ext, ci_l_ext, ci_h_ext, color=grp_col, alpha=0.07, zorder=1)

        if pd.notna(g_med_fu) and (time_grid.min() <= g_med_fu <= time_grid.max()):
            y_med = float(np.interp(g_med_fu, time_grid, preds))
            ax.plot(
                g_med_fu, y_med, marker="o", markersize=6.0, color="#111111",
                markeredgecolor="#ffffff", markeredgewidth=0.9, linestyle="None", zorder=5,
            )
            any_med = True

    if any_med:
        ax.plot(
            [], [], marker="o", markersize=6.0, color="#111111",
            markeredgecolor="#ffffff", markeredgewidth=0.9, linestyle="None",
            label="Group median follow-up",
        )

    # Always indicate random-effects structure (RI vs. RI+RS) as a standard legend entry
    re_legend_lbl = "Random effects: RI+RS" if re_structure == "RI+RS" else "Random effects: RI only"
    ax.plot([], [], linestyle="None", marker="", label=re_legend_lbl)

    if use_pct:
        ax.axhline(0, color="#666666", linestyle="-", linewidth=0.8, alpha=0.6)
        ax.axhline(-5, color="#888888", linestyle="--", linewidth=0.7, alpha=0.5)
        ax.axhline(-10, color="#888888", linestyle=":", linewidth=0.7, alpha=0.5)

    metric_name = "Percentage weight loss" if use_pct else "Body weight"
    ylabel = "Predicted weight loss (%)" if use_pct else "Predicted body weight (kg)"
    p_disp = "p < 0.001" if p_int < 0.001 else f"p = {p_int:.4f}"
    ax.set_title(
        f"Informative Dropout Check: {metric_name} (0-{retention_threshold_days}d) {title_suffix}\n"
        f"Group × Time Spline: Wald χ² = {chi2_int:.2f} (df={df_int}), {p_disp} | Baseline p {p_main_str}".strip(),
        fontsize=13,
        fontweight="bold",
        pad=10,
    )
    ax.set_xlabel("Follow-up length (days)", fontsize=12.5)
    ax.set_ylabel(ylabel, fontsize=12.5)
    ax.tick_params(axis="both", labelsize=11.5)
    ax.set_xticks(day_ticks)
    ax.set_xlim(-x_pad, float(day_ticks[-1]) + x_pad)
    ax.legend(loc="upper right", fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()

    if output_filepath is not None:
        _save_publication_figure(
            fig=fig,
            dest_path=output_filepath,
            label="Dropout vs. Retainers Figure",
            dpi=dpi,
            save_svg=save_svg,
        )

    stats_row = {
        "Outcome": body_weight_col,
        "Window_Days": retention_threshold_days,
        "Adjusted": adjust_for_covariates,
        "Random_Effects": re_structure,
        "RS_Fallback_Reason": rs_fallback_reason,
        "N_Retainers": n_ret,
        "N_Early_Dropouts": n_drop,
        "N_Measurements": len(df_early),
        "Interaction_Wald_Chi2": round(chi2_int, 2) if pd.notna(chi2_int) else np.nan,
        "Interaction_df": df_int,
        "Interaction_p_value": p_int,
        "Baseline_Wald_Chi2": round(chi2_main, 2) if pd.notna(chi2_main) else np.nan,
        "Baseline_df": df_main,
        "Baseline_p_value": p_main,
    }

    return {
        "lmm_result": result,
        "stats_row": stats_row,
        "figure": fig,
        "n_retainers": n_ret,
        "n_dropouts": n_drop,
    }


def aggregate_trajectories_by_time_bins(
    trajectory_df: pd.DataFrame,
    bin_width_days: int = 14,
    patient_id_col: str = "patient_id",
    medical_record_id_col: str = "medical_record_id",
    cluster_col: str = "cluster_id",
    days_col: str = "days_from_baseline",
    body_weight_col: str = "weight_kg",
) -> pd.DataFrame:
    """
    Aggregates repeated longitudinal measurements to at most one mean weight per patient
    per fixed time bin (e.g., 14-day biweekly or 21-day triweekly bins), while preserving
    each patient's exact Day 0 baseline measurement.

    Scientific Rationale:
    ---------------------
    In a random-intercept LMM, patients who self-weigh daily contribute many more rows than
    patients who weigh infrequently, which can narrow standard errors and inflate Wald
    chi-square statistics. Downsampling each patient's longitudinal record to 1 averaged
    observation per bin_width_days equalizes measurement density across patients and tests
    whether cluster trajectory differences persist independently of weighing frequency.

    Parameters:
    -----------
    trajectory_df : pd.DataFrame
        Longitudinal trajectory DataFrame.
    bin_width_days : int
        Width of each post-baseline aggregation bin in days (e.g., 7, 14, or 21).
        Day 0 is always retained as Bin 0; post-baseline days map to
        Bin 1 = [1..bin_width_days], Bin 2 = [bin_width_days+1..2*bin_width_days], etc.
    patient_id_col : str
        Patient identifier column (default: 'patient_id').
    medical_record_id_col : str
        Medical record identifier column (default: 'medical_record_id').
    cluster_col : str
        Cluster ID column (default: 'cluster_id').
    days_col : str
        Follow-up day column (default: 'days_from_baseline').
    body_weight_col : str
        Body weight column in kg (default: 'weight_kg').

    Returns:
    --------
    pd.DataFrame:
        Time-binned trajectory DataFrame preserving all static covariates and untruncated
        'true_followup_days', ready for fit_trajectory_mixed_model().
    """
    if bin_width_days <= 0:
        raise ValueError(f"bin_width_days must be a positive integer, got {bin_width_days}.")

    required_cols = [medical_record_id_col, cluster_col, days_col, body_weight_col]
    missing = [c for c in required_cols if c not in trajectory_df.columns]
    if missing:
        raise ValueError(f"Missing required columns for time-bin aggregation: {missing}")

    df_tmp = trajectory_df.copy()

    # Keep Day 0 as Bin 0 so baseline intercepts remain exact; bin positive days by bin_width_days
    df_tmp["_time_bin"] = np.where(
        df_tmp[days_col] <= 0,
        0,
        ((df_tmp[days_col] - 1) // bin_width_days) + 1,
    ).astype(int)

    # Define aggregation mapping across dynamic outcome columns and static patient metadata
    group_keys = [c for c in [patient_id_col, medical_record_id_col, cluster_col, "_time_bin"] if c in df_tmp.columns]
    agg_dict: Dict[str, Any] = {
        days_col: "mean",
        body_weight_col: "mean",
    }
    if "weight_loss_pct" in df_tmp.columns:
        agg_dict["weight_loss_pct"] = "mean"

    static_cols = [
        "true_followup_days",
        "baseline_weight_measured",
        "baseline_weight_kg",
        "baseline_bmi",
        "age",
        "sex_f",
    ]
    for sc in static_cols:
        if sc in df_tmp.columns:
            agg_dict[sc] = "first"

    binned_df = (
        df_tmp.groupby(group_keys, observed=True, as_index=False)
        .agg(agg_dict)
        .drop(columns=["_time_bin"])
        .sort_values([medical_record_id_col, days_col])
        .reset_index(drop=True)
    )

    # Diagnostics comparing measurement density before vs. after binning
    raw_rows = len(trajectory_df)
    bin_rows = len(binned_df)
    pct_reduction = (1.0 - bin_rows / raw_rows) * 100.0 if raw_rows > 0 else 0.0
    med_before = trajectory_df.groupby(medical_record_id_col).size().median()
    med_after = binned_df.groupby(medical_record_id_col).size().median()

    print(
        f"  ✓ Time-Bin Aggregation ({bin_width_days}-day bins): "
        f"{raw_rows} -> {bin_rows} rows (-{pct_reduction:.1f}%) | "
        f"Median rows/patient: {med_before:.1f} -> {med_after:.1f} | "
        f"Unique records preserved: {binned_df[medical_record_id_col].nunique()}"
    )

    return binned_df


def run_lmm_sensitivity_analyses(
    source_db_path: str = "../p1_dbs/pnk_db2_p1_in_2025.sqlite",
    labels_db_path: Optional[str] = None,
    output_dir: str = "../p1_outputs/cluster_modeling",
    sensitivity_subdir: str = "lmm_sensitivity",
    cluster_table: str = "jaccard_gower_cluster_labels",
    measurements_table: str = "measurements_p1",
    cohort_table: str = "timetoevent_eb_wgc_compl",
    distance_config: str = "wgc067_eb033",
    algorithm: str = "pam",
    k: int = 5,
    cutoff_days: Optional[int] = 180,
    retention_threshold_days: int = 60,
    bin_width_days: Union[int, List[int], Tuple[int, ...]] = (14, 21),
    adjust_for_covariates: bool = False,
    time_degree: int = 2,
    cluster_config_path: Optional[Union[str, Dict]] = None,
    ci_bands: bool = True,
    show_n_in_observation: bool = True,
    fdr_adjust: bool = True,
    dpi: int = 600,
    save_svg: bool = True,
) -> Dict[str, Any]:
    """
    Executes a standalone suite of LMM sensitivity analyses addressing differential follow-up,
    informative dropout, and irregular measurement availability, saving all figures and a
    consolidated multi-sheet Excel summary into a dedicated subfolder of output_dir.

    Sensitivity Analyses Executed:
    ------------------------------
    1. Measurement Availability & Follow-Up Table (exported to Excel):
       - Per-cluster and overall Median [IQR] for measurements/patient, weighing interval
         (days between consecutive measurements), and untruncated follow-up duration, with
         Kruskal-Wallis tests across clusters.
    2. Direct Informative Dropout Check (Early Dropouts vs. Retainers):
       - Compares 0..retention_threshold_days trajectories of patients who dropped out before
         retention_threshold_days against patients retained >= retention_threshold_days
         (both weight_kg and weight_loss_pct).
    3. Subgroup Cluster LMM Refits:
       - Refits cluster LMMs separately within:
         (a) Retainers-only (true_followup_days >= retention_threshold_days), and
         (b) Early-Dropouts-only (true_followup_days < retention_threshold_days),
         for both absolute body weight (kg) and percentage weight loss (%).
    4. Time-Binned Measurement Aggregation LMMs:
       - Aggregates each patient's weigh-ins to 1 mean value per bin_width_days (e.g., 14d
         and/or 21d bins, keeping Day 0 exact) and refits cluster LMMs for both kg and %.

    Parameters:
    -----------
    source_db_path : str
        SQLite database containing measurements and cohort outcomes.
    labels_db_path : Optional[str]
        SQLite database containing cluster assignments (defaults to source_db_path).
    output_dir : str
        Primary LMM output directory; sensitivity outputs are placed inside sensitivity_subdir.
    sensitivity_subdir : str
        Subfolder name created inside output_dir (default: 'lmm_sensitivity').
    cluster_table : str
        SQLite table with cluster labels.
    measurements_table : str
        SQLite table with repeated weight measurements.
    cohort_table : str
        SQLite table with cohort clinical metadata.
    distance_config : str
        Hybrid distance weighting identifier (e.g., 'wgc067_eb033').
    algorithm : str
        Clustering algorithm ('pam' or 'hclust_complete').
    k : int
        Number of clusters (e.g., 5).
    cutoff_days : Optional[int]
        Maximum follow-up days retained for trajectory modeling (e.g., 180 or None).
    retention_threshold_days : int
        Cutoff in days separating Early Dropouts (< T) vs. Retainers (>= T) (default: 60).
    bin_width_days : Union[int, List[int], Tuple[int, ...]]
        Bin width(s) in days for measurement aggregation LMMs (e.g., 14, 21, or [14, 21]).
    adjust_for_covariates : bool
        Whether to adjust sensitivity LMMs for age, sex_f, and baseline_bmi.
    time_degree : int
        Quadratic/cubic spline degree (default: 2).
    cluster_config_path : Optional[Union[str, Dict]]
        Optional custom cluster labels/colors mapping.
    ci_bands : bool
        Whether to render 95% confidence bands on sensitivity trajectory plots.
    show_n_in_observation : bool
        Whether to render the monthly 'In observation, n (%)' table under cluster LMM plots.
    fdr_adjust : bool
        Whether to apply Benjamini-Hochberg FDR adjustment across multiple-testing families
        (measurement availability Kruskal-Wallis tests, per-cluster LMM contrasts, dropout vs.
        retainer comparisons, and sensitivity overview omnibus tests) (default: True).

    Returns:
    --------
    Dict[str, Any]:
        Dictionary containing summary tables, Excel path, subgroup/binned LMM results, and figures.
    """
    if labels_db_path is None:
        labels_db_path = source_db_path

    base_out_dir = _resolve_path(output_dir)
    sens_dir = os.path.join(base_out_dir, sensitivity_subdir)
    os.makedirs(sens_dir, exist_ok=True)

    clean_dist = distance_config.replace("hybrid_", "")
    prefix = f"{algorithm}_{clean_dist}_k{k}"
    cutoff_tag = f"{cutoff_days}d" if cutoff_days is not None else "full"
    cutoff_label = f"{cutoff_days}-Day Cutoff" if cutoff_days is not None else "Full Follow-Up"
    adj_label = "Adjusted" if adjust_for_covariates else "Unadjusted"
    adj_tag = "adj" if adjust_for_covariates else "unadj"

    bin_widths = [int(bin_width_days)] if isinstance(bin_width_days, (int, np.integer)) else [int(b) for b in bin_width_days]

    print("\n" + "#" * 80)
    print(f"STARTING LMM SENSITIVITY ANALYSES SUITE: {prefix.upper()} ({cutoff_label}, {adj_label})")
    print(f"Output Subfolder: {sens_dir}")
    print("#" * 80)

    # 1. Load trajectory data (with untruncated true_followup_days computed prior to cutoff)
    trajectory_df, cohort_df = load_and_prepare_trajectory_data(
        cluster_db_path=labels_db_path,
        measurements_db_path=source_db_path,
        cluster_table=cluster_table,
        measurements_table=measurements_table,
        cohort_table=cohort_table,
        weight=distance_config,
        algorithm=algorithm,
        k=k,
        cutoff_days=cutoff_days,
    )

    figures: Dict[str, plt.Figure] = {}
    overview_rows: List[Dict[str, Any]] = []
    contrast_sheets: Dict[str, pd.DataFrame] = {}

    # -------------------------------------------------------------------------
    # STEP 1: MEASUREMENT AVAILABILITY & FOLLOW-UP DURATION SUMMARY TABLE
    # -------------------------------------------------------------------------
    avail_summary_df, patient_metrics_df = compute_measurement_availability_summary(
        trajectory_df=trajectory_df,
        cluster_col="cluster_id",
        patient_id_col="medical_record_id",
        days_col="days_from_baseline",
        true_followup_col="true_followup_days",
        cluster_config_path=cluster_config_path,
        fdr_adjust=fdr_adjust,
    )

    # -------------------------------------------------------------------------
    # STEP 2: DIRECT EARLY DROPOUTS vs. RETAINERS COMPARISON (0..T DAYS)
    # -------------------------------------------------------------------------
    dropout_comp_results: Dict[str, Any] = {}
    dropout_comp_rows: List[Dict[str, Any]] = []
    for outcome_col, out_tag, out_lbl in [
        ("weight_kg", "kg", "Absolute kg"),
        ("weight_loss_pct", "pct", "% Weight Loss"),
    ]:
        comp_res = compare_dropout_vs_retainer_trajectories(
            trajectory_df=trajectory_df,
            retention_threshold_days=retention_threshold_days,
            body_weight_col=outcome_col,
            adjust_for_covariates=adjust_for_covariates,
            time_degree=time_degree,
            patient_id_col="medical_record_id",
            days_col="days_from_baseline",
            true_followup_col="true_followup_days",
            output_filepath=os.path.join(
                sens_dir,
                f"sens_dropout_vs_retainers_{out_tag}_{prefix}_{retention_threshold_days}d_{adj_tag}.png",
            ),
            title_suffix=f"({prefix}, {adj_label}, {out_lbl})",
            show_ci=ci_bands,
            dpi=dpi,
            save_svg=save_svg,
        )
        dropout_comp_results[out_tag] = comp_res
        dropout_comp_rows.append(comp_res["stats_row"])
        figures[f"dropout_vs_retainers_{out_tag}"] = comp_res["figure"]

    dropout_comp_df = pd.DataFrame(dropout_comp_rows)
    if fdr_adjust and not dropout_comp_df.empty:
        dropout_comp_df["Interaction_p_fdr"] = _apply_fdr_bh(dropout_comp_df["Interaction_p_value"].values)
        dropout_comp_df["Baseline_p_fdr"] = _apply_fdr_bh(dropout_comp_df["Baseline_p_value"].values)

    # Helper to run, log, and plot a cluster LMM sensitivity scenario
    def _run_cluster_lmm_scenario(
        sub_df: pd.DataFrame,
        scenario_key: str,
        scenario_label: str,
        file_prefix: str,
        sheet_prefix: str,
    ) -> Dict[str, Any]:
        scenario_out: Dict[str, Any] = {}
        n_pts = int(sub_df["medical_record_id"].nunique())
        n_rows = int(len(sub_df))

        for outcome_col, out_tag, out_lbl, is_pct in [
            ("weight_kg", "kg", "Absolute kg", False),
            ("weight_loss_pct", "pct", "% Weight Loss", True),
        ]:
            print(f"\n>>> Sensitivity Scenario: {scenario_label} | Outcome: {out_lbl} (n={n_pts} pts, {n_rows} rows)")
            try:
                lmm_res, df_mod = fit_trajectory_mixed_model(
                    trajectory_df=sub_df,
                    body_weight_col=outcome_col,
                    use_deviation_coding=True,
                    adjust_for_covariates=adjust_for_covariates,
                    time_degree=time_degree,
                )
                analysis = analyze_trajectory_mixed_model(
                    lmm_result=lmm_res,
                    df_model=df_mod,
                    use_deviation_coding=True,
                    patient_id_col="medical_record_id",
                    cluster_config_path=cluster_config_path,
                    body_weight_col=outcome_col,
                    fdr_adjust=fdr_adjust,
                )
                fig = plot_lmm_predicted_trajectories(
                    lmm_result=lmm_res,
                    df_model=df_mod,
                    output_filepath=os.path.join(
                        sens_dir,
                        f"{file_prefix}_{out_tag}_{prefix}_{cutoff_tag}_{adj_tag}.png",
                    ),
                    cluster_config_path=cluster_config_path,
                    title_suffix=f"({scenario_label}, {cutoff_label}, {adj_label}, {out_lbl})",
                    stats_summary=analysis,
                    dashing_cutoff="cluster_mean",
                    show_ci=ci_bands,
                    use_pct=is_pct,
                    patient_id_col="medical_record_id",
                    show_n_in_observation=show_n_in_observation,
                    fdr_adjust=fdr_adjust,
                    dpi=dpi,
                    save_svg=save_svg,
                )

                omni_t = analysis["omnibus_trajectory"]
                omni_b = analysis["omnibus_baseline"]
                re_struct = getattr(lmm_res, "random_effects_structure", analysis.get("random_effects_structure", "RI"))
                rs_reason = getattr(lmm_res, "rs_fallback_reason", "")
                overview_rows.append({
                    "Scenario": scenario_label,
                    "Outcome": outcome_col,
                    "Adjusted": adjust_for_covariates,
                    "Random_Effects": re_struct,
                    "RS_Fallback_Reason": rs_reason,
                    "N_Patients": n_pts,
                    "N_Measurements": n_rows,
                    "Converged": bool(lmm_res.converged),
                    "Trajectory_Wald_Chi2": round(omni_t["chi2"], 2) if pd.notna(omni_t["chi2"]) else np.nan,
                    "Trajectory_df": omni_t["df"],
                    "Trajectory_p_value": omni_t["p_value"],
                    "Baseline_Wald_Chi2": round(omni_b["chi2"], 2) if pd.notna(omni_b["chi2"]) else np.nan,
                    "Baseline_df": omni_b["df"],
                    "Baseline_p_value": omni_b["p_value"],
                })
                sheet_name = f"{sheet_prefix}_{out_tag}"[:31]
                contrast_sheets[sheet_name] = analysis["cluster_contrasts_df"]
                figures[f"{scenario_key}_{out_tag}"] = fig
                scenario_out[out_tag] = {"lmm_result": lmm_res, "analysis": analysis, "figure": fig}
            except Exception as e:
                print(f"  ⚠️ Warning: Sensitivity scenario '{scenario_label}' ({outcome_col}) failed: {e}")
                overview_rows.append({
                    "Scenario": scenario_label,
                    "Outcome": outcome_col,
                    "Adjusted": adjust_for_covariates,
                    "Random_Effects": "Failed",
                    "RS_Fallback_Reason": str(e),
                    "N_Patients": n_pts,
                    "N_Measurements": n_rows,
                    "Converged": False,
                    "Trajectory_Wald_Chi2": np.nan,
                    "Trajectory_df": np.nan,
                    "Trajectory_p_value": np.nan,
                    "Baseline_Wald_Chi2": np.nan,
                    "Baseline_df": np.nan,
                    "Baseline_p_value": np.nan,
                })
        return scenario_out

    # -------------------------------------------------------------------------
    # STEP 3: SUBGROUP CLUSTER LMMs (RETAINERS-ONLY & EARLY-DROPOUTS-ONLY)
    # -------------------------------------------------------------------------
    retainers_df = trajectory_df[trajectory_df["true_followup_days"] >= retention_threshold_days].copy()
    dropouts_df = trajectory_df[trajectory_df["true_followup_days"] < retention_threshold_days].copy()

    retainers_res = _run_cluster_lmm_scenario(
        sub_df=retainers_df,
        scenario_key=f"retainers_{retention_threshold_days}d",
        scenario_label=f"Retainers >={retention_threshold_days}d",
        file_prefix=f"sens_retainers_ge{retention_threshold_days}d_lmm",
        sheet_prefix=f"Retain_ge{retention_threshold_days}d",
    )
    dropouts_res = _run_cluster_lmm_scenario(
        sub_df=dropouts_df,
        scenario_key=f"early_dropouts_{retention_threshold_days}d",
        scenario_label=f"Early Dropouts <{retention_threshold_days}d",
        file_prefix=f"sens_early_dropouts_lt{retention_threshold_days}d_lmm",
        sheet_prefix=f"Drop_lt{retention_threshold_days}d",
    )

    # -------------------------------------------------------------------------
    # STEP 4: TIME-BINNED AGGREGATED CLUSTER LMMs (e.g., 14-DAY & 21-DAY BINS)
    # -------------------------------------------------------------------------
    binned_results: Dict[int, Any] = {}
    for bw in bin_widths:
        print("\n" + "-" * 80)
        print(f"AGGREGATING TRAJECTORIES INTO {bw}-DAY TIME BINS")
        print("-" * 80)
        binned_df = aggregate_trajectories_by_time_bins(
            trajectory_df=trajectory_df,
            bin_width_days=bw,
            patient_id_col="patient_id",
            medical_record_id_col="medical_record_id",
            cluster_col="cluster_id",
            days_col="days_from_baseline",
            body_weight_col="weight_kg",
        )
        binned_results[bw] = _run_cluster_lmm_scenario(
            sub_df=binned_df,
            scenario_key=f"binned_{bw}d",
            scenario_label=f"Time-Binned ({bw}d bins)",
            file_prefix=f"sens_binned_{bw}d_lmm",
            sheet_prefix=f"Bin_{bw}d",
        )

    overview_df = pd.DataFrame(overview_rows)
    if fdr_adjust and not overview_df.empty:
        overview_df["Trajectory_p_fdr"] = _apply_fdr_bh(overview_df["Trajectory_p_value"].values)
        overview_df["Baseline_p_fdr"] = _apply_fdr_bh(overview_df["Baseline_p_value"].values)

    # -------------------------------------------------------------------------
    # STEP 5: EXPORT CONSOLIDATED MULTI-SHEET EXCEL WORKBOOK
    # -------------------------------------------------------------------------
    excel_path = os.path.join(sens_dir, f"lmm_sensitivity_summary_{prefix}_{cutoff_tag}_{adj_tag}.xlsx")
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        avail_summary_df.to_excel(writer, sheet_name="Measurement_Availability", index=False)
        patient_metrics_df.to_excel(writer, sheet_name="Patient_Availability_Raw", index=False)
        dropout_comp_df.to_excel(writer, sheet_name="Dropout_vs_Retainers", index=False)
        overview_df.to_excel(writer, sheet_name="LMM_Sensitivity_Overview", index=False)
        for sh_name, c_df in contrast_sheets.items():
            c_df.to_excel(writer, sheet_name=sh_name, index=False)

    print("\n" + "=" * 80)
    print("LMM SENSITIVITY ANALYSES COMPLETED SUCCESSFULLY!")
    print("=" * 80)
    print("OVERVIEW OF SUBGROUP & TIME-BINNED CLUSTER LMM OMNIBUS TESTS:")
    print(overview_df.to_string(index=False))
    print(f"\n  ✓ Saved Consolidated Excel Workbook: '{excel_path}'")
    print(f"  ✓ Saved {len(figures)} Sensitivity Figures in: '{sens_dir}'")
    print("=" * 80 + "\n")

    return {
        "sensitivity_dir": sens_dir,
        "excel_path": excel_path,
        "measurement_availability_df": avail_summary_df,
        "patient_availability_df": patient_metrics_df,
        "dropout_vs_retainers_df": dropout_comp_df,
        "dropout_vs_retainers_results": dropout_comp_results,
        "sensitivity_overview_df": overview_df,
        "retainers_results": retainers_res,
        "early_dropouts_results": dropouts_res,
        "binned_results": binned_results,
        "figures": figures,
    }


# =============================================================================
# CLI TEST EXECUTION
# =============================================================================

if __name__ == "__main__":
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    in_db = os.path.join(base_dir, "p1_dbs", "pnk_db2_p1_in_2025.sqlite")
    out_db = os.path.join(base_dir, "p1_dbs", "pnk_db2_p1_out_2025.sqlite")
    out_dir = os.path.join(base_dir, "p1_outputs", "cluster_modeling_test")

    results = run_cluster_modeling_pipeline(
        source_db_path=in_db,
        labels_db_path=in_db,
        output_db_path=out_db,
        output_dir=out_dir,
        distance_config="wgc067_eb033",
        algorithm="pam",
        k=5,
        cutoff_days=180,
        save_to_db=True,
    )
