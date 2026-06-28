import os
import re
import zlib
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import matplotlib as mpl
import matplotlib.font_manager as fm
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.optimize import minimize_scalar
from scipy.stats import norm, spearmanr, t
from sklearn.metrics import roc_auc_score
from statsmodels.stats.multitest import multipletests

from config import (
    MIN_N_POS_CO_CONDITIONS,
    MIN_N_POS_CO_FOR_CASE,
    ML_INPUT_PATH,
    ML_MODELS_DIR,
    ML_PHENOTYPES_PATH,
    ML_RESULTS_DIR,
    MSDW_CCI_PATH,
    MSDW_DISEASE_LAB_PATH,
    MSDW_ESSENTIAL_COHORT_PATH,
    MSDW_NON_ML_LABS_PATH,
    MSDW_RESULTS_PLOTS_DIR,
    MSDW_RESULTS_TABLES_DIR,
    MSDW_STATUS_PATH,
    TARGET_DISEASES,
)

_font_path = "arial.ttf"
if os.path.exists(_font_path):
    fm.fontManager.addfont(_font_path)
    _font_name = fm.FontProperties(fname=_font_path).get_name()
    mpl.rcParams["font.family"] = _font_name
    mpl.rcParams["font.sans-serif"] = [_font_name]

import matplotlib.pyplot as plt


PUBLICATION_COLORS = {
    "case": "#4c72b0",
    "control": "#c44e52",
    "reference": "#55a868",
    "ml_prediction": "#4c72b0",
    "overall_pct": "#dd8452",
    "ml_prediction_all": "#55a868",
    "ml_prediction_cases": "#4c72b0",
    "ml_prediction_controls": "#c44e52",
    "total_hpo_pct": "#937860",
    "total_util_pct": "#da8bc3",
}

PLOT_TITLE_SIZE = 12
PLOT_LABEL_SIZE = 12
PLOT_TICK_SIZE = 12
PLOT_LEGEND_SIZE = 10


def compact_legend_kwargs(**overrides):
    kwargs = {
        "fontsize": PLOT_LEGEND_SIZE,
        "title_fontsize": PLOT_LEGEND_SIZE,
        "frameon": True,
        "facecolor": "white",
        "framealpha": 0.80,
        "edgecolor": "#dddddd",
        "handletextpad": 0.35,
        "handlelength": 1.1,
        "borderpad": 0.25,
        "labelspacing": 0.25,
        "borderaxespad": 0.3,
    }
    kwargs.update(overrides)
    return kwargs

_CONDITION_ORDER = {
    re.sub(r"\s+", " ", disease.strip().lower()): index
    for index, disease in enumerate(TARGET_DISEASES)
}

_CONDITION_DISPLAY_NAMES = {
    "acute intermittent porphyria": "Acute intermittent porphyria",
    "adult hypophosphatasia": "Adult hypophosphatasia",
    "arrhythmogenic right ventricular cardiomyopathy": "Arrhythmogenic right ventricular cardiomyopathy",
    "autosomal dominant polycystic kidney disease": "Autosomal dominant polycystic kidney disease",
    "brugada syndrome": "Brugada syndrome",
    "familial dilated cardiomyopathy": "Familial dilated cardiomyopathy",
    "familial hypercholesterolemia": "Familial hypercholesterolemia",
    "familial hypertrophic cardiomyopathy": "Familial hypertrophic cardiomyopathy",
    "hereditary hemochromatosis type 1": "Hereditary hemochromatosis type 1",
    "hereditary hemorrhagic telangiectasia": "Hereditary hemorrhagic telangiectasia",
    "hereditary nonpolyposis colon cancer": "Hereditary nonpolyposis colon cancer",
    "hereditary spherocytosis": "Hereditary spherocytosis",
    "marfan syndrome": "Marfan syndrome",
    "mody": "MODY",
    "neurofibromatosis type 1": "Neurofibromatosis type 1",
    "romano ward syndrome": "Romano-Ward syndrome",
    "von willebrand disease": "von Willebrand disease",
    "all": "Meta-analysis",
}

_LAB_DISPLAY_NAMES = {
    "ala urine": "Urine ALA",
    "alp": "Alkaline phosphatase",
    "alt": "ALT",
    "apob": "ApoB",
    "aptt": "aPTT",
    "ast": "AST",
    "bili direct": "Direct bilirubin",
    "bili total": "Total bilirubin",
    "bnp": "BNP",
    "creatinine": "Creatinine",
    "crp": "CRP",
    "crp hs": "hs-CRP",
    "egfr": "eGFR",
    "ejection fraction": "Ejection fraction",
    "factor8 activity chromo": "Factor VIII activity (chromogenic)",
    "factor8 activity coag": "Factor VIII activity (coagulant)",
    "ferritin": "Ferritin",
    "hba1c": "HbA1c",
    "hemoglobin": "Hemoglobin",
    "ldh": "LDH",
    "ldl chol": "LDL cholesterol",
    "lp a": "Lp(a)",
    "ntprobnp": "NT-proBNP",
    "pbg urine": "Urine PBG",
    "pbg urine 24h": "24-hour urine PBG",
    "plp": "PLP",
    "pyridoxine": "Pyridoxine",
    "qtc interval": "QTc interval",
    "transferrin": "Transferrin",
    "transferrin sat": "Transferrin saturation",
    "triglycerides": "Triglycerides",
    "trop i": "Troponin I",
    "trop i hs": "hs-troponin I",
    "uacr": "Urine albumin-creatinine ratio",
    "vwf ag": "VWF antigen",
    "vwf rcof": "VWF ristocetin cofactor",
}

_METRIC_DISPLAY_NAMES = {
    "hpo system pct": "HPO phenotype breadth",
    "hpo id pct": "HPO phenotype depth",
    "total hpo pct": "HPO phenotype burden",
    "nights per year pct": "Annual inpatient nights",
    "visits per year pct": "Annual visit",
    "rvu per year pct": "Annual RVU",
    "total util pct": "Healthcare utilization burden",
    "overall pct": "Composite burden",
    "cci comorbidity only": "Charlson comorbidity index",
    "hpo system": "HPO phenotype breadth",
    "hpo id": "HPO phenotype depth",
    "inp days per year": "Annual inpatient days",
    "nights per year": "Annual inpatient nights",
    "visits per year": "Annual visits",
    "rvu per year": "Annual RVU",
    "ml prediction": "Predicted expressivity",
    "prediction": "Predicted expressivity",
    "prediction pct": "Predicted expressivity percentile",
}

_PREDICTOR_DISPLAY_NAMES = {
    "ml prediction": "Predicted expressivity",
    "prediction": "Predicted expressivity",
    "prediction pct": "Predicted expressivity percentile",
    "overall pct": "Composite burden",
    "total hpo pct": "HPO phenotype burden",
    "total util pct": "Healthcare utilization burden",
    "ml prediction all": "All with predicted expressivity",
    "ml prediction cases": "Cases with predicted expressivity",
    "ml prediction controls": "Controls with predicted expressivity",
}

_OBJECTIVE_DISPLAY_NAMES = {
    "logistic": "Logistic objective",
}

_SUBSET_DISPLAY_NAMES = {
    "all": "All eligible",
    "strict": "Genetic subset",
    "all with prediction": "All with predicted expressivity",
    "overall": "All eligible",
    "controls": "Controls",
    "all controls": "All controls",
    "matched controls": "Matched controls",
    "cases": "Cases",
    "diagnosis code": "Diagnosis code",
    "no diagnosis code": "No diagnosis code",
    "noncarrier": "Noncarriers",
    "plp carrier": "P/LP/pLOF carriers",
    "plp carrier diagnosis": "P/LP/pLOF carriers expressing disease",
    "plp penetrant": "Penetrant P/LP/pLOF carriers",
    "plp likely penetrant": "Likely penetrant P/LP/pLOF carriers",
}

_COHORT_DISPLAY_NAMES = {
    "matched only": "Matched only",
    "all controls": "All controls",
}

_COLUMN_DISPLAY_NAMES = {
    "Disease": "Disease",
    "Condition": "Disease",
    "Lab": "Lab",
    "Predictor": "Predictor",
    "Objective": "Objective",
    "Cohort": "Cohort",
    "Subset": "Subset",
    "subset": "Subset",
    "outcome": "Outcome",
    "N": "n",
    "N_Subjects": "n",
    "N_Cases": "Case n",
    "N_Controls": "Control n",
    "Case_N": "Case n",
    "Control_N": "Control n",
    "coef": "Standardized β",
    "Coef": "Standardized β",
    "std_error": "Standard error",
    "P_Value": "P value",
    "P_value": "P value",
    "p_value": "P value",
    "q_value": "Bonferroni p value",
    "Q_Value": "Bonferroni p value",
    "Feature_1": "Feature 1",
    "Feature_2": "Feature 2",
    "Paired_n": "Paired n",
    "Spearman_rho": "Spearman rho",
    "CI_Lower": "95% CI lower",
    "CI_Upper": "95% CI upper",
    "ci_lower": "95% CI lower",
    "ci_upper": "95% CI upper",
    "tau2": "Tau squared",
    "i2": "I squared (%)",
    "q_stat": "Q statistic",
    "Cohens_d": "Cohen's d",
    "FDR": "Bonferroni p value",
    "Standardized β (95% CI)": "Standardized β (95% CI)",
    "Mean_Case": "Case mean",
    "Mean_Control": "Control mean",
    "Case_Mean": "Case mean",
    "Case_Median": "Case median",
    "Case_Q1": "Case Q1",
    "Case_Q3": "Case Q3",
    "Case_IQR": "Case IQR",
    "Control_Mean": "Control mean",
    "Control_Median": "Control median",
    "Control_Q1": "Control Q1",
    "Control_Q3": "Control Q3",
    "Control_IQR": "Control IQR",
    "Ref_Min": "Reference lower bound",
    "Ref_Max": "Reference upper bound",
    "Unit": "Unit",
    "n": "n",
    "n_studies": "Number of studies",
    "Case_Spearman": "Case Spearman rho",
    "Separation_Abs": "Case-control difference",
    "Separation_CohensD": "Case-control Cohen's d",
    "Separation_AUROC": "Case-control AUROC",
    "Global_R2": "Overall R squared",
    "AUROC": "AUROC",
    "Case_Spearman_CI": "Case Spearman rho (95% CI)",
    "Separation_AUROC_CI": "Case-control AUROC (95% CI)",
}

_CASE_PHENOTYPE_COLUMNS = [
    "Condition",
    "PERSON_ID",
    "hpo_system_pct",
    "hpo_id_pct",
    "total_hpo_pct",
    "nights_per_year_pct",
    "visits_per_year_pct",
    "rvu_per_year_pct",
    "total_util_pct",
    "overall_pct",
    "cci_comorbidity_only",
]


def _normalize_display_key(value):
    text = str(value).strip()
    if not text:
        return ""
    text = text.replace("_", " ").replace("-", " ")
    return re.sub(r"\s+", " ", text).lower()


def _sentence_case(value):
    text = str(value).strip().replace("_", " ")
    text = re.sub(r"\s+", " ", text)
    if not text:
        return text
    text = text.lower()
    return text[0].upper() + text[1:]


def _display_lookup(value, display_map):
    if value is None or pd.isna(value):
        return value
    key = _normalize_display_key(value)
    if key in display_map:
        return display_map[key]
    return _sentence_case(value)


def display_condition_name(value):
    return _display_lookup(value, _CONDITION_DISPLAY_NAMES)


def display_lab_name(value):
    return _display_lookup(value, _LAB_DISPLAY_NAMES)


def display_metric_name(value):
    return _display_lookup(value, _METRIC_DISPLAY_NAMES)


def display_feature_name(value):
    if value is None or pd.isna(value):
        return value
    key = _normalize_display_key(value)
    if key in _LAB_DISPLAY_NAMES:
        return _LAB_DISPLAY_NAMES[key]
    if key in _METRIC_DISPLAY_NAMES:
        return _METRIC_DISPLAY_NAMES[key]
    return _sentence_case(value)


def display_predictor_name(value):
    return _display_lookup(value, _PREDICTOR_DISPLAY_NAMES)


def display_objective_name(value):
    return _display_lookup(value, _OBJECTIVE_DISPLAY_NAMES)


def display_subset_name(value):
    return _display_lookup(value, _SUBSET_DISPLAY_NAMES)


def display_cohort_name(value):
    return _display_lookup(value, _COHORT_DISPLAY_NAMES)


def display_column_name(value):
    return _COLUMN_DISPLAY_NAMES.get(value, _sentence_case(value))


def apply_display_names(df, column_kinds):
    if df.empty:
        return df.copy()

    formatter_map = {
        "condition": display_condition_name,
        "lab": display_lab_name,
        "metric": display_metric_name,
        "feature": display_feature_name,
        "predictor": display_predictor_name,
        "objective": display_objective_name,
        "subset": display_subset_name,
        "cohort": display_cohort_name,
    }
    formatted = df.copy()
    for column, kind in column_kinds.items():
        if column not in formatted.columns:
            continue
        formatter = formatter_map[kind]
        formatted[column] = formatted[column].map(
            lambda value: formatter(value) if pd.notna(value) else value
        )
    return formatted


def rename_publication_columns(df):
    return df.rename(columns={column: display_column_name(column) for column in df.columns})


def _is_missing(value):
    if value is None:
        return True
    if isinstance(value, float) and pd.isna(value):
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def format_p_value(value, low=1e-4):
    """Format a p-value for publication tables."""
    if _is_missing(value):
        return ""
    p = float(value)
    if p < low:
        return f"{p:.1e}"
    if p < 0.001:
        return f"{p:.4f}"
    return f"{p:.3f}"


def format_number(value, decimals=2):
    """Round a numeric value to fixed decimal places."""
    if _is_missing(value):
        return ""
    return f"{float(value):.{decimals}f}"


def format_count(value):
    """Format a count as an integer string."""
    if _is_missing(value):
        return ""
    return f"{int(round(float(value)))}"


def format_percent(value, decimals=1, already_percent=False):
    """Format a value as a percent string."""
    if _is_missing(value):
        return ""
    v = float(value)
    if not already_percent:
        v *= 100
    return f"{v:.{decimals}f}%"


def format_estimate_ci(estimate, lower, upper, decimals=2):
    """Format a point estimate with its 95% CI as 'est (lo\u2013hi)'."""
    if any(_is_missing(v) for v in (estimate, lower, upper)):
        return ""
    return (
        f"{float(estimate):.{decimals}f} "
        f"({float(lower):.{decimals}f}\u2013{float(upper):.{decimals}f})"
    )


def format_median_iqr(median, q1, q3, decimals=2):
    """Format a median with its IQR as 'median (q1\u2013q3)'."""
    if any(_is_missing(v) for v in (median, q1, q3)):
        return ""
    return (
        f"{float(median):.{decimals}f} "
        f"({float(q1):.{decimals}f}\u2013{float(q3):.{decimals}f})"
    )


def format_estimate_ci_column(df, est_col, lower_col, upper_col, decimals=2):
    """Return a Series of 'est (lo\u2013hi)' strings for the given columns."""
    if df.empty or est_col not in df.columns:
        return pd.Series([""] * len(df), index=df.index, dtype=object)
    return df.apply(
        lambda row: format_estimate_ci(
            row.get(est_col),
            row.get(lower_col),
            row.get(upper_col),
            decimals=decimals,
        ),
        axis=1,
    )


def format_p_column(series):
    """Apply ``format_p_value`` element-wise to a Series."""
    return series.map(format_p_value)


def format_number_column(series, decimals=2):
    """Round a numeric Series to fixed decimals (string output)."""
    return series.map(lambda v: format_number(v, decimals=decimals))


def format_count_column(series):
    """Convert a numeric Series to integer counts (string output)."""
    return series.map(format_count)


def format_count_masked(value, mask_below=20):
    """Format a count, replacing values below mask_below with '<{mask_below}'."""
    if _is_missing(value):
        return ""
    v = int(round(float(value)))
    if v < mask_below:
        return f"<{mask_below}"
    return str(v)


def format_count_column_masked(series, mask_below=20):
    """Like format_count_column but masks values below mask_below."""
    return series.map(lambda v: format_count_masked(v, mask_below=mask_below))


def format_percent_column(series, decimals=1, already_percent=False):
    """Format a numeric Series as percent strings."""
    return series.map(
        lambda v: format_percent(v, decimals=decimals, already_percent=already_percent)
    )


def condition_sort_key(value):
    normalized = _normalize_display_key(value)
    return (
        _CONDITION_ORDER.get(normalized, len(_CONDITION_ORDER)),
        display_condition_name(value),
    )


def forest_disease_order(conditions, meta_label: str = "ALL") -> list:
    """Return conditions ordered for forest plots: A→Z displayed top-to-bottom, meta-analysis at top.

    Works with a non-inverted y-axis: the returned list's last element gets the highest
    y-index and therefore appears at the top. Do NOT call invert_yaxis() with this helper.
    """
    conds = list(conditions)
    has_meta = meta_label in conds
    non_meta = [c for c in conds if c != meta_label]
    return sorted(non_meta, key=condition_sort_key, reverse=True) + (
        [meta_label] if has_meta else []
    )


def apply_publication_style():
    mpl.rcdefaults()
    sns.set_theme(
        context="paper",
        style="whitegrid",
        palette="colorblind",
        rc={
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#444444",
            "axes.linewidth": 0.8,
            "axes.titlesize": PLOT_TITLE_SIZE,
            "axes.labelsize": PLOT_LABEL_SIZE,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 300,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.framealpha": 0.80,
            "legend.edgecolor": "#dddddd",
            "legend.fontsize": PLOT_LEGEND_SIZE,
            "legend.title_fontsize": PLOT_LEGEND_SIZE,
            "xtick.labelsize": PLOT_TICK_SIZE,
            "ytick.labelsize": PLOT_TICK_SIZE,
        },
    )


def save_figure(fig, output_path, dpi=300):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight", facecolor="white")


def add_fdr_columns(
    df,
    p_col,
    group_cols=None,
    q_col="q_value",
    alpha=0.05,
):
    result = df.copy()
    result[q_col] = np.nan
    if result.empty or p_col not in result.columns:
        return result

    if group_cols:
        grouped = result.groupby(group_cols, dropna=False, sort=False).groups.values()
    else:
        grouped = [result.index]

    for indices in grouped:
        pvals = pd.to_numeric(result.loc[indices, p_col], errors="coerce")
        valid_mask = pvals.notna()
        if not valid_mask.any():
            continue
        _, qvals, _, _ = multipletests(
            pvals.loc[valid_mask],
            alpha=alpha,
            method="bonferroni",
        )
        valid_indices = pvals.index[valid_mask]
        result.loc[valid_indices, q_col] = qvals

    return result

def plot_regression_associations(results_df, output_path):
    if results_df.empty:
        return

    diseases = sorted(results_df["Disease"].unique(), key=condition_sort_key)
    n_diseases = len(diseases)
    cols = 3
    rows = (n_diseases + cols - 1) // cols

    row_heights = []
    for r in range(rows):
        d_idxs = [r * cols + c for c in range(cols)]
        row_max_labs = 0
        for idx in d_idxs:
            if idx < n_diseases:
                disease = diseases[idx]
                n_labs = len(results_df[results_df["Disease"] == disease]["Lab_Label"].unique())
                row_max_labs = max(row_max_labs, n_labs)
        row_heights.append(max(row_max_labs, 2))

    total_height = sum([1.5 + (height * 0.5) for height in row_heights])

    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(15, total_height),
        sharex=False,
        gridspec_kw={"height_ratios": row_heights},
    )
    if n_diseases == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    predictor_priority = [
        "ML_Prediction",
        "overall_pct",
        "total_hpo_pct",
        "total_util_pct",
        "ML_Prediction_All",
        "ML_Prediction_Cases",
        "ML_Prediction_Controls",
    ]
    unique_predictors = [
        predictor for predictor in predictor_priority if predictor in results_df["Predictor"].unique()
    ]
    default_colors = {
        "ML_Prediction": PUBLICATION_COLORS["ml_prediction"],
        "overall_pct": PUBLICATION_COLORS["overall_pct"],
        "total_hpo_pct": PUBLICATION_COLORS["total_hpo_pct"],
        "total_util_pct": PUBLICATION_COLORS["total_util_pct"],
        "ML_Prediction_All": PUBLICATION_COLORS["ml_prediction_all"],
        "ML_Prediction_Cases": PUBLICATION_COLORS["ml_prediction_cases"],
        "ML_Prediction_Controls": PUBLICATION_COLORS["ml_prediction_controls"],
    }

    n_preds = len(unique_predictors)
    if n_preds == 1:
        offsets = {predictor: 0 for predictor in unique_predictors}
    else:
        spread = 0.3 if n_preds == 2 else 0.4
        offsets = {
            predictor: (-spread / 2) + (spread * idx / (n_preds - 1))
            for idx, predictor in enumerate(unique_predictors)
        }

    for i, disease in enumerate(diseases):
        ax = axes[i]
        df_d = results_df[results_df["Disease"] == disease].copy()

        labs = list(dict.fromkeys(df_d["Lab_Label"]))
        y_pos = np.arange(len(labs))

        row_idx = i // cols
        row_d_idxs = [row_idx * cols + c for c in range(cols)]
        row_max_labs = 0
        for idx in row_d_idxs:
            if idx < n_diseases:
                disease_row = diseases[idx]
                n_labs = len(results_df[results_df["Disease"] == disease_row]["Lab_Label"].unique())
                row_max_labs = max(row_max_labs, n_labs)
        row_max_labs = max(row_max_labs, 2)

        ax.set_ylim(row_max_labs - 0.5, -0.5)
        centering_offset = (row_max_labs - len(labs)) / 2.0

        for j, lab in enumerate(labs):
            lab_data = df_d[df_d["Lab_Label"] == lab]
            for _, row in lab_data.iterrows():
                predictor = row["Predictor"]
                coef = row["Coef"]
                low = row["CI_Lower"]
                high = row["CI_Upper"]
                y = j + centering_offset + offsets[predictor]
                color = default_colors.get(predictor, "#333333")
                ax.errorbar(
                    coef,
                    y,
                    xerr=[[coef - low], [high - coef]],
                    fmt="o",
                    color=color,
                    ecolor=color,
                    elinewidth=1.3,
                    capsize=0,
                    label=predictor if j == 0 else "",
                )
                if "q_value" in row.index and pd.notna(row["q_value"]) and row["q_value"] < 0.05 and pd.notna(high):
                    ax.annotate(
                        '*',
                        xy=(high, y),
                        xytext=(2, 0),
                        textcoords='offset points',
                        color=color,
                        va='center',
                        ha='left',
                        fontsize=PLOT_TICK_SIZE,
                    )

        ax.set_yticks(y_pos + centering_offset)
        ax.set_yticklabels(labs)
        ax.axvline(0, color="black", linestyle="--", linewidth=0.8)
        ax.set_title(display_condition_name(disease))
        ax.set_xlabel("Standardized β (95% CI)")
        ax.grid(axis="x", linestyle="--", alpha=0.3)

        if i == 0:
            from matplotlib.lines import Line2D

            custom_lines = []
            labels_legend = []
            for predictor in unique_predictors:
                color = default_colors.get(predictor, "#333333")
                custom_lines.append(Line2D([0], [0], color=color, marker="o", linestyle=""))
                labels_legend.append(display_predictor_name(predictor))
            ax.legend(
                custom_lines,
                labels_legend,
                **compact_legend_kwargs(title=None, loc="best"),
            )

    for j in range(i + 1, len(axes)):
        axes[j].axis("off")

    fig.tight_layout()
    save_figure(fig, output_path)
    plt.close(fig)

def condition_to_slug(condition):
    return str(condition).strip().lower().replace("-", "_").replace(" ", "_")


def condition_from_slug(value):
    return str(value).strip().replace("_", " ")


def _read_parquet(path, columns=None, filters=None):
    return pd.read_parquet(path, columns=columns, filters=filters)


@lru_cache(maxsize=None)
def _authoritative_status_frame(condition_name=None):
    filters = None
    if condition_name is not None:
        filters = [("Condition", "==", condition_from_slug(condition_name))]

    status = _read_parquet(
        MSDW_STATUS_PATH,
        columns=["PERSON_ID", "Condition", "status", "n_pos_CO"],
        filters=filters,
    )
    status["status"] = pd.to_numeric(status["status"], errors="coerce")
    return status


@lru_cache(maxsize=None)
def _all_phenotypes_frame(condition_name=None):
    filters = None
    if condition_name is not None:
        filters = [("Condition", "==", condition_from_slug(condition_name))]

    return _read_parquet(
        ML_PHENOTYPES_PATH,
        columns=_CASE_PHENOTYPE_COLUMNS,
        filters=filters,
    )


@lru_cache(maxsize=1)
def _essential_covariates_frame():
    covariates = pd.read_parquet(
        MSDW_ESSENTIAL_COHORT_PATH,
        columns=["PERSON_ID", "age", "gender", "years_followed"],
    )
    covariates = covariates.drop_duplicates(subset=["PERSON_ID"])
    covariates["is_female"] = (
        covariates["gender"].astype(str).str.strip().str.upper().isin({"F", "FEMALE"})
    ).astype(int)
    return covariates


@lru_cache(maxsize=1)
def _cci_frame():
    cci = pd.read_parquet(
        MSDW_CCI_PATH,
        columns=["PERSON_ID", "cci_comorbidity_only"],
    )
    return cci.drop_duplicates(subset=["PERSON_ID"])


@lru_cache(maxsize=1)
def _disease_lab_frame():
    return pd.read_csv(MSDW_DISEASE_LAB_PATH)


@lru_cache(maxsize=None)
def _load_case_control_outcomes_frame(condition_name=None):
    if condition_name is None:
        frames = [_load_case_control_outcomes_frame(disease) for disease in TARGET_DISEASES]
        if not frames:
            return pd.DataFrame(
                columns=["PERSON_ID", "Condition", "status", "total_hpo_pct", "total_util_pct", "overall_pct"]
            )
        return pd.concat(frames, ignore_index=True)

    resolved_name = condition_from_slug(condition_name)
    phenotypes = _all_phenotypes_frame(resolved_name)[
        ["PERSON_ID", "Condition", "total_hpo_pct", "total_util_pct", "overall_pct"]
    ]
    status = _authoritative_status_frame(resolved_name)[["PERSON_ID", "Condition", "status"]]
    merged = phenotypes.merge(status, on=["PERSON_ID", "Condition"], how="inner")
    merged = merged[merged["status"] != -1].copy()
    merged = filter_case_control_rows(
        merged,
        condition_col="Condition",
        person_col="PERSON_ID",
        status_col="status",
        context=f"case-control outcomes ({resolved_name})",
        excluded_case_lookup=get_authoritative_excluded_case_ids_for_condition,
    )
    return merged


@lru_cache(maxsize=None)
def _load_non_ml_labs_frame():
    return pd.read_parquet(MSDW_NON_ML_LABS_PATH)


@lru_cache(maxsize=None)
def _authoritative_excluded_case_ids(condition_name):
    if condition_from_slug(condition_name).lower() not in MIN_N_POS_CO_CONDITIONS:
        return frozenset()

    status = _authoritative_status_frame(condition_name)
    exclude_mask = (status["status"] == 1) & (status["n_pos_CO"] < MIN_N_POS_CO_FOR_CASE)
    excluded = frozenset(status.loc[exclude_mask, "PERSON_ID"])
    if excluded:
        print(
            f"Case filter active for {condition_from_slug(condition_name)}: "
            f"n_pos_CO >= {MIN_N_POS_CO_FOR_CASE}; excluding {len(excluded)} cases."
        )
    return excluded


def get_authoritative_excluded_case_ids_for_condition(condition_name):
    return set(_authoritative_excluded_case_ids(condition_name))


def _condition_filters(condition_name):
    return [("Condition", "==", condition_from_slug(condition_name))]


@lru_cache(maxsize=None)
def _load_condition_input_frame(input_path, condition_name):
    return _read_parquet(input_path, filters=_condition_filters(condition_name))


@lru_cache(maxsize=None)
def _load_case_phenotypes_frame(condition_name):
    resolved_name = condition_from_slug(condition_name)
    phenotypes = _all_phenotypes_frame(resolved_name).copy()
    status = _authoritative_status_frame(resolved_name)[["PERSON_ID", "Condition", "status"]]
    phenotypes = phenotypes.merge(status, on=["PERSON_ID", "Condition"], how="inner")
    phenotypes = phenotypes[phenotypes["status"] == 1].drop(columns=["status"]).copy()
    return filter_case_only_rows(
        phenotypes,
        condition_col="Condition",
        person_col="PERSON_ID",
        context=f"case phenotypes ({resolved_name})",
        excluded_case_lookup=get_authoritative_excluded_case_ids_for_condition,
    )


@lru_cache(maxsize=None)
def _load_case_ranked_phenotypes_frame(condition_name):
    phenotypes = _load_case_phenotypes_frame(condition_name).copy()
    if phenotypes.empty:
        return phenotypes

    phenotypes["overall_pct"] = phenotypes["overall_pct"].rank(method="average", pct=True)
    return phenotypes


def load_case_phenotypes(condition_name=None):
    if condition_name is None:
        frames = [_load_case_phenotypes_frame(disease) for disease in TARGET_DISEASES]
        if not frames:
            return pd.DataFrame(columns=_CASE_PHENOTYPE_COLUMNS)
        result = pd.concat(frames, ignore_index=True)
    else:
        result = _load_case_phenotypes_frame(condition_name).copy()

    return result


def load_case_ranked_phenotypes(condition_name=None):
    if condition_name is None:
        frames = [_load_case_ranked_phenotypes_frame(disease) for disease in TARGET_DISEASES]
        if not frames:
            return pd.DataFrame(columns=_CASE_PHENOTYPE_COLUMNS)
        result = pd.concat(frames, ignore_index=True)
    else:
        result = _load_case_ranked_phenotypes_frame(condition_name).copy()

    return result


def load_non_ml_labs():
    return _load_non_ml_labs_frame().copy()


def load_disease_lab():
    return _disease_lab_frame().copy()


def classify_variant(path_class, genetic_status):
    """Vectorized variant classification from path_class and genetic_status Series."""
    pc = path_class.fillna("").str.lower()
    gs = genetic_status.fillna("").str.lower()
    return pd.Series(
        np.select(
            [gs == "noncarrier", pc == "plp", pc == "blb"],
            ["noncarrier", "P/LP", "B/LB"],
            default="VUS",
        ),
        index=pc.index,
    )


def compute_lab_expressing(id_col, disease_lab_path, labs_path, person_path):
    """Return (id_col, Condition) pairs where a lab value meets a disease cutoff.

    For ``aggregation == "max"`` rows the person is expressing when their
    lifetime summary value **exceeds** the sex-specific cutoff; for ``"min"``
    rows, when it falls **below** the cutoff. Rows in the disease-lab map with
    blank cutoffs are ignored.
    """
    disease_lab = pd.read_csv(disease_lab_path)
    disease_lab["cutoff_m"] = pd.to_numeric(disease_lab["cutoff_m"], errors="coerce")
    disease_lab["cutoff_f"] = pd.to_numeric(disease_lab["cutoff_f"], errors="coerce")
    disease_lab = disease_lab[
        disease_lab["cutoff_m"].notna() | disease_lab["cutoff_f"].notna()
    ]
    if disease_lab.empty:
        return pd.DataFrame(columns=[id_col, "Condition"])

    labs = pd.read_parquet(
        labs_path,
        columns=["abbreviation", id_col, "Condition", "value", "aggregation"],
    )
    labs = labs[labs["abbreviation"].isin(disease_lab["lab"].unique())]
    labs["value"] = pd.to_numeric(labs["value"], errors="coerce")

    person = pd.read_parquet(
        person_path, columns=[id_col, "gender"]
    ).drop_duplicates(subset=[id_col])
    person["_is_female"] = (
        person["gender"].astype(str).str.strip().str.upper().isin({"F", "FEMALE"})
    )

    labs = labs.merge(
        disease_lab[["disease", "lab", "aggregation", "cutoff_m", "cutoff_f"]],
        left_on=["Condition", "abbreviation", "aggregation"],
        right_on=["disease", "lab", "aggregation"],
        how="inner",
    )
    labs = labs.merge(person[[id_col, "_is_female"]], on=id_col, how="left")

    labs["_cutoff"] = np.where(labs["_is_female"], labs["cutoff_f"], labs["cutoff_m"])
    labs["_cutoff"] = pd.to_numeric(labs["_cutoff"], errors="coerce")

    meets = (
        ((labs["aggregation"] == "max") & (labs["value"] > labs["_cutoff"]))
        | ((labs["aggregation"] == "min") & (labs["value"] < labs["_cutoff"]))
    ) & labs["_cutoff"].notna()

    return labs.loc[meets, [id_col, "Condition"]].drop_duplicates()


@lru_cache(maxsize=None)
def _load_prediction_cohorts_cached(input_path, disease_name):
    resolved_name = condition_from_slug(disease_name)
    df_input = _load_condition_input_frame(input_path, resolved_name).copy()
    if df_input.empty:
        raise ValueError(f"No data found for condition: {resolved_name}")

    status_lookup = _authoritative_status_frame(resolved_name)[["PERSON_ID", "Condition", "status"]]
    merged = df_input.merge(
        status_lookup,
        on=["PERSON_ID", "Condition"],
        how="inner",
        suffixes=("_input", ""),
    )
    if "status_input" in merged.columns:
        mismatch_mask = merged["status_input"].ne(merged["status"])
        if mismatch_mask.any():
            mismatch_count = int(mismatch_mask.sum())
            raise ValueError(
                f"Input/status mismatch for {resolved_name}: {mismatch_count} rows differ between "
                f"{input_path} and {MSDW_STATUS_PATH}."
            )
        merged = merged.drop(columns=["status_input"])

    merged = merged[merged["status"].isin([0, 1])].copy()
    excluded_case_ids = get_authoritative_excluded_case_ids_for_condition(resolved_name)

    full_df = merged.copy()
    if excluded_case_ids:
        case_drop_mask = (full_df["status"] == 1) & full_df["PERSON_ID"].isin(excluded_case_ids)
        full_df = full_df.loc[~case_drop_mask].copy()

    matched_df = filter_single_condition_matched_rows(
        merged.loc[merged["match_group"] != -1].copy(),
        condition_name=resolved_name,
        person_col="PERSON_ID",
        status_col="status",
        match_group_col="match_group",
        context=f"ml input matched ({resolved_name})",
        excluded_case_ids=excluded_case_ids,
    )

    target_phenotypes = load_case_ranked_phenotypes(resolved_name)[["PERSON_ID", "overall_pct"]]
    full_df = full_df.merge(target_phenotypes, on="PERSON_ID", how="left")
    matched_df = matched_df.merge(target_phenotypes, on="PERSON_ID", how="left")

    full_df["overall_pct"] = full_df["overall_pct"].fillna(0.0)
    matched_df["overall_pct"] = matched_df["overall_pct"].fillna(0.0)

    matched_ids = set(matched_df["PERSON_ID"])
    full_df["in_matched_cohort"] = full_df["PERSON_ID"].isin(matched_ids)
    matched_df["in_matched_cohort"] = True
    return full_df, matched_df


def load_prediction_cohorts(input_path=ML_INPUT_PATH, disease_name=None):
    if disease_name is None:
        raise ValueError("disease_name is required")

    full_df, matched_df = _load_prediction_cohorts_cached(input_path, disease_name)
    return full_df.copy(), matched_df.copy()


def get_non_ml_covariates():
    covariates = _essential_covariates_frame().copy()
    covariates = covariates.merge(_cci_frame(), on="PERSON_ID", how="left")
    return fill_missing_cci(covariates)


def fill_missing_cci(df, column="cci_comorbidity_only"):
    """Treat absent CCI rows as zero comorbidity."""
    result = df.copy()
    if column in result.columns:
        result[column] = pd.to_numeric(result[column], errors="coerce").fillna(0)
    return result


def attach_non_ml_status(
    df,
    person_col="PERSON_ID",
    condition_col="Condition",
    condition_name=None,
    status_col="status",
    context="",
):
    if df.empty:
        result = df.copy()
        result[status_col] = pd.Series(dtype=int)
        return result

    result = df.copy()

    if condition_name is None:
        result["_condition_name"] = result[condition_col]
        status_source = _authoritative_status_frame()
    else:
        result["_condition_name"] = condition_from_slug(condition_name)
        status_source = _authoritative_status_frame(condition_name)

    status_lookup = status_source[["PERSON_ID", "Condition", "status"]].rename(
        columns={
            "PERSON_ID": person_col,
            "Condition": "_condition_name",
            "status": "_attached_status",
        }
    )
    result = result.merge(status_lookup, on=[person_col, "_condition_name"], how="inner")
    result = result[result["_attached_status"].isin([0, 1])].copy()
    result[status_col] = result["_attached_status"].astype(int)
    return result.drop(columns=["_condition_name", "_attached_status"])


def filter_case_only_rows(
    df,
    condition_col="Condition",
    person_col="PERSON_ID",
    context="",
    excluded_case_lookup=None,
):
    if df.empty:
        return df

    lookup = excluded_case_lookup or get_authoritative_excluded_case_ids_for_condition

    remove_mask = pd.Series(False, index=df.index)
    removed_cases = 0

    for raw_condition in df[condition_col].dropna().unique():
        excluded_ids = lookup(raw_condition)
        if not excluded_ids:
            continue
        condition_mask = df[condition_col] == raw_condition
        condition_remove = condition_mask & df[person_col].isin(excluded_ids)
        removed_cases += int(condition_remove.sum())
        remove_mask |= condition_remove

    if removed_cases > 0:
        print(f"Applied case filter to {context or 'dataset'}: removed {removed_cases} case rows.")
        return df.loc[~remove_mask].copy()

    return df


def filter_case_control_rows(
    df,
    condition_col="Condition",
    person_col="PERSON_ID",
    status_col="status",
    context="",
    excluded_case_lookup=None,
):
    if df.empty:
        return df

    lookup = excluded_case_lookup or get_authoritative_excluded_case_ids_for_condition

    case_mask = df[status_col] == 1
    if not case_mask.any():
        return df

    remove_mask = pd.Series(False, index=df.index)
    removed_cases = 0

    for raw_condition in df.loc[case_mask, condition_col].dropna().unique():
        excluded_ids = lookup(raw_condition)
        if not excluded_ids:
            continue
        condition_case_mask = case_mask & (df[condition_col] == raw_condition)
        condition_remove = condition_case_mask & df[person_col].isin(excluded_ids)
        removed_cases += int(condition_remove.sum())
        remove_mask |= condition_remove

    if removed_cases > 0:
        print(f"Applied case filter to {context or 'dataset'}: removed {removed_cases} case rows.")
        return df.loc[~remove_mask].copy()

    return df


def filter_single_condition_matched_rows(
    df,
    condition_name,
    person_col="PERSON_ID",
    status_col="status",
    match_group_col="match_group",
    context="",
    excluded_case_ids=None,
):
    if df.empty:
        return df

    if excluded_case_ids is None:
        excluded_case_ids = get_authoritative_excluded_case_ids_for_condition(condition_name)
    if not excluded_case_ids:
        return df

    case_seed_mask = df[person_col].isin(excluded_case_ids)
    if status_col in df.columns:
        case_seed_mask &= df[status_col] == 1

    if not case_seed_mask.any():
        return df

    remove_mask = case_seed_mask.copy()
    dropped_groups = 0
    drop_groups = df.loc[case_seed_mask, match_group_col].dropna().unique()
    if len(drop_groups) > 0:
        remove_mask |= df[match_group_col].isin(drop_groups)
        dropped_groups = len(drop_groups)

    removed_total = int(remove_mask.sum())
    if removed_total > 0:
        message = (
            f"Applied matched-set case filter to {context or 'dataset'} "
            f"({condition_from_slug(condition_name)}): removed {removed_total} rows."
        )
        if dropped_groups > 0:
            message += f" Dropped {dropped_groups} matched groups."
        print(message)
        return df.loc[~remove_mask].copy()

    return df


@lru_cache(maxsize=2)
def _load_analysis_data_cached(include_covariates):
    phenotypes = load_case_phenotypes()
    labs = _load_non_ml_labs_frame().copy()
    disease_lab = _disease_lab_frame().copy()

    if TARGET_DISEASES:
        print(f"Filtering for {len(TARGET_DISEASES)} target diseases...")
        phenotypes = phenotypes[phenotypes["Condition"].isin(TARGET_DISEASES)]
        disease_lab = disease_lab[disease_lab["disease"].isin(TARGET_DISEASES)]

    if not disease_lab.empty:
        relevant_conditions = disease_lab["disease"].unique()
        labs = labs[labs["Condition"].isin(relevant_conditions)]

    labs = attach_non_ml_status(
        labs,
        person_col="PERSON_ID",
        condition_col="Condition",
        context="labs",
    )
    labs = filter_case_control_rows(
        labs,
        condition_col="Condition",
        person_col="PERSON_ID",
        status_col="status",
        context="labs",
    )
    labs["value"] = pd.to_numeric(labs["value"], errors="coerce")

    result = [phenotypes, labs, disease_lab]
    if include_covariates:
        result.append(get_non_ml_covariates())
    return tuple(result)


def load_analysis_data(include_covariates=False):
    print("Loading analysis data...")
    result = _load_analysis_data_cached(include_covariates)
    copied = tuple(item.copy() for item in result)
    phenotypes = copied[0]
    labs = copied[1]
    print(f"Phenotypes shape (after filters): {phenotypes.shape}")
    print(f"Labs shape (after filters): {labs.shape}")
    return copied


def get_features(df):
    exclude_cols = {
        "Condition",
        "match_group",
        "PERSON_ID",
        "status",
        "in_matched_cohort",
        "overall_pct",
        "Actual",
        "Predicted",
    }
    potential_features = [column for column in df.columns if column not in exclude_cols]

    X = df[potential_features].copy()
    if "gender" in X.columns and X["gender"].dtype == "object":
        X["gender"] = X["gender"].astype("category")

    return X, df["overall_pct"], df["match_group"], potential_features


def get_fold(person_id):
    return zlib.crc32(str(person_id).encode()) % 5


def zscore_series(series, ddof=0):
    values = pd.to_numeric(series, errors="coerce")
    std = values.std(ddof=ddof)
    if std == 0 or pd.isna(std):
        return pd.Series(float("nan"), index=values.index, dtype=float)
    return ((values - values.mean()) / std).astype(float)


def _reml_tau2(effects: np.ndarray, variances: np.ndarray) -> float:
    """Estimate random-effects between-study variance by REML."""
    if len(effects) < 2:
        return 0.0

    def objective(tau2: float) -> float:
        total_variance = variances + tau2
        if np.any(total_variance <= 0):
            return np.inf
        weights = 1.0 / total_variance
        weight_sum = weights.sum()
        if weight_sum <= 0:
            return np.inf
        pooled = np.sum(weights * effects) / weight_sum
        residual_q = np.sum(weights * (effects - pooled) ** 2)
        return float(
            np.sum(np.log(total_variance))
            + np.log(weight_sum)
            + residual_q
        )

    sample_var = float(np.nanvar(effects, ddof=1)) if len(effects) > 1 else 0.0
    upper = max(sample_var * 100.0, float(np.nanmax(variances)) * 100.0, 1.0)
    best_tau2 = 0.0
    best_value = objective(0.0)

    for _ in range(8):
        result = minimize_scalar(objective, bounds=(0.0, upper), method="bounded")
        if result.success and np.isfinite(result.fun) and result.fun < best_value:
            best_tau2 = max(float(result.x), 0.0)
            best_value = float(result.fun)
        upper_value = objective(upper)
        if not np.isfinite(upper_value) or upper_value >= best_value:
            break
        upper *= 10.0

    return best_tau2


def random_effects_meta_analysis(
    results_df,
    condition_label="ALL",
    ci_level=0.95,
    effect_col="coef",
    se_col="std_error",
    output_effect_col=None,
    **label_values,
):
    required_columns = {effect_col, se_col, "n"}
    missing = required_columns - set(results_df.columns)
    if missing:
        raise KeyError(f"Missing required columns for meta-analysis: {sorted(missing)}")

    meta_df = results_df.dropna(subset=[effect_col, se_col]).copy()
    meta_df = meta_df[meta_df[se_col] > 0]
    if meta_df.empty:
        return pd.DataFrame()

    effects = meta_df[effect_col].astype(float).to_numpy()
    variances = (meta_df[se_col].astype(float) ** 2).to_numpy()
    fixed_weights = 1.0 / variances
    fixed_mean = float((fixed_weights * effects).sum() / fixed_weights.sum())

    q_stat = float((fixed_weights * (effects - fixed_mean) ** 2).sum())
    n_studies = len(meta_df)
    df_q = max(n_studies - 1, 0)
    tau2 = _reml_tau2(effects, variances)

    random_weights = 1.0 / (variances + tau2)
    pooled_coef = float((random_weights * effects).sum() / random_weights.sum())
    conventional_se = float((1.0 / random_weights.sum()) ** 0.5)

    if n_studies > 1:
        hk_scale = float(
            np.sum(random_weights * (effects - pooled_coef) ** 2) / (n_studies - 1)
        )
        pooled_se = float((hk_scale / random_weights.sum()) ** 0.5)
        t_value = pooled_coef / pooled_se if pooled_se > 0 else float("nan")
        p_value = float(2 * t.sf(abs(t_value), df=n_studies - 1)) if pooled_se > 0 else float("nan")
        crit = float(t.ppf(1 - (1 - ci_level) / 2, df=n_studies - 1))
    else:
        hk_scale = float("nan")
        pooled_se = conventional_se
        t_value = pooled_coef / pooled_se if pooled_se > 0 else float("nan")
        p_value = float(2 * norm.sf(abs(t_value))) if pooled_se > 0 else float("nan")
        crit = float(norm.ppf(1 - (1 - ci_level) / 2))

    ci_lower = pooled_coef - crit * pooled_se
    ci_upper = pooled_coef + crit * pooled_se
    i2 = max((q_stat - df_q) / q_stat, 0.0) * 100 if q_stat > 0 else 0.0
    output_effect_col = effect_col if output_effect_col is None else output_effect_col

    row = {
        "Condition": condition_label,
        "n": int(meta_df["n"].sum()),
        "n_studies": n_studies,
        output_effect_col: pooled_coef,
        "std_error": pooled_se,
        "p_value": p_value,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "tau2": tau2,
        "i2": i2,
        "q_stat": q_stat,
        "hk_scale": hk_scale,
        "meta_method": "REML-Hartung-Knapp",
    }
    row.update(label_values)
    return pd.DataFrame([row])


def ensure_report_dirs():
    tables_dir = Path(MSDW_RESULTS_TABLES_DIR)
    plots_dir = Path(MSDW_RESULTS_PLOTS_DIR)
    tables_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    return tables_dir, plots_dir


def report_table_path(filename):
    tables_dir, _ = ensure_report_dirs()
    return tables_dir / filename


def report_plot_path(filename):
    _, plots_dir = ensure_report_dirs()
    return plots_dir / filename


def prediction_filename(disease_name, objective="reg_logistic", weighted=True):
    suffix = "_weighted" if weighted else ""
    slug = condition_to_slug(disease_name)
    return f"{slug}_{objective}{suffix}_predictions.csv"


def prediction_path(disease_name, results_dir=ML_RESULTS_DIR, objective="reg_logistic", weighted=True):
    return Path(results_dir) / prediction_filename(
        disease_name,
        objective=objective,
        weighted=weighted,
    )


def find_prediction_file(disease_name, results_dir=ML_RESULTS_DIR, objective="reg_logistic", weighted=True):
    filepath = prediction_path(
        disease_name,
        results_dir=results_dir,
        objective=objective,
        weighted=weighted,
    )
    if not filepath.exists():
        raise FileNotFoundError(f"No prediction file found for {disease_name}: {filepath}")
    return filepath


def iter_prediction_files(results_dir=ML_RESULTS_DIR, weighted=True):
    suffix = "*_weighted_predictions.csv" if weighted else "*_predictions.csv"
    return sorted(Path(results_dir).glob(suffix))


def parse_prediction_filename(filename):
    base_name = Path(filename).name.replace("_weighted_predictions.csv", "")
    if "reg_logistic" not in base_name:
        raise ValueError(f"Unrecognized prediction filename format: {filename}")
    disease = condition_from_slug(base_name.split("_reg_logistic")[0])
    return disease, "logistic"


def models_dir_for_disease(disease_name, models_root=ML_MODELS_DIR):
    return Path(models_root) / condition_to_slug(disease_name)


def load_case_control_outcomes(condition_name=None):
    return _load_case_control_outcomes_frame(condition_name).copy()


def _calc_auroc_rep(idx, y_true, y_score):
    y_t = y_true[idx]
    if len(np.unique(y_t)) < 2:
        return np.nan
    return roc_auc_score(y_t, y_score[idx])


def _calc_spearman_rep(idx, x, y):
    import warnings
    from scipy.stats import ConstantInputWarning

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConstantInputWarning)
        r, _ = spearmanr(x[idx], y[idx])
    return r


def bootstrap_ci(func_type, arg1, arg2, n_bootstraps=1000, n_jobs=None, ci=95):
    """Bootstrap an AUROC or Spearman confidence interval."""
    if n_jobs is None:
        n_jobs = min(8, (os.cpu_count() or 1) + 4)

    arg1 = np.asarray(arg1)
    arg2 = np.asarray(arg2)
    n = len(arg1)

    chunk_size = max(1, n_bootstraps // n_jobs)
    chunks = [chunk_size] * n_jobs
    remainder = n_bootstraps % n_jobs
    if remainder > 0:
        chunks.append(remainder)

    def worker_chunk(n_iter):
        rng = np.random.default_rng()
        chunk_res = []
        for _ in range(n_iter):
            idx = rng.integers(0, n, size=n)
            if func_type == "auroc":
                chunk_res.append(_calc_auroc_rep(idx, arg1, arg2))
            elif func_type == "spearman":
                chunk_res.append(_calc_spearman_rep(idx, arg1, arg2))
        return [r for r in chunk_res if not pd.isna(r)]

    samples = []
    with ThreadPoolExecutor(max_workers=n_jobs) as executor:
        for chunk_res in executor.map(worker_chunk, chunks):
            samples.extend(chunk_res)

    if len(samples) < n_bootstraps * 0.5:
        return np.nan, np.nan

    lower_pct = (100 - ci) / 2
    upper_pct = 100 - lower_pct
    return tuple(np.percentile(samples, [lower_pct, upper_pct]))
