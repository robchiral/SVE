import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from config import ML_RESULTS_DIR
from utils import (
    apply_display_names,
    apply_publication_style,
    bootstrap_ci,
    condition_sort_key,
    display_condition_name,
    forest_disease_order,
    format_count_column,
    format_estimate_ci_column,
    iter_prediction_files,
    parse_prediction_filename,
    report_plot_path,
    report_table_path,
    save_figure,
)

BASE_DIR = _REPO_ROOT
RESULTS_DIR = BASE_DIR / ML_RESULTS_DIR
OUTPUT_CSV = report_table_path("03_model_performance_summary.csv")
OUTPUT_PLOT = report_plot_path("03_model_performance.png")

apply_publication_style()

COHORT_SELECTORS = {
    "matched_only": lambda df: df[df["in_matched_cohort"]],
    "all_controls": lambda df: df,
}


def compute_prediction_metrics(df, disease, objective, cohort_name):
    cases = df[df["Actual"] > 0]

    case_spearman = np.nan
    case_spearman_lo, case_spearman_hi = np.nan, np.nan
    if len(cases) > 1:
        case_spearman, _ = spearmanr(cases["Actual"], cases["Predicted"])
        case_spearman_lo, case_spearman_hi = bootstrap_ci("spearman", cases["Actual"], cases["Predicted"])

    if df["Actual"].gt(0).nunique() == 2:
        y_true = (df["Actual"] > 0).astype(int)
        auroc = roc_auc_score(y_true, df["Predicted"])
        auroc_lo, auroc_hi = bootstrap_ci("auroc", y_true, df["Predicted"])
    else:
        auroc = np.nan
        auroc_lo, auroc_hi = np.nan, np.nan

    return {
        "Disease": disease,
        "Objective": objective,
        "Cohort": cohort_name,
        "N_Subjects": len(df),
        "N_Cases": int((df["Actual"] > 0).sum()),
        "N_Controls": int((df["Actual"] == 0).sum()),
        "Case_Spearman": case_spearman,
        "Case_Spearman_Lo": case_spearman_lo,
        "Case_Spearman_Hi": case_spearman_hi,
        "Separation_AUROC": auroc,
        "AUROC_Lo": auroc_lo,
        "AUROC_Hi": auroc_hi,
    }


def analyze_prediction_files(results_dir, output_csv, output_plot):
    csv_files = iter_prediction_files(results_dir=results_dir, weighted=True)
    if not csv_files:
        print(f"No prediction files found in {results_dir}")
        return None

    results = []
    for csv_file in csv_files:
        df = pd.read_csv(csv_file)
        disease, objective = parse_prediction_filename(csv_file)
        required_columns = {"PERSON_ID", "Actual", "Predicted", "in_matched_cohort"}
        missing = required_columns - set(df.columns)
        if missing:
            raise KeyError(f"Missing required columns in {csv_file}: {sorted(missing)}")

        for cohort_name, selector in COHORT_SELECTORS.items():
            cohort_df = selector(df).copy()
            results.append(compute_prediction_metrics(cohort_df, disease, objective, cohort_name))

    results_df = pd.DataFrame(results)
    results_df["_disease_order"] = results_df["Disease"].map(condition_sort_key)
    results_df = results_df.sort_values(
        ["_disease_order", "Objective", "Cohort"],
        kind="stable",
    ).drop(columns=["_disease_order"])
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    export_df = apply_display_names(
        results_df[results_df["N_Cases"] >= 10],
        {
            "Disease": "condition",
            "Objective": "objective",
            "Cohort": "cohort",
        },
    )
    for col in ["N_Subjects", "N_Cases", "N_Controls"]:
        export_df[col] = format_count_column(export_df[col])
    export_df["Case_Spearman_CI"] = format_estimate_ci_column(
        export_df, "Case_Spearman", "Case_Spearman_Lo", "Case_Spearman_Hi", decimals=3
    )
    export_df["Separation_AUROC_CI"] = format_estimate_ci_column(
        export_df, "Separation_AUROC", "AUROC_Lo", "AUROC_Hi", decimals=3
    )
    export_df = export_df[
        ["Disease", "Cohort", "N_Subjects", "N_Cases", "N_Controls", "Separation_AUROC_CI", "Case_Spearman_CI"]
    ].rename(columns={
        "N_Subjects": "n",
        "N_Cases": "Case n",
        "N_Controls": "Control n",
        "Separation_AUROC_CI": "AUROC (95% CI)",
        "Case_Spearman_CI": "Composite burden Spearman rho (95% CI)",
    })
    export_df.to_csv(output_csv, index=False)
    print(f"Model performance saved to {output_csv}")

    plot_performance(results_df, output_plot)
    return results_df


def plot_performance(results_df, output_plot):
    df = results_df.copy()
    df = df[df["N_Cases"] >= 10]

    if df.empty:
        print("No eligible data for performance plot.")
        return

    disease_order = forest_disease_order(df["Disease"].unique())

    disease_labels = [display_condition_name(d) for d in disease_order]
    df["Disease_label"] = df["Disease"].map(display_condition_name)

    # Rename internally to friendly names
    cohort_mapped = df["Cohort"].map({
        "matched_only": "Matched controls",
        "all_controls": "All controls",
    }).fillna(df["Cohort"])
    df["Cohort_label"] = cohort_mapped

    auroc_df = df[(df["Separation_AUROC"].notna()) & (df["Cohort"] == "matched_only")].copy()
    spearman_df = df[(df["Case_Spearman"].notna()) & (df["Cohort"] == "matched_only")].copy()

    if auroc_df.empty and spearman_df.empty:
        print("No eligible data for performance plot.")
        return

    fig_height = max(4, 0.45 * len(disease_labels))
    fig, (ax_auroc, ax_sp) = plt.subplots(1, 2, figsize=(14, fig_height), sharey=True)

    if not auroc_df.empty:
        cohorts = auroc_df["Cohort_label"].unique().tolist()
        n_cohorts = len(cohorts)
        palette = sns.color_palette(n_colors=n_cohorts)
        for j, disease in enumerate(disease_labels):
            for s_idx, cohort in enumerate(cohorts):
                row = auroc_df[(auroc_df["Disease_label"] == disease) & (auroc_df["Cohort_label"] == cohort)]
                if not row.empty:
                    val = row["Separation_AUROC"].iloc[0]
                    low = row["AUROC_Lo"].iloc[0]
                    high = row["AUROC_Hi"].iloc[0]
                    offset = 0 if n_cohorts == 1 else 0.2 - (0.4 * s_idx / (n_cohorts - 1))
                    y_pos = j + offset
                    if pd.notna(val) and pd.notna(low) and pd.notna(high):
                        xerr = [[max(0.0, val - low)], [max(0.0, high - val)]]
                        ax_auroc.errorbar(val, y_pos, xerr=xerr, fmt="o", color=palette[s_idx], markersize=6, capsize=0, elinewidth=1.3)
                    elif pd.notna(val):
                        ax_auroc.plot(val, y_pos, "o", color=palette[s_idx], markersize=6)
        ax_auroc.axvline(0.5, color="black", linestyle="--", linewidth=1)
        ax_auroc.set_yticks(range(len(disease_labels)))
        ax_auroc.set_yticklabels(disease_labels)
        ax_auroc.set_xlabel("AUROC")
        ax_auroc.set_ylabel("")
        ax_auroc.set_title("")
        ax_auroc.grid(axis="x", linestyle="--", alpha=0.3)
    else:
        ax_auroc.axis("off")

    if not spearman_df.empty:
        cohorts = spearman_df["Cohort_label"].unique().tolist()
        n_cohorts = len(cohorts)
        palette = sns.color_palette(n_colors=n_cohorts)
        for j, disease in enumerate(disease_labels):
            for s_idx, cohort in enumerate(cohorts):
                row = spearman_df[(spearman_df["Disease_label"] == disease) & (spearman_df["Cohort_label"] == cohort)]
                if not row.empty:
                    val = row["Case_Spearman"].iloc[0]
                    low = row["Case_Spearman_Lo"].iloc[0]
                    high = row["Case_Spearman_Hi"].iloc[0]
                    offset = 0 if n_cohorts == 1 else 0.2 - (0.4 * s_idx / (n_cohorts - 1))
                    y_pos = j + offset
                    if pd.notna(val) and pd.notna(low) and pd.notna(high):
                        xerr = [[max(0.0, val - low)], [max(0.0, high - val)]]
                        ax_sp.errorbar(val, y_pos, xerr=xerr, fmt="o", color=palette[s_idx], markersize=6, capsize=0, elinewidth=1.3)
                    elif pd.notna(val):
                        ax_sp.plot(val, y_pos, "o", color=palette[s_idx], markersize=6)
        ax_sp.axvline(0, color="black", linestyle="--", linewidth=1)
        ax_sp.set_yticks(range(len(disease_labels)))
        ax_sp.set_yticklabels(disease_labels)
        ax_sp.set_xlabel("Composite burden Spearman ρ (cases only)")
        ax_sp.set_ylabel("")
        ax_sp.set_title("")
        ax_sp.grid(axis="x", linestyle="--", alpha=0.3)
    else:
        ax_sp.axis("off")

    Path(output_plot).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    save_figure(fig, output_plot)
    plt.close(fig)
    print(f"Performance plot saved to {output_plot}")


def main():
    analyze_prediction_files(str(RESULTS_DIR), OUTPUT_CSV, OUTPUT_PLOT)


if __name__ == "__main__":
    main()
