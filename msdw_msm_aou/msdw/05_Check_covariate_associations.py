import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

from utils import (
    PUBLICATION_COLORS,
    add_fdr_columns,
    apply_display_names,
    apply_publication_style,
    compact_legend_kwargs,
    condition_sort_key,
    display_condition_name,
    display_subset_name,
    forest_disease_order,
    format_count_column,
    format_estimate_ci_column,
    format_number_column,
    format_p_column,
    parse_prediction_filename,
    get_non_ml_covariates,
    iter_prediction_files,
    load_case_control_outcomes,
    random_effects_meta_analysis,
    rename_publication_columns,
    report_plot_path,
    report_table_path,
    save_figure,
    zscore_series,
)


OUTPUT_CSV = report_table_path("05_covariate_regressions.csv")
OUTPUT_PLOT = report_plot_path("05_covariate_regression_overall.png")
MIN_N = 30
OUTCOMES = [
    "total_hpo_pct",
    "total_util_pct",
    "overall_pct",
    "cci_comorbidity_only",
]
PLOT_OUTCOMES = [
    "overall_pct",
    "cci_comorbidity_only",
]
OUTCOME_LABELS = {
    "total_hpo_pct": "HPO phenotype burden",
    "total_util_pct": "Healthcare utilization burden",
    "overall_pct": "Composite burden",
    "cci_comorbidity_only": "General comorbidity burden",
}
SUBSET_ORDER = ["all_controls", "matched_controls", "cases"]
PLOT_SUBSET_ORDER = ["cases", "all_controls"]
PLOT_SUBSET_LABELS = {
    "all_controls": "Controls",
    "cases": "Cases",
}
SUBSET_COLORS = {
    "all_controls": PUBLICATION_COLORS["control"],
    "matched_controls": "#76B7B2",
    "cases": PUBLICATION_COLORS["case"],
}
SUBSET_SELECTORS = {
    "all_controls": lambda df: df[df["status"] == 0].copy(),
    "matched_controls": lambda df: df[(df["status"] == 0) & (df["in_matched_cohort"])].copy(),
    "cases": lambda df: df[df["status"] == 1].copy(),
}
RESULT_COLUMNS = [
    "Condition",
    "subset",
    "outcome",
    "n",
    "n_studies",
    "coef",
    "std_error",
    "p_value",
    "ci_lower",
    "ci_upper",
    "tau2",
    "i2",
    "q_stat",
]

apply_publication_style()


def load_covariates() -> pd.DataFrame:
    print("Loading covariates...")
    return get_non_ml_covariates()[
        ["PERSON_ID", "age", "is_female", "cci_comorbidity_only", "years_followed"]
    ].copy()
def fit_ols(y: pd.Series, X: pd.DataFrame, min_n: int):
    valid = X.notna().all(axis=1) & y.notna()
    X = X.loc[valid]
    y = y.loc[valid]
    if len(y) < min_n:
        return None, 0

    X = X.loc[:, X.nunique(dropna=False) > 1]
    if "covariate_z" not in X.columns:
        return None, len(y)

    X = sm.add_constant(X, has_constant="add").astype(float)
    model = sm.OLS(y.astype(float), X).fit()
    return model, len(y)


def run_per_disease_regression(
    df: pd.DataFrame,
    outcome: str,
    subset_name: str,
    min_n: int,
) -> pd.DataFrame:
    results = []
    for condition, disease_df in df.groupby("Condition"):
        required = [outcome, "Predicted", "age", "is_female", "years_followed"]
        adjust_for_cci = outcome != "cci_comorbidity_only"
        if adjust_for_cci:
            required.append("cci_comorbidity_only")
        disease_df = disease_df.dropna(subset=required).copy()
        if len(disease_df) < min_n:
            continue

        x_parts = [
            zscore_series(disease_df[outcome], ddof=0).rename("covariate_z"),
            zscore_series(disease_df["age"], ddof=0).rename("age_z"),
            disease_df[["is_female"]].apply(pd.to_numeric, errors="coerce"),
            zscore_series(disease_df["years_followed"], ddof=0).rename("years_followed_z"),
        ]
        if adjust_for_cci:
            x_parts.append(
                zscore_series(disease_df["cci_comorbidity_only"], ddof=0).rename("cci_z")
            )

        y = zscore_series(disease_df["Predicted"], ddof=0).rename("prediction_z")
        X = pd.concat(x_parts, axis=1)
        model, n_obs = fit_ols(y, X, min_n)
        if model is None:
            continue

        conf = model.conf_int().loc["covariate_z"]
        results.append(
            {
                "Condition": condition,
                "subset": subset_name,
                "outcome": outcome,
                "n": n_obs,
                "coef": model.params["covariate_z"],
                "std_error": model.bse["covariate_z"],
                "p_value": model.pvalues["covariate_z"],
                "ci_lower": conf[0],
                "ci_upper": conf[1],
            }
        )

    return pd.DataFrame(results)


def run_pooled_meta_analysis(
    per_disease_results: pd.DataFrame,
    outcome: str,
    subset_name: str,
) -> pd.DataFrame:
    if per_disease_results.empty:
        return pd.DataFrame()
    return random_effects_meta_analysis(
        per_disease_results,
        condition_label="ALL",
        subset=subset_name,
        outcome=outcome,
    )


def plot_regression_grid(
    results_df: pd.DataFrame,
    outcomes: list[str],
    outcome_labels: dict[str, str],
    output_path: Path,
) -> None:
    if results_df.empty:
        return

    shared_order = forest_disease_order(results_df["Condition"].unique())
    plot_items: list[tuple[str, pd.DataFrame | None, list[str] | None]] = []
    max_len = 0
    for outcome in outcomes:
        plot_df = results_df[results_df["outcome"] == outcome].copy()
        if plot_df.empty:
            plot_items.append((outcome, None, None))
            continue

        order = shared_order

        max_len = max(max_len, len(order))
        plot_items.append((outcome, plot_df, order))

    n_panels = len(plot_items)
    n_cols = 2 if n_panels > 1 else 1
    n_rows = int(np.ceil(n_panels / n_cols))
    fig_height = max(4.8 * n_rows, 0.40 * max_len * n_rows)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, fig_height), sharex=False, sharey=True)
    axes = np.atleast_1d(axes).ravel()

    if len(PLOT_SUBSET_ORDER) == 1:
        offsets = {PLOT_SUBSET_ORDER[0]: 0.0}
    else:
        offsets = {
            subset: np.linspace(0.14, -0.14, len(PLOT_SUBSET_ORDER))[idx]
            for idx, subset in enumerate(PLOT_SUBSET_ORDER)
        }

    for ax_idx, (ax, (outcome, plot_df, order)) in enumerate(zip(axes, plot_items)):
        outcome_label = outcome_labels.get(outcome, outcome)
        if plot_df is None or order is None:
            ax.axis("off")
            ax.text(
                0.5,
                0.5,
                f"No data for {outcome_label}",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            continue

        y_base = np.arange(len(order))
        for subset in PLOT_SUBSET_ORDER:
            subset_df = plot_df[plot_df["subset"] == subset].set_index("Condition")
            coefs = []
            lowers = []
            uppers = []
            for condition in order:
                if condition in subset_df.index:
                    row = subset_df.loc[condition]
                    coefs.append(row["coef"])
                    lowers.append(row["ci_lower"])
                    uppers.append(row["ci_upper"])
                else:
                    coefs.append(np.nan)
                    lowers.append(np.nan)
                    uppers.append(np.nan)

            coef_arr = np.array(coefs, dtype=float)
            low_arr = np.array(lowers, dtype=float)
            up_arr = np.array(uppers, dtype=float)
            xerr = np.vstack([coef_arr - low_arr, up_arr - coef_arr])

            ax.errorbar(
                coef_arr,
                y_base + offsets[subset],
                xerr=xerr,
                fmt="o",
                color=SUBSET_COLORS[subset],
                ecolor=SUBSET_COLORS[subset],
                elinewidth=1.3,
                capsize=0,
                label=PLOT_SUBSET_LABELS.get(subset, display_subset_name(subset)),
            )

            if "q_value" in subset_df.columns:
                for j, condition in enumerate(order):
                    if condition in subset_df.index:
                        row = subset_df.loc[condition]
                        qval = row["q_value"] if "q_value" in row.index else np.nan
                        if pd.notna(qval) and qval < 0.05 and pd.notna(row["ci_upper"]):
                            ax.annotate(
                                '*',
                                xy=(row["ci_upper"], j + offsets[subset]),
                                xytext=(2, 0),
                                textcoords='offset points',
                                color=SUBSET_COLORS[subset],
                                va='center',
                                ha='left',
                            )

        ax.axvline(0, color="black", linestyle="--", linewidth=1)
        ax.set_yticks(y_base)
        if ax_idx % n_cols == 0:
            ax.set_yticklabels(
                [
                    "Meta-analysis" if condition == "ALL" else display_condition_name(condition)
                    for condition in order
                ]
            )
        else:
            ax.tick_params(labelleft=False)
        ax.set_xlabel("Standardized β for predicted expressivity (95% CI)")
        ax.set_title(outcome_label)
        ax.grid(axis="x", linestyle="--", alpha=0.3)
        ax.legend(
            **compact_legend_kwargs(loc="upper right"),
        )

    for ax in axes[n_panels:]:
        ax.axis("off")

    fig.tight_layout()
    save_figure(fig, output_path, dpi=300)
    plt.close(fig)


def main() -> None:
    covariates = load_covariates()
    prediction_files = iter_prediction_files()
    print(f"Found {len(prediction_files)} prediction files.")

    per_disease_results = []
    for filepath in prediction_files:
        disease_name, _ = parse_prediction_filename(filepath)
        preds = pd.read_csv(filepath)
        required_columns = {"PERSON_ID", "Predicted", "status", "in_matched_cohort"}
        missing = required_columns - set(preds.columns)
        if missing:
            raise KeyError(f"Missing required columns in {filepath}: {sorted(missing)}")

        outcomes = load_case_control_outcomes(disease_name)
        merged = preds.merge(outcomes, on="PERSON_ID", how="inner", suffixes=("", "_outcome"))
        if "status_outcome" in merged.columns:
            mismatch_mask = merged["status"].ne(merged["status_outcome"])
            if mismatch_mask.any():
                raise ValueError(f"Status mismatch after merging outcomes for {disease_name}.")
            merged = merged.drop(columns=["status_outcome"])

        merged = merged.merge(covariates, on="PERSON_ID", how="inner")
        merged["Condition"] = disease_name

        for subset_name, selector in SUBSET_SELECTORS.items():
            subset_df = selector(merged)
            for outcome in OUTCOMES:
                result = run_per_disease_regression(subset_df, outcome, subset_name, MIN_N)
                if not result.empty:
                    per_disease_results.append(result)

    if not per_disease_results:
        print("No results generated.")
        return

    per_disease_df = pd.concat(per_disease_results, ignore_index=True)

    pooled_results = []
    for subset_name in SUBSET_ORDER:
        for outcome in OUTCOMES:
            subset_results = per_disease_df[
                (per_disease_df["subset"] == subset_name) & (per_disease_df["outcome"] == outcome)
            ]
            pooled = run_pooled_meta_analysis(subset_results, outcome, subset_name)
            if not pooled.empty:
                pooled_results.append(pooled)

    results = [per_disease_df]
    if pooled_results:
        results.append(pd.concat(pooled_results, ignore_index=True))

    results_df = pd.concat(results, ignore_index=True)
    results_df["_scope"] = np.where(results_df["Condition"] == "ALL", "pooled", "disease_specific")
    results_df = add_fdr_columns(
        results_df,
        p_col="p_value",
        group_cols=["subset", "_scope"],
        q_col="q_value",
    )
    results_df.loc[results_df["Condition"] == "ALL", "q_value"] = np.nan
    subset_order = {name: idx for idx, name in enumerate(SUBSET_ORDER)}
    outcome_order = {name: idx for idx, name in enumerate(OUTCOMES)}
    results_df["_subset_order"] = results_df["subset"].map(subset_order)
    results_df["_outcome_order"] = results_df["outcome"].map(outcome_order)
    results_df["_condition_order"] = results_df["Condition"].map(
        lambda condition: (-1, "") if condition == "ALL" else condition_sort_key(condition)
    )
    results_df = results_df.sort_values(
        ["_subset_order", "_outcome_order", "_condition_order"],
        kind="stable",
    )
    results_df = results_df.reindex(columns=RESULT_COLUMNS + ["q_value"])

    export_df = apply_display_names(
        results_df,
        {
            "Condition": "condition",
            "subset": "subset",
            "outcome": "metric",
        },
    )
    export_df["Standardized β (95% CI)"] = format_estimate_ci_column(
        export_df, "coef", "ci_lower", "ci_upper", decimals=3,
    )
    export_df = export_df.drop(columns=["coef", "ci_lower", "ci_upper"])
    if "n_studies" in export_df.columns:
        _meta = export_df["Condition"] == "Meta-analysis"
        export_df.loc[_meta, "Condition"] = (
            "Meta-analysis (n=" + export_df.loc[_meta, "n_studies"].astype(int).astype(str) + ")"
        )
        export_df = export_df.drop(columns=["n_studies"])
    if "n" in export_df.columns:
        export_df["n"] = format_count_column(export_df["n"])
    if "i2" in export_df.columns:
        export_df["i2"] = format_number_column(export_df["i2"], decimals=1)
    if "tau2" in export_df.columns:
        export_df["tau2"] = format_number_column(export_df["tau2"], decimals=3)
    if "q_stat" in export_df.columns:
        export_df["q_stat"] = format_number_column(export_df["q_stat"], decimals=2)
    export_df["p_value"] = format_p_column(export_df["p_value"])
    export_df["q_value"] = format_p_column(export_df["q_value"])
    export_df = export_df.drop(columns=["std_error"], errors="ignore")
    export_df = export_df.rename(columns={
        "p_value": "P value",
        "q_value": "Bonferroni p value",
        "n": "N",
        "i2": "I squared (%)",
        "tau2": "Tau squared",
        "q_stat": "Cochran Q",
    })
    ordered_cols = [
        "Condition",
        "subset",
        "outcome",
        "N",
        "Standardized β (95% CI)",
        "P value",
        "Bonferroni p value",
        "Tau squared",
        "I squared (%)",
        "Cochran Q",
    ]
    export_df = export_df[[c for c in ordered_cols if c in export_df.columns]]
    export_df = rename_publication_columns(export_df)
    export_df.to_csv(OUTPUT_CSV, index=False)
    plot_regression_grid(results_df, PLOT_OUTCOMES, OUTCOME_LABELS, OUTPUT_PLOT)

    print(f"Wrote results to {OUTPUT_CSV}")
    print(f"Wrote plot to {OUTPUT_PLOT}")


if __name__ == "__main__":
    main()
