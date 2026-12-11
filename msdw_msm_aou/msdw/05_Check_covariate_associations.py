import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import pandas as pd
import statsmodels.api as sm

from utils import (
    add_fdr_columns,
    apply_display_names,
    condition_sort_key,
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
    report_table_path,
    zscore_series,
)


OUTPUT_CSV = report_table_path("05_covariate_regressions.csv")
MIN_N = 30
OUTCOMES = [
    "total_hpo_pct",
    "total_util_pct",
    "overall_pct",
    "cci_comorbidity_only",
]
SUBSET_ORDER = ["all_controls", "matched_controls", "cases"]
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
    if "prediction_z" not in X.columns:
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
            zscore_series(disease_df["Predicted"], ddof=0).rename("prediction_z"),
            zscore_series(disease_df["age"], ddof=0).rename("age_z"),
            disease_df[["is_female"]].apply(pd.to_numeric, errors="coerce"),
            zscore_series(disease_df["years_followed"], ddof=0).rename("years_followed_z"),
        ]
        if adjust_for_cci:
            x_parts.append(
                zscore_series(disease_df["cci_comorbidity_only"], ddof=0).rename("cci_z")
            )

        y = zscore_series(disease_df[outcome], ddof=0).rename("outcome_z")
        X = pd.concat(x_parts, axis=1)
        model, n_obs = fit_ols(y, X, min_n)
        if model is None:
            continue

        conf = model.conf_int().loc["prediction_z"]
        results.append(
            {
                "Condition": condition,
                "subset": subset_name,
                "outcome": outcome,
                "n": n_obs,
                "coef": model.params["prediction_z"],
                "std_error": model.bse["prediction_z"],
                "p_value": model.pvalues["prediction_z"],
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


def main() -> None:
    covariates = load_covariates()
    prediction_files = [p for p in iter_prediction_files() if "reg_logistic" in p.name]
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
    print(f"Wrote results to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
