import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import pandas as pd
import statsmodels.api as sm

from config import TARGET_DISEASES
from utils import (
    add_fdr_columns,
    apply_display_names,
    apply_publication_style,
    condition_sort_key,
    display_lab_name,
    find_prediction_file,
    format_count_column,
    format_estimate_ci_column,
    format_p_column,
    format_percent_column,
    get_non_ml_covariates,
    load_case_ranked_phenotypes,
    load_disease_lab,
    load_non_ml_labs,
    rename_publication_columns,
    report_plot_path,
    report_table_path,
    plot_regression_associations,
    zscore_series,
)

apply_publication_style()

COVARIATES = ["age", "is_female", "cci_comorbidity_only", "years_followed"]


def load_data():
    phenotypes = load_case_ranked_phenotypes()
    labs = load_non_ml_labs()
    disease_lab = load_disease_lab()
    _cov = get_non_ml_covariates()
    covariates = _cov[["PERSON_ID", "age", "is_female", "years_followed"]].copy()

    if TARGET_DISEASES:
        phenotypes = phenotypes[phenotypes["Condition"].isin(TARGET_DISEASES)].copy()
        disease_lab = disease_lab[disease_lab["disease"].isin(TARGET_DISEASES)].copy()
        labs = labs[labs["Condition"].isin(TARGET_DISEASES)].copy()

    relevant_labs = disease_lab["lab"].unique()
    labs = labs[labs["abbreviation"].isin(relevant_labs)].copy()
    labs["value"] = pd.to_numeric(labs["value"], errors="coerce")

    return phenotypes, labs, disease_lab, covariates

def run_regression(df, target_col, predictor_col):
    cols = [target_col, predictor_col] + COVARIATES
    df_reg = df[cols].dropna()

    if len(df_reg) < 30:
        return None

    X = df_reg[[predictor_col] + COVARIATES]
    y = df_reg[target_col]

    X = sm.add_constant(X)
    model = sm.OLS(y, X).fit()

    coef = model.params[predictor_col]
    pval = model.pvalues[predictor_col]
    ci = model.conf_int().loc[predictor_col]

    return {
        "N": len(df_reg),
        "Coef": coef,
        "P_Value": pval,
        "CI_Lower": ci[0],
        "CI_Upper": ci[1],
    }


def aggregate_labs_by_person(cond_labs):
    if cond_labs.empty:
        return {}

    aggregated = cond_labs.rename(columns={"value": "Lab_Value"})
    return {
        (lab_abbr, lab_agg): lab_df[["PERSON_ID", "Lab_Value"]].copy()
        for (lab_abbr, lab_agg), lab_df in aggregated.groupby(["abbreviation", "aggregation"])
    }





def main():
    phenotypes, labs, disease_lab, covariates = load_data()

    results = []
    avail_records = []
    unique_diseases = phenotypes["Condition"].unique()

    for disease in unique_diseases:
        print(f"\nProcessing {disease}...")

        pred_file = find_prediction_file(disease)
        predictions = pd.read_csv(pred_file)
        required_columns = {"PERSON_ID", "Predicted", "status"}
        missing = required_columns - set(predictions.columns)
        if missing:
            raise KeyError(f"Missing required columns in {pred_file}: {sorted(missing)}")

        cases = phenotypes[phenotypes["Condition"] == disease].copy()
        case_predictions = predictions[predictions["status"] == 1][["PERSON_ID", "Predicted"]]
        df = cases.merge(case_predictions, on="PERSON_ID", how="inner")
        df = df.merge(covariates, on="PERSON_ID", how="inner")

        relevant_labs_info = disease_lab[disease_lab["disease"] == disease]
        cond_labs = labs[labs["Condition"] == disease]
        lab_aggregates = aggregate_labs_by_person(cond_labs)

        any_lab_ids = set()
        n_cases = len(cases)
        for _, row in relevant_labs_info.iterrows():
            lab_abbr = row["lab"]
            lab_agg = row["aggregation"]
            lab_data_agg = lab_aggregates.get((lab_abbr, lab_agg))
            if lab_data_agg is None or lab_data_agg.empty:
                continue

            n_with_lab = cases["PERSON_ID"].isin(lab_data_agg["PERSON_ID"]).sum()
            avail_records.append({
                "Disease": disease, "Lab": lab_abbr,
                "n_cases": n_cases, "n_with_lab": int(n_with_lab),
                "pct_available": round(100 * n_with_lab / n_cases, 1) if n_cases else None,
            })
            any_lab_ids.update(lab_data_agg["PERSON_ID"])

            dataset = df.merge(lab_data_agg, on="PERSON_ID", how="inner")
            if dataset.empty:
                continue

            dataset["Lab_Value_Std"] = zscore_series(dataset["Lab_Value"], ddof=1)
            dataset["Predicted_Std"] = zscore_series(dataset["Predicted"], ddof=1)
            dataset["overall_pct_Std"] = zscore_series(dataset["overall_pct"], ddof=1)

            for predictor_name, pred_col in [
                ("ML_Prediction", "Predicted_Std"),
                ("overall_pct", "overall_pct_Std"),
            ]:
                res = run_regression(dataset, "Lab_Value_Std", pred_col)
                if res:
                    res.update({"Disease": disease, "Lab": lab_abbr, "Aggregation": lab_agg, "Predictor": predictor_name})
                    results.append(res)


        if len(relevant_labs_info) > 1 and any_lab_ids:
            n_any = cases["PERSON_ID"].isin(any_lab_ids).sum()
            avail_records.append({
                "Disease": disease, "Lab": "any",
                "n_cases": n_cases, "n_with_lab": int(n_any),
                "pct_available": round(100 * n_any / n_cases, 1) if n_cases else None,
            })

    if results:
        results_df = pd.DataFrame(results)
        results_df = add_fdr_columns(
            results_df,
            p_col="P_Value",
            group_cols=["Predictor"],
            q_col="q_value",
        )
        results_df["_disease_order"] = results_df["Disease"].map(condition_sort_key)
        results_df = results_df.sort_values(
            ["_disease_order", "Lab", "Predictor"],
            kind="stable",
        ).drop(columns=["_disease_order"])

        cols = [
            "Disease",
            "Lab",
            "Aggregation",
            "Predictor",
            "N",
            "Coef",
            "P_Value",
            "q_value",
            "CI_Lower",
            "CI_Upper",
        ]
        results_df = results_df[cols]

        output_path = report_table_path("04_lab_associations.csv")
        export_df = apply_display_names(
            results_df,
            {
                "Disease": "condition",
                "Lab": "lab",
                "Predictor": "predictor",
            },
        )
        export_df["Standardized β (95% CI)"] = format_estimate_ci_column(
            export_df, "Coef", "CI_Lower", "CI_Upper", decimals=2,
        )
        export_df = export_df.drop(columns=["Coef", "CI_Lower", "CI_Upper"])
        export_df["N"] = format_count_column(export_df["N"])
        export_df["P_Value"] = format_p_column(export_df["P_Value"])
        export_df["q_value"] = format_p_column(export_df["q_value"])
        export_df = export_df.rename(columns={
            "q_value": "Bonferroni p value",
        })
        export_df = export_df[[
            "Disease",
            "Lab",
            "Aggregation",
            "Predictor",
            "N",
            "Standardized β (95% CI)",
            "P_Value",
            "Bonferroni p value",
        ]]
        export_df = rename_publication_columns(export_df)
        export_df.to_csv(output_path, index=False)
        print(f"\nResults saved to {output_path}")
        print(results_df.head())

        results_for_plot = results_df.copy()
        results_for_plot["Lab_Label"] = results_for_plot.apply(
            lambda row: f"{display_lab_name(row['Lab'])} ({row['Aggregation']})", axis=1
        )

        subset_original = results_for_plot[results_for_plot["Predictor"].isin(["ML_Prediction", "overall_pct"])]
        if not subset_original.empty:
            plot_regression_associations(subset_original, report_plot_path("04_lab_associations_plot.png"))

    else:
        print("\nNo association results generated.")

    if avail_records:
        avail_df = pd.DataFrame(avail_records)
        avail_df["_disease_order"] = avail_df["Disease"].map(condition_sort_key)
        avail_df = avail_df.sort_values(
            ["_disease_order", "Lab"], kind="stable"
        ).drop(columns=["_disease_order"])
        avail_df = apply_display_names(
            avail_df, {"Disease": "condition", "Lab": "lab"},
        )
        avail_df["n_cases"] = format_count_column(avail_df["n_cases"])
        avail_df["n_with_lab"] = format_count_column(avail_df["n_with_lab"])
        avail_df["pct_available"] = format_percent_column(
            avail_df["pct_available"], decimals=1, already_percent=True,
        )
        avail_df = avail_df.rename(columns={
            "n_cases": "Cases",
            "n_with_lab": "Cases with lab",
            "pct_available": "Available (%)",
        })
        avail_df = rename_publication_columns(avail_df)
        avail_path = report_table_path("04_lab_availability.csv")
        avail_df.to_csv(avail_path, index=False)
        print(f"\nLab availability saved to {avail_path}")


if __name__ == "__main__":
    main()
