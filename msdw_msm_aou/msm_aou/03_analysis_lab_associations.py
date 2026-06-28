import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import pandas as pd
import statsmodels.api as sm

_REPO_ROOT = Path(__file__).resolve().parents[1]
if (_REPO_ROOT / "config.py").is_file() and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from config import parse_dataset_arg
from utils import (
    add_fdr_columns,
    apply_display_names,
    apply_publication_style,
    condition_sort_key,
    display_lab_name,
    format_count_column,
    format_count_column_masked,
    format_estimate_ci_column,
    format_p_column,
    format_percent_column,
    fill_missing_cci,
    plot_regression_associations,
    zscore_series,
)

CFG = parse_dataset_arg(sys.argv)
IS_AOU = CFG["name"] == "aou"
_fmt_count = format_count_column_masked if IS_AOU else format_count_column
ID = CFG["id_col"]

PREDICTIONS_PATH = CFG["predictions"]
STATUS_PATH = CFG["status"]
INPUT_PATH = CFG["ml_input"]
PHENOTYPES = CFG["phenotypes"]
LABS_PATH = CFG["labs"]
DISEASE_LAB_MAP = CFG["disease_lab_map"]
CARRIER_STATUS_PATH = CFG["carrier_status"]
DEMOG_PATH = CFG["demog"]

OUTPUT_CSV = CFG["out_03_csv"]
OUTPUT_PLOT = CFG["out_03_plot"]

MIN_N = 30
COVARIATES = ["age", "gender", "cci_comorbidity_only", "years_followed"]
apply_publication_style()


def format_lab_label(value: str) -> str:
    if " (" in value and value.endswith(")"):
        lab, suffix = value.rsplit(" (", 1)
        return f"{display_lab_name(lab)} ({suffix}"
    return display_lab_name(value)


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    predictions = pd.read_parquet(
        PREDICTIONS_PATH,
        columns=[ID, "Condition", "prediction"],
    )

    status = pd.read_parquet(
        STATUS_PATH,
        columns=[ID, "Condition", "status"],
    ).rename(columns={"status": "case_status"})
    status["case_status"] = pd.to_numeric(status["case_status"], errors="coerce")
    status = status[status["case_status"].isin([0, 1])].copy()

    covariates = pd.read_parquet(INPUT_PATH, columns=[ID, "Condition", "age", "gender"])
    cci = pd.read_parquet(PHENOTYPES, columns=[ID, "Condition", "cci_comorbidity_only", "overall_pct"])

    demog_yf = pd.read_parquet(DEMOG_PATH, columns=[ID, "years_followed"]).drop_duplicates(subset=[ID])
    base = predictions.merge(status, on=[ID, "Condition"], how="inner")
    base = base.merge(covariates, on=[ID, "Condition"], how="left")
    base = base.merge(cci, on=[ID, "Condition"], how="left")
    base = base.merge(demog_yf, on=ID, how="left")
    base = fill_missing_cci(base)

    disease_lab = pd.read_csv(DISEASE_LAB_MAP, usecols=["disease", "lab", "aggregation"])
    disease_lab = disease_lab[disease_lab["disease"].isin(base["Condition"].unique())]

    labs = pd.read_parquet(
        LABS_PATH,
        columns=["abbreviation", ID, "Condition", "value", "aggregation"],
    )
    labs = labs[labs["abbreviation"].isin(disease_lab["lab"].unique())]
    labs["value"] = pd.to_numeric(labs["value"], errors="coerce")

    carriers = pd.read_csv(
        CARRIER_STATUS_PATH, sep="\t", usecols=[ID, "DISEASE", "PATHOGENICITY_CLASS"],
    ).rename(columns={"DISEASE": "Condition"})
    plp = carriers[carriers["PATHOGENICITY_CLASS"] == "plp"][[ID, "Condition"]].copy()

    return base, labs, disease_lab, plp


def run_regression(df: pd.DataFrame, target_col: str, predictor_col: str) -> dict | None:
    cols = [target_col, predictor_col] + COVARIATES
    df_reg = df[cols].dropna()
    if len(df_reg) < MIN_N:
        return None

    X = df_reg[[predictor_col] + COVARIATES]
    X = X.apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(df_reg[target_col], errors="coerce")
    valid = X.notna().all(axis=1) & y.notna()
    X = X.loc[valid]
    y = y.loc[valid]
    if len(y) < MIN_N:
        return None
    nonconstant_covariates = [col for col in COVARIATES if X[col].nunique(dropna=False) > 1]
    X = X[[predictor_col] + nonconstant_covariates]

    X = sm.add_constant(X, has_constant="add").astype(float)
    model = sm.OLS(y, X).fit()

    coef = model.params[predictor_col]
    pval = model.pvalues[predictor_col]
    ci = model.conf_int().loc[predictor_col]
    return {
        "N": len(y),
        "Coef": coef,
        "P_Value": pval,
        "CI_Lower": ci[0],
        "CI_Upper": ci[1],
    }


def main() -> None:
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PLOT.parent.mkdir(parents=True, exist_ok=True)

    base, labs, disease_lab, plp = load_inputs()

    results = []
    avail_records = []
    for disease in disease_lab["disease"].unique():
        base_d = base[base["Condition"] == disease].copy()
        labs_d = labs[labs["Condition"] == disease]
        if base_d.empty or labs_d.empty:
            continue

        relevant = disease_lab[disease_lab["disease"] == disease]
        plp_d = plp[plp["Condition"] == disease]
        n_plp = len(plp_d)
        any_lab_ids = set()
        for _, row in relevant.iterrows():
            lab_abbr = row["lab"]
            agg = row["aggregation"]
            lab_data = labs_d[
                (labs_d["abbreviation"] == lab_abbr)
                & (labs_d["aggregation"] == agg)
            ]
            if lab_data.empty:
                continue

            n_with_lab = plp_d[ID].isin(lab_data[ID]).sum()
            avail_records.append({
                "Disease": disease, "Lab": lab_abbr,
                "n_plp_carriers": n_plp, "n_with_lab": int(n_with_lab),
                "pct_available": round(100 * n_with_lab / n_plp, 1) if n_plp else None,
            })
            any_lab_ids.update(lab_data[ID])

            dataset = base_d.merge(lab_data[[ID, "value"]], on=ID, how="inner")
            if dataset.empty or len(dataset) < MIN_N:
                continue

            cases_only = dataset[dataset["case_status"] == 1]
            if cases_only.empty or len(cases_only) < MIN_N:
                continue

            cases_only = cases_only.copy()
            cases_only["Lab_Std"] = zscore_series(cases_only["value"], ddof=0)
            cases_only["Pred_Std"] = zscore_series(cases_only["prediction"], ddof=0)
            cases_only["overall_pct_Std"] = zscore_series(cases_only["overall_pct"], ddof=0)

            for predictor_name, pred_col in [
                ("ML_Prediction", "Pred_Std"),
                ("overall_pct", "overall_pct_Std"),
            ]:
                res = run_regression(cases_only, "Lab_Std", pred_col)
                if not res:
                    continue
                res.update(
                    {
                        "Disease": disease,
                        "Lab": lab_abbr,
                        "Aggregation": agg,
                        "Lab_Label": f"{lab_abbr} ({agg})",
                        "Predictor": predictor_name,
                    }
                )
                results.append(res)

        if len(relevant) > 1 and any_lab_ids:
            n_any = plp_d[ID].isin(any_lab_ids).sum()
            avail_records.append({
                "Disease": disease, "Lab": "any",
                "n_plp_carriers": n_plp, "n_with_lab": int(n_any),
                "pct_available": round(100 * n_any / n_plp, 1) if n_plp else None,
            })

    if not results:
        print("No results generated.")
        return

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
        "Lab_Label",
        "Predictor",
        "N",
        "Coef",
        "P_Value",
        "q_value",
        "CI_Lower",
        "CI_Upper",
    ]
    results_df = results_df[cols]
    export_df = apply_display_names(
        results_df.drop(columns=["Lab_Label"]),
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
    export_df["P_Value"] = format_p_column(export_df["P_Value"])
    export_df["q_value"] = format_p_column(export_df["q_value"])
    export_df["N"] = _fmt_count(export_df["N"])
    export_df = export_df.rename(
        columns={
            "N": "n",
            "P_Value": "P value",
            "q_value": "Bonferroni p value",
        }
    )
    column_order = [
        "Disease", "Lab", "Aggregation", "Predictor", "n",
        "Standardized β (95% CI)", "P value", "Bonferroni p value",
    ]
    ordered_cols = [c for c in column_order if c in export_df.columns]
    other_cols = [c for c in export_df.columns if c not in ordered_cols]
    export_df = export_df[ordered_cols + other_cols]
    export_df.to_csv(OUTPUT_CSV, index=False)
    results_for_plot = results_df.copy()
    results_for_plot["Lab_Label"] = results_for_plot["Lab_Label"].apply(format_lab_label)
    plot_regression_associations(results_for_plot, OUTPUT_PLOT)
    print(f"Wrote results to {OUTPUT_CSV}")
    print(f"Wrote plot to {OUTPUT_PLOT}")

    if avail_records:
        avail_path = OUTPUT_CSV.with_name("03_lab_availability.csv")
        avail_df = pd.DataFrame(avail_records)
        avail_df = apply_display_names(
            avail_df,
            {"Disease": "condition", "Lab": "lab"},
        )
        avail_df["n_plp_carriers"] = _fmt_count(avail_df["n_plp_carriers"])
        avail_df["n_with_lab"] = _fmt_count(avail_df["n_with_lab"])
        avail_df["pct_available"] = format_percent_column(
            avail_df["pct_available"], decimals=1, already_percent=True,
        )
        avail_df = avail_df.rename(columns={
            "n_plp_carriers": "P/LP/pLOF carrier n",
            "n_with_lab": "n with lab",
            "pct_available": "% available",
        })
        avail_df.to_csv(avail_path, index=False)
        print(f"Wrote lab availability to {avail_path}")


if __name__ == "__main__":
    main()
