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
    apply_publication_style,
    display_condition_name,
    find_prediction_file,
    format_p_value,
    get_non_ml_covariates,
    load_case_control_outcomes,
    report_plot_path,
    report_table_path,
    save_figure,
    zscore_series,
)


CONDITION = "familial hypercholesterolemia"
MEDS_PATH = _REPO_ROOT / "msdw" / "meds" / "lipids_cleaned.parquet"
CORE_LIPIDS_PATH = _REPO_ROOT / "msdw" / "labs" / "core" / "core_cleaned_lipids.parquet"
ALL_TIME_LABS_PATH = _REPO_ROOT / "msdw" / "labs" / "all_time" / "all_time_cleaned_subset.parquet"
OUTPUT_ASSOC_CSV = report_table_path("08_lipid_med_associations.csv")
OUTPUT_JOINT_CSV = report_table_path("08_lipid_med_joint_ldl_associations.csv")
OUTPUT_PUBLICATION_CSV = report_table_path("08_lipid_med_associations_publication.csv")
OUTPUT_PLOT = report_plot_path("08_lipid_med_associations.png")

MIN_N = 30
MIN_POSITIVE_N = 10

LIPID_METRICS = [
    "any_lipid_med_years",
    "statin_years",
    "nonstatin_lipid_med_years",
    "advanced_lipid_therapy_years",
    "n_lipid_med_classes",
]
LIPID_LABELS = {
    "statin_years": "Statin years",
    "any_lipid_med_years": "Any lipid-medication years",
    "nonstatin_lipid_med_years": "Non-statin lipid-medication years",
    "advanced_lipid_therapy_years": "Advanced lipid-therapy years",
    "n_lipid_med_classes": "Number of lipid-medication classes",
}
PREDICTORS = {
    "Predicted": "Predicted expressivity",
    "overall_pct": "Composite burden",
    "recent_ldl_chol": "Recent median LDL cholesterol",
    "max_ldl_chol": "All-time max LDL cholesterol",
}
EXPRESSIVITY_PREDICTORS = ["Predicted", "overall_pct"]
LDL_PREDICTORS = ["recent_ldl_chol", "max_ldl_chol"]

apply_publication_style()


def load_analysis_frame() -> pd.DataFrame:
    print(f"Loading FH predictions and outcomes for {display_condition_name(CONDITION)}...")
    preds = pd.read_csv(find_prediction_file(CONDITION), usecols=["PERSON_ID", "Predicted", "status"])
    outcomes = load_case_control_outcomes(CONDITION)
    outcomes = outcomes[pd.to_numeric(outcomes["status"], errors="coerce").eq(1)].copy()
    covariates = get_non_ml_covariates()[
        ["PERSON_ID", "age", "is_female", "years_followed", "cci_comorbidity_only"]
    ].copy()
    meds = pd.read_parquet(MEDS_PATH).rename(columns={"person_id": "PERSON_ID"})
    recent_ldl = pd.read_parquet(
        CORE_LIPIDS_PATH,
        columns=["PERSON_ID", "abbreviation", "median"],
        filters=[("abbreviation", "==", "ldl_chol")],
    )
    recent_ldl = (
        recent_ldl.dropna(subset=["median"])
        [["PERSON_ID", "median"]]
        .rename(columns={"median": "recent_ldl_chol"})
        .groupby("PERSON_ID", as_index=False)["recent_ldl_chol"]
        .median()
    )
    max_ldl = pd.read_parquet(
        ALL_TIME_LABS_PATH,
        columns=["PERSON_ID", "abbreviation", "aggregation", "Condition", "value"],
        filters=[
            ("Condition", "==", CONDITION),
            ("abbreviation", "==", "ldl_chol"),
            ("aggregation", "==", "max"),
        ],
    )
    max_ldl = (
        max_ldl[["PERSON_ID", "value"]]
        .rename(columns={"value": "max_ldl_chol"})
        .groupby("PERSON_ID", as_index=False)["max_ldl_chol"]
        .max()
    )

    missing_metrics = sorted(set(LIPID_METRICS) - set(meds.columns))
    if missing_metrics:
        raise KeyError(f"Missing lipid metric columns in {MEDS_PATH}: {missing_metrics}")

    merged = outcomes.merge(
        preds.rename(columns={"status": "status_prediction"}),
        on="PERSON_ID",
        how="left",
    )
    if "status_prediction" in merged.columns:
        prediction_mask = merged["status_prediction"].notna()
        mismatch = merged.loc[prediction_mask, "status"].ne(
            merged.loc[prediction_mask, "status_prediction"]
        )
        if mismatch.any():
            raise ValueError("Status mismatch after merging FH prediction and outcome files.")
        merged = merged.drop(columns=["status_prediction"])

    merged = merged.merge(covariates, on="PERSON_ID", how="inner")
    merged = merged.merge(meds[["PERSON_ID"] + LIPID_METRICS], on="PERSON_ID", how="left")
    merged[LIPID_METRICS] = merged[LIPID_METRICS].fillna(0)
    merged = merged.merge(recent_ldl, on="PERSON_ID", how="left")
    merged = merged.merge(max_ldl, on="PERSON_ID", how="left")
    merged["status"] = pd.to_numeric(merged["status"], errors="coerce").astype(int)
    return merged[merged["status"].eq(1)].copy()


def _model_frame(
    df: pd.DataFrame,
    outcome: str,
    predictors: list[str],
) -> tuple[pd.Series, pd.DataFrame]:
    y = zscore_series(df[outcome], ddof=0).rename("outcome_z")
    x_parts = [
        zscore_series(df[predictor], ddof=0).rename(f"{predictor}_z")
        for predictor in predictors
    ]
    x_parts.extend(
        [
            zscore_series(df["age"], ddof=0).rename("age_z"),
            pd.to_numeric(df["is_female"], errors="coerce").rename("is_female"),
            zscore_series(df["years_followed"], ddof=0).rename("years_followed_z"),
            zscore_series(df["cci_comorbidity_only"], ddof=0).rename("cci_z"),
        ]
    )
    X = pd.concat(x_parts, axis=1)
    return y, X


def fit_ols(y: pd.Series, X: pd.DataFrame, terms: str | list[str], min_n: int = MIN_N):
    if isinstance(terms, str):
        terms = [terms]
    valid = y.notna() & X.notna().all(axis=1)
    y = y.loc[valid]
    X = X.loc[valid]
    if len(y) < min_n or any(term not in X.columns for term in terms):
        return None, len(y)

    X = X.loc[:, X.nunique(dropna=False) > 1]
    if any(term not in X.columns for term in terms):
        return None, len(y)
    X = sm.add_constant(X, has_constant="add").astype(float)
    model = sm.OLS(y.astype(float), X).fit()
    return model, len(y)


def partial_r2(model, term: str) -> float:
    if term not in model.tvalues:
        return float("nan")
    t_value = float(model.tvalues[term])
    return (t_value * t_value) / (t_value * t_value + float(model.df_resid))


def _result_row(
    *,
    model_name: str,
    outcome: str,
    predictor: str,
    model,
    n_obs: int,
    n_positive: int,
) -> dict:
    term = f"{predictor}_z"
    conf = model.conf_int().loc[term]
    return {
        "Condition": CONDITION,
        "Subset": "Cases",
        "Model": model_name,
        "Predictor": PREDICTORS[predictor],
        "predictor": predictor,
        "Lipid metric": LIPID_LABELS[outcome],
        "lipid_metric": outcome,
        "n": n_obs,
        "n_positive": n_positive,
        "coef": model.params[term],
        "std_error": model.bse[term],
        "ci_lower": conf[0],
        "ci_upper": conf[1],
        "p_value": model.pvalues[term],
        "partial_r2": partial_r2(model, term),
    }


def run_separate_associations(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for predictor in PREDICTORS:
        for metric in LIPID_METRICS:
            y, X = _model_frame(df, metric, [predictor])
            valid = y.notna() & X.notna().all(axis=1)
            positive_n = int((df.loc[valid, metric] > 0).sum())
            if positive_n < MIN_POSITIVE_N:
                continue
            model, n_obs = fit_ols(y, X, f"{predictor}_z")
            if model is None:
                continue
            rows.append(
                _result_row(
                    model_name="Separate adjusted model",
                    outcome=metric,
                    predictor=predictor,
                    model=model,
                    n_obs=n_obs,
                    n_positive=positive_n,
                )
            )
    return pd.DataFrame(rows)


def run_joint_ldl_associations(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric in LIPID_METRICS:
        for expressivity_predictor in EXPRESSIVITY_PREDICTORS:
            predictors = [expressivity_predictor] + LDL_PREDICTORS
            terms = [f"{predictor}_z" for predictor in predictors]
            y, X = _model_frame(df, metric, predictors)
            valid = y.notna() & X.notna().all(axis=1)
            positive_n = int((df.loc[valid, metric] > 0).sum())
            if positive_n < MIN_POSITIVE_N:
                continue
            model, n_obs = fit_ols(y, X, terms)
            if model is None:
                continue
            model_name = f"{PREDICTORS[expressivity_predictor]} plus LDL summaries"
            for predictor in predictors:
                rows.append(
                    _result_row(
                        model_name=model_name,
                        outcome=metric,
                        predictor=predictor,
                        model=model,
                        n_obs=n_obs,
                        n_positive=positive_n,
                    )
                )
    return pd.DataFrame(rows)


def add_formatted_columns(df: pd.DataFrame, coef_col: str = "coef") -> pd.DataFrame:
    if df.empty:
        return df.copy()
    result = df.copy()
    result["Standardized β (95% CI)"] = result.apply(
        lambda row: (
            f"{row[coef_col]:.3f} ({row['ci_lower']:.3f} to {row['ci_upper']:.3f})"
        ),
        axis=1,
    )
    result["p_value_formatted"] = result["p_value"].map(format_p_value)
    return result


def make_publication_table(assoc_df: pd.DataFrame) -> pd.DataFrame:
    if assoc_df.empty:
        return assoc_df.copy()

    table = assoc_df.copy()
    table["Bonferroni p value"] = (table["p_value"] * len(table)).clip(upper=1.0)
    table["Disease"] = table["Condition"].map(display_condition_name)
    table = table.rename(
        columns={
            "Lipid metric": "Outcome",
            "n": "N",
            "n_positive": "Medication-exposed n",
            "p_value": "P value",
        }
    )
    columns = [
        "Disease",
        "Predictor",
        "Outcome",
        "N",
        "Medication-exposed n",
        "Standardized β (95% CI)",
        "P value",
        "Bonferroni p value",
    ]
    return table[columns]


def plot_associations(assoc_df: pd.DataFrame) -> None:
    if assoc_df.empty:
        return

    metric_order = [metric for metric in LIPID_METRICS if metric in set(assoc_df["lipid_metric"])]
    predictor_grid = [
        ["Predicted", "overall_pct"],
        ["recent_ldl_chol", "max_ldl_chol"],
    ]
    fig, axes = plt.subplots(
        len(predictor_grid),
        len(predictor_grid[0]),
        figsize=(10.5, max(7.2, 0.90 * len(metric_order))),
        sharey=True,
    )
    axes = np.asarray(axes)
    y_base = np.arange(len(metric_order))

    for row_idx, predictor_row in enumerate(predictor_grid):
        for col_idx, predictor in enumerate(predictor_row):
            ax = axes[row_idx, col_idx]
            predictor_label = PREDICTORS[predictor]
            plot_df = assoc_df[assoc_df["predictor"] == predictor].set_index("lipid_metric")
            coefs = []
            lows = []
            highs = []
            for metric in metric_order:
                if metric in plot_df.index:
                    row = plot_df.loc[metric]
                    coefs.append(row["coef"])
                    lows.append(row["ci_lower"])
                    highs.append(row["ci_upper"])
                else:
                    coefs.append(np.nan)
                    lows.append(np.nan)
                    highs.append(np.nan)
            coef_arr = np.array(coefs, dtype=float)
            low_arr = np.array(lows, dtype=float)
            high_arr = np.array(highs, dtype=float)
            xerr = np.vstack([coef_arr - low_arr, high_arr - coef_arr])
            ax.errorbar(
                coef_arr,
                y_base,
                xerr=xerr,
                fmt="o",
                color="#4c72b0",
                ecolor="#4c72b0",
                elinewidth=1.3,
                capsize=0,
            )

            ax.axvline(0, color="black", linestyle="--", linewidth=1)
            ax.set_title(predictor_label)
            if row_idx == len(predictor_grid) - 1:
                ax.set_xlabel("Standardized β (95% CI)")
            else:
                ax.set_xlabel("")
            ax.grid(axis="x", linestyle="--", alpha=0.3)
            if col_idx == 0:
                ax.set_yticks(y_base)
                ax.set_yticklabels([LIPID_LABELS[metric] for metric in metric_order])
            else:
                ax.tick_params(labelleft=False)

    fig.tight_layout()
    save_figure(fig, OUTPUT_PLOT, dpi=300)
    plt.close(fig)


def main() -> None:
    df = load_analysis_frame()
    print(
        "FH case cohort: "
        f"{len(df):,} participants; "
        f"{int((df['any_lipid_med_years'] > 0).sum()):,} with lipid-medication exposure."
    )

    assoc_df = add_formatted_columns(run_separate_associations(df), coef_col="coef")
    joint_df = add_formatted_columns(run_joint_ldl_associations(df), coef_col="coef")
    publication_df = make_publication_table(assoc_df)

    assoc_df.to_csv(OUTPUT_ASSOC_CSV, index=False)
    joint_df.to_csv(OUTPUT_JOINT_CSV, index=False)
    publication_df.to_csv(OUTPUT_PUBLICATION_CSV, index=False)
    plot_associations(assoc_df)

    print(f"Wrote adjusted FH case associations to {OUTPUT_ASSOC_CSV}")
    print(f"Wrote joint FH case associations to {OUTPUT_JOINT_CSV}")
    print(f"Wrote publication FH case associations to {OUTPUT_PUBLICATION_CSV}")
    print(f"Wrote plot to {OUTPUT_PLOT}")


if __name__ == "__main__":
    main()
