import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

_REPO_ROOT = Path(__file__).resolve().parents[1]
if (_REPO_ROOT / "config.py").is_file() and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from config import parse_dataset_arg
from utils import (
    add_fdr_columns,
    apply_display_names,
    classify_variant,
    condition_sort_key,
    format_count_column,
    format_count_column_masked,
    format_estimate_ci_column,
    format_p_column,
    fill_missing_cci,
    random_effects_meta_analysis,
    zscore_series,
)

CATEGORY_ORDER = ["noncarrier", "B/LB", "VUS", "P/LP"]
TERM_ORDER = ["P_LP", "VUS", "B_LB"]
TERM_LABELS = {
    "P_LP": "P/LP/pLOF vs noncarrier",
    "VUS": "VUS vs noncarrier",
    "B_LB": "B/LB vs noncarrier",
}

CFG = parse_dataset_arg(sys.argv)
IS_AOU = CFG["name"] == "aou"
_fmt_count = format_count_column_masked if IS_AOU else format_count_column
ID = CFG["id_col"]

PARTICIPANT_CLASSIFICATION = CFG["carrier_status"]
PREDICTIONS_PATH = CFG["predictions"]
INPUT_PATH = CFG["ml_input"]
STATUS_PATH = CFG["status"]
PHENOTYPES = CFG["phenotypes"]
DEMOG_PATH = CFG["demog"]
MIN_N = 30
MIN_REF_N = 10
MIN_CARRIER_N = 10
PHENO_OUTCOMES = ["total_hpo_pct", "total_util_pct", "overall_pct"]
REGRESSION_CSV = CFG["out_02_csv"]
UTIL_SENS_CSV = CFG["out_02b_util_csv"]


def add_zscore_columns(
    df: pd.DataFrame,
    outcome_cols: list[str],
    group_col: str,
) -> None:
    for col in outcome_cols:
        series = pd.to_numeric(df[col], errors="coerce")
        means = series.groupby(df[group_col]).transform("mean")
        stds = series.groupby(df[group_col]).transform(lambda x: x.std(ddof=0))
        df[f"{col}_z"] = (series - means) / stds.replace(0, np.nan)


def load_inputs() -> pd.DataFrame:
    carriers = pd.read_csv(
        PARTICIPANT_CLASSIFICATION,
        sep="\t",
        usecols=[ID, "DISEASE", "GENETIC_STATUS", "PATHOGENICITY_CLASS"],
    )
    carriers = carriers.rename(
        columns={
            "DISEASE": "Condition",
            "GENETIC_STATUS": "genetic_status",
            "PATHOGENICITY_CLASS": "path_class",
        }
    )
    carriers["variant_category"] = classify_variant(carriers["path_class"], carriers["genetic_status"])

    predictions = pd.read_parquet(PREDICTIONS_PATH, columns=[ID, "Condition", "prediction"])

    status = pd.read_parquet(
        STATUS_PATH,
        columns=[ID, "Condition", "status"],
    ).rename(columns={"status": "case_status"})
    status["case_status"] = pd.to_numeric(status["case_status"], errors="coerce")
    status = status[status["case_status"].isin([0, 1])].copy()

    covariates = pd.read_parquet(
        INPUT_PATH,
        columns=["Condition", ID, "age", "gender"],
    )

    phenotypes = pd.read_parquet(
        PHENOTYPES,
        columns=[ID, "Condition", "total_hpo_pct", "total_util_pct", "overall_pct", "cci_comorbidity_only"],
    )

    df = status.merge(covariates, on=[ID, "Condition"], how="left")
    df = df.merge(
        predictions[[ID, "Condition", "prediction"]],
        on=[ID, "Condition"],
        how="left",
    )
    df = df.merge(
        phenotypes,
        on=[ID, "Condition"],
        how="left",
    )
    df = df.merge(
        carriers[[ID, "Condition", "variant_category"]],
        on=[ID, "Condition"],
        how="left",
    )
    df = fill_missing_cci(df)
    df = df[df["variant_category"].notna()].copy()
    demog_yf = pd.read_parquet(DEMOG_PATH, columns=[ID, "years_followed"]).drop_duplicates(subset=[ID])
    df = df.merge(demog_yf, on=ID, how="left")
    pheno_cols = ["total_hpo_pct", "total_util_pct", "overall_pct"]
    df[pheno_cols] = df[pheno_cols].apply(pd.to_numeric, errors="coerce").fillna(0)

    add_zscore_columns(
        df,
        ["prediction"],
        "Condition",
    )

    df["variant_category"] = pd.Categorical(
        df["variant_category"],
        categories=CATEGORY_ORDER,
        ordered=True,
    )
    return df


def _count_col_name(category: str) -> str:
    slug = category.lower().replace("/", "_").replace(" ", "_").replace("-", "_")
    return f"n_{slug}"


def _counts_payload(counts: pd.Series, category_order: list[str]) -> dict:
    return {_count_col_name(cat): int(counts.loc[cat]) for cat in category_order}


def run_regression(
    df: pd.DataFrame,
    outcome: str,
    subset_label: str,
    min_n: int,
    min_ref_n: int,
    min_carrier_n: int,
    category_col: str = "variant_category",
    category_order: list[str] = CATEGORY_ORDER,
    adjust_utilization: bool = False,
) -> pd.DataFrame:
    results = []
    outcome_col = "prediction_z" if outcome == "prediction" else outcome
    reference_category = category_order[0]
    carrier_categories = category_order[1:]
    for condition, d in df.groupby("Condition"):
        d = d.copy()
        req = [outcome_col, "age", "gender", "cci_comorbidity_only", "years_followed", category_col]
        if adjust_utilization:
            req.append("total_util_pct")
        d = d.dropna(subset=req)
        if len(d) < min_n:
            continue

        age_z = zscore_series(pd.to_numeric(d["age"], errors="coerce"), ddof=0).rename("age_z")
        cci_z = zscore_series(pd.to_numeric(d["cci_comorbidity_only"], errors="coerce"), ddof=0).rename("cci_z")
        years_followed_z = zscore_series(pd.to_numeric(d["years_followed"], errors="coerce"), ddof=0).rename("years_followed_z")
        x_cols = [d[category_col], age_z, d[["gender"]], cci_z, years_followed_z]
        if adjust_utilization:
            util_z = zscore_series(pd.to_numeric(d["total_util_pct"], errors="coerce"), ddof=0).rename("util_z")
            x_cols.append(util_z)
        X = pd.concat(x_cols, axis=1)
        dummies = pd.get_dummies(X.pop(category_col), drop_first=True)
        if dummies.empty:
            continue
        dummies = dummies.rename(columns=lambda c: f"variant_{c.replace('/', '_').replace(' ', '_')}")
        X = pd.concat([dummies, X], axis=1)
        X = X.apply(pd.to_numeric, errors="coerce")
        y_raw = pd.to_numeric(d[outcome_col], errors="coerce")
        y = y_raw if outcome == "prediction" else zscore_series(y_raw, ddof=0)
        valid = X.notna().all(axis=1) & y.notna()
        d = d.loc[valid].copy()
        X = X.loc[valid]
        y = y.loc[valid]
        if len(y) < min_n:
            continue
        d[category_col] = pd.Categorical(d[category_col], categories=category_order, ordered=True)
        counts = d[category_col].value_counts().reindex(category_order).fillna(0)
        if counts.loc[reference_category] < min_ref_n:
            continue
        if any(counts.loc[cat] < min_carrier_n for cat in carrier_categories):
            continue
        X = X.loc[:, X.nunique(dropna=False) > 1]
        if X.empty:
            continue
        X = sm.add_constant(X, has_constant="add")
        X = X.astype(float)

        model = sm.OLS(y, X).fit()
        if not np.isfinite(model.params).all():
            continue
        if not np.isfinite(model.bse).all():
            continue

        conf = model.conf_int()
        for col in dummies.columns:
            if col not in model.params:
                continue
            results.append(
                {
                    "Condition": condition,
                    "subset": subset_label,
                    "outcome": outcome,
                    "term": col.replace("variant_", ""),
                    "n": len(d),
                    "coef": model.params[col],
                    "std_error": model.bse[col],
                    "p_value": model.pvalues[col],
                    "ci_lower": conf.loc[col, 0],
                    "ci_upper": conf.loc[col, 1],
                    **_counts_payload(counts, category_order),
                }
            )
    return pd.DataFrame(results)


def run_pooled_meta_analysis(
    per_disease_results: pd.DataFrame,
    outcome: str,
    subset_label: str,
    category_order: list[str] = CATEGORY_ORDER,
) -> pd.DataFrame:
    if per_disease_results.empty:
        return pd.DataFrame()

    pooled_rows = []
    for term, term_df in per_disease_results.groupby("term", sort=False):
        pooled = random_effects_meta_analysis(
            term_df,
            condition_label="ALL",
            subset=subset_label,
            outcome=outcome,
            term=term,
        )
        if pooled.empty:
            continue
        count_cols = [_count_col_name(cat) for cat in category_order]
        for col in count_cols:
            if col in term_df.columns:
                pooled[col] = int(term_df[col].sum())
        pooled_rows.append(pooled)

    return pd.concat(pooled_rows, ignore_index=True) if pooled_rows else pd.DataFrame()


def main() -> None:
    REGRESSION_CSV.parent.mkdir(parents=True, exist_ok=True)

    df = load_inputs()

    ml_overall = run_regression(df, "prediction", "overall", MIN_N, MIN_REF_N, MIN_CARRIER_N)
    ml_pooled_overall = run_pooled_meta_analysis(
        ml_overall,
        "prediction",
        "overall",
    )
    ml_results = pd.concat([ml_overall, ml_pooled_overall], ignore_index=True)

    pheno_results = []
    for outcome in PHENO_OUTCOMES:
        per_disease = run_regression(df, outcome, "overall", MIN_N, MIN_REF_N, MIN_CARRIER_N)
        pheno_results.append(per_disease)
        pheno_results.append(
            run_pooled_meta_analysis(per_disease, outcome, "overall")
        )
    pheno_results_df = pd.concat(pheno_results, ignore_index=True) if pheno_results else pd.DataFrame()

    combined_results = pd.concat(
        [ml_results, pheno_results_df],
        ignore_index=True,
    )
    _non_all = combined_results["Condition"] != "ALL"
    _fdr = add_fdr_columns(
        combined_results[_non_all],
        p_col="p_value",
        group_cols=["subset", "outcome", "term"],
        q_col="q_value",
    )
    combined_results["q_value"] = np.nan
    combined_results.loc[_non_all, "q_value"] = _fdr["q_value"].values
    outcome_order = {"prediction": 0, "total_hpo_pct": 1, "total_util_pct": 2, "overall_pct": 3}
    term_order_map = {name: idx for idx, name in enumerate(TERM_ORDER)}
    combined_results["_outcome_order"] = combined_results["outcome"].map(outcome_order)
    combined_results["_term_order"] = combined_results["term"].map(term_order_map)
    combined_results["_condition_order"] = combined_results["Condition"].map(
        lambda condition: (-1, "") if condition == "ALL" else condition_sort_key(condition)
    )
    combined_results = combined_results.sort_values(
        ["_outcome_order", "_term_order", "_condition_order"],
        kind="stable",
    ).drop(columns=["_outcome_order", "_term_order", "_condition_order"])

    export_df = apply_display_names(
        combined_results,
        {"Condition": "condition", "outcome": "metric"},
    )
    export_df["term"] = export_df["term"].map(lambda v: TERM_LABELS.get(v, v))
    export_df["Standardized β (95% CI)"] = format_estimate_ci_column(
        export_df, "coef", "ci_lower", "ci_upper", decimals=2,
    )
    export_df = export_df.drop(columns=["coef", "ci_lower", "ci_upper", "subset"])
    export_df["p_value"] = format_p_column(export_df["p_value"])
    export_df["q_value"] = format_p_column(export_df["q_value"])
    for col in ["n", "n_noncarrier", "n_b_lb", "n_vus", "n_p_lp"]:
        if col in export_df.columns:
            export_df[col] = _fmt_count(export_df[col])
    export_df = export_df.rename(columns={
        "Condition": "Disease", "outcome": "Outcome", "term": "Contrast",
        "p_value": "P value", "q_value": "Bonferroni p value",
        "n_noncarrier": "Noncarrier n", "n_b_lb": "B/LB n", "n_vus": "VUS n", "n_p_lp": "P/LP/pLOF n",
    })
    column_order = [
        "Disease", "Outcome", "Contrast", "n",
        "Standardized β (95% CI)", "P value", "Bonferroni p value",
        "Noncarrier n", "B/LB n", "VUS n", "P/LP/pLOF n",
    ]
    ordered_cols = [c for c in column_order if c in export_df.columns]
    export_df = export_df[ordered_cols]
    export_df.to_csv(REGRESSION_CSV, index=False)
    print(f"Wrote table to {REGRESSION_CSV}")

    # Baseline-utilization sensitivity analysis:
    # Compare primary model vs + baseline healthcare utilization adjustment for
    # Predicted expressivity and HPO phenotype burden (P/LP/pLOF vs noncarrier).
    run_utilization_sensitivity(df, combined_results)


def run_utilization_sensitivity(df: pd.DataFrame, primary_results: pd.DataFrame) -> None:
    sens_outcomes = ["prediction", "total_hpo_pct"]
    sens_labels = {
        "prediction": "Predicted expressivity",
        "total_hpo_pct": "HPO phenotype burden",
    }
    rows = []
    for outcome in sens_outcomes:
        base_sub = primary_results[
            (primary_results["outcome"] == outcome)
            & (primary_results["term"] == "P_LP")
            & (primary_results["subset"] == "overall")
        ].copy()
        base_sub["adjustment"] = "Primary model"
        rows.append(base_sub)

        adj_per = run_regression(
            df, outcome, "util_adjusted", MIN_N, MIN_REF_N, MIN_CARRIER_N,
            adjust_utilization=True,
        )
        adj_per = adj_per[adj_per["term"] == "P_LP"].copy()
        if not adj_per.empty:
            adj_pool = run_pooled_meta_analysis(adj_per, outcome, "util_adjusted")
            adj_all = pd.concat([adj_per, adj_pool], ignore_index=True)
            adj_all["adjustment"] = "+ Healthcare utilization"
            rows.append(adj_all)

    if not rows:
        return
    sens_df = pd.concat(rows, ignore_index=True)
    non_all = sens_df["Condition"] != "ALL"
    fdr_sub = add_fdr_columns(
        sens_df[non_all],
        p_col="p_value",
        group_cols=["outcome", "adjustment"],
        q_col="q_value",
    )
    sens_df["q_value"] = np.nan
    sens_df.loc[non_all, "q_value"] = fdr_sub["q_value"].values

    outcome_order = {"prediction": 0, "total_hpo_pct": 1}
    adj_order = {"Primary model": 0, "+ Healthcare utilization": 1}
    sens_df["_o"] = sens_df["outcome"].map(outcome_order)
    sens_df["_a"] = sens_df["adjustment"].map(adj_order)
    sens_df["_c"] = sens_df["Condition"].map(lambda c: (-1, "") if c == "ALL" else condition_sort_key(c))
    sens_df = sens_df.sort_values(["_o", "_c", "_a"], kind="stable").drop(columns=["_o", "_a", "_c"])

    export_df = apply_display_names(sens_df, {"Condition": "condition", "outcome": "metric"})
    export_df["Standardized β (95% CI)"] = format_estimate_ci_column(
        export_df, "coef", "ci_lower", "ci_upper", decimals=2,
    )
    export_df["P value"] = format_p_column(export_df["p_value"])
    export_df["Bonferroni p value"] = format_p_column(export_df["q_value"])
    export_df["n"] = _fmt_count(export_df["n"])
    export_df["P/LP/pLOF n"] = _fmt_count(export_df["n_p_lp"])
    export_df = export_df.rename(columns={
        "Condition": "Disease",
        "outcome": "Outcome",
        "adjustment": "Model",
    })[
        ["Disease", "Outcome", "Model", "n", "P/LP/pLOF n", "Standardized β (95% CI)", "P value", "Bonferroni p value"]
    ]
    UTIL_SENS_CSV.parent.mkdir(parents=True, exist_ok=True)
    export_df.to_csv(UTIL_SENS_CSV, index=False)
    print(f"Wrote utilization sensitivity table to {UTIL_SENS_CSV}")


if __name__ == "__main__":
    main()
