import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from config import ML_INPUT_PATH, ML_RESULTS_DIR, TARGET_DISEASES
from utils import (
    apply_display_names,
    bootstrap_ci,
    condition_sort_key,
    condition_to_slug,
    format_count_column,
    format_estimate_ci_column,
    get_features,
    get_fold,
    iter_prediction_files,
    load_prediction_cohorts,
    parse_prediction_filename,
    report_table_path,
)

BASE_DIR = _REPO_ROOT
INPUT_FILE = BASE_DIR / ML_INPUT_PATH
RESULTS_DIR = BASE_DIR / ML_RESULTS_DIR
OUTPUT_CSV = report_table_path("03_model_performance_summary.csv")

COHORT_SELECTORS = {
    "matched_only": lambda df: df[df["in_matched_cohort"]],
    "all_controls": lambda df: df,
}


def binary_benchmark_path(disease: str, results_dir: Path = RESULTS_DIR) -> Path:
    return results_dir / f"{condition_to_slug(disease)}_binary_weighted_predictions.csv"


def get_or_fit_binary_benchmark(disease: str, results_dir: Path = RESULTS_DIR) -> pd.DataFrame:
    """Run or load 5x5 nested CV binary ML-penetrance baseline on the exact matched MSDW cohort."""
    cache_path = binary_benchmark_path(disease, results_dir)
    if cache_path.exists():
        return pd.read_csv(cache_path)

    print(f"  Fitting binary ML-penetrance benchmark (5x5 nested CV) for {disease}...")
    _, matched_df = load_prediction_cohorts(input_path=str(INPUT_FILE), disease_name=disease)
    X, y_burden, groups, _ = get_features(matched_df)
    y_bin = (matched_df["status"] == 1).astype(float)

    n_cases = int((matched_df["status"] == 1).sum())
    n_controls = int((matched_df["status"] == 0).sum())
    ratio = n_controls / n_cases if n_cases > 0 else 1.0
    weights = pd.Series(np.ones(len(X)), index=X.index, dtype=float)
    weights.loc[matched_df["status"] == 1] = ratio

    groups_fixed = groups.copy().fillna(matched_df["PERSON_ID"])
    folds = groups_fixed.apply(get_fold)
    holdout_preds = pd.Series(index=X.index, dtype=float)

    for fold in range(5):
        train_idx = np.where(folds.values != fold)[0]
        test_idx = np.where(folds.values == fold)[0]
        if len(test_idx) == 0:
            continue

        X_outer_train, X_outer_test = X.iloc[train_idx], X.iloc[test_idx]
        y_outer_train = y_bin.iloc[train_idx]
        groups_outer_train = groups_fixed.iloc[train_idx]
        w_outer_train = weights.iloc[train_idx]

        inner_gkf = GroupKFold(n_splits=5)
        inner_preds_accum = np.zeros(len(X_outer_test))
        n_inner = 0
        for inner_train_idx, inner_val_idx in inner_gkf.split(
            X_outer_train, y_outer_train, groups_outer_train
        ):
            model = xgb.XGBClassifier(
                objective="binary:logistic",
                n_estimators=10000,
                enable_categorical=True,
                n_jobs=-1,
                random_state=42,
                early_stopping_rounds=15,
                eval_metric="logloss",
            )
            model.fit(
                X_outer_train.iloc[inner_train_idx],
                y_outer_train.iloc[inner_train_idx],
                sample_weight=w_outer_train.iloc[inner_train_idx],
                eval_set=[(X_outer_train.iloc[inner_val_idx], y_outer_train.iloc[inner_val_idx])],
                sample_weight_eval_set=[w_outer_train.iloc[inner_val_idx]],
                verbose=False,
            )
            inner_preds_accum += model.predict_proba(X_outer_test)[:, 1]
            n_inner += 1
        holdout_preds.iloc[test_idx] = inner_preds_accum / max(n_inner, 1)

    out_df = matched_df[["PERSON_ID", "match_group", "status", "in_matched_cohort"]].copy()
    out_df["Actual"] = y_burden.to_numpy()
    out_df["Predicted"] = holdout_preds.to_numpy()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(cache_path, index=False)
    return out_df


def compute_prediction_metrics(df, disease, model_label, cohort_name):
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
        "Model": model_label,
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


def analyze_prediction_files(results_dir, output_csv):
    csv_files = [
        p for p in iter_prediction_files(results_dir=results_dir, weighted=True)
        if "reg_logistic" in p.name
    ]
    if not csv_files:
        print(f"No prediction files found in {results_dir}")
        return None

    results = []
    for csv_file in csv_files:
        df = pd.read_csv(csv_file)
        disease, _ = parse_prediction_filename(csv_file)
        required_columns = {"PERSON_ID", "Actual", "Predicted", "in_matched_cohort"}
        missing = required_columns - set(df.columns)
        if missing:
            raise KeyError(f"Missing required columns in {csv_file}: {sorted(missing)}")

        for cohort_name, selector in COHORT_SELECTORS.items():
            cohort_df = selector(df).copy()
            results.append(
                compute_prediction_metrics(cohort_df, disease, "Predicted expressivity", cohort_name)
            )

        # Head-to-head binary ML-penetrance baseline on the identical matched cohort
        bin_df = get_or_fit_binary_benchmark(disease, Path(results_dir))
        results.append(
            compute_prediction_metrics(bin_df, disease, "Binary ML-penetrance", "matched_only")
        )

    results_df = pd.DataFrame(results)
    model_order = {"Predicted expressivity": 0, "Binary ML-penetrance": 1}
    cohort_order = {"matched_only": 0, "all_controls": 1}
    results_df["_model_order"] = results_df["Model"].map(model_order)
    results_df["_cohort_order"] = results_df["Cohort"].map(cohort_order)
    results_df["_disease_order"] = results_df["Disease"].map(condition_sort_key)
    results_df = results_df.sort_values(
        ["_model_order", "_cohort_order", "_disease_order"],
        kind="stable",
    ).drop(columns=["_model_order", "_cohort_order", "_disease_order"])

    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    export_df = apply_display_names(
        results_df[results_df["N_Cases"] >= 10],
        {
            "Disease": "condition",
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
        ["Model", "Disease", "Cohort", "N_Subjects", "N_Cases", "N_Controls", "Separation_AUROC_CI", "Case_Spearman_CI"]
    ].rename(columns={
        "N_Subjects": "n",
        "N_Cases": "Case n",
        "N_Controls": "Control n",
        "Separation_AUROC_CI": "AUROC (95% CI)",
        "Case_Spearman_CI": "Composite burden Spearman rho (95% CI)",
    })
    export_df.to_csv(output_csv, index=False)
    print(f"Model performance saved to {output_csv}")

    # Print summary comparison
    m_mle = results_df[(results_df["Model"] == "Predicted expressivity") & (results_df["Cohort"] == "matched_only")]
    m_bin = results_df[(results_df["Model"] == "Binary ML-penetrance") & (results_df["Cohort"] == "matched_only")]
    print(
        f"MSDW matched medians — Predicted expressivity: AUROC={m_mle['Separation_AUROC'].median():.3f}, "
        f"rho={m_mle['Case_Spearman'].median():.3f} | "
        f"Binary ML-penetrance: AUROC={m_bin['Separation_AUROC'].median():.3f}, "
        f"rho={m_bin['Case_Spearman'].median():.3f}"
    )

    return results_df


def main():
    analyze_prediction_files(str(RESULTS_DIR), OUTPUT_CSV)


if __name__ == "__main__":
    main()
