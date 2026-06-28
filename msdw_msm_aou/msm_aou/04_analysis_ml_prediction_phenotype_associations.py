import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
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
    apply_publication_style,
    classify_variant,
    compact_legend_kwargs,
    condition_sort_key,
    display_condition_name,
    display_subset_name,
    forest_disease_order,
    format_count_column,
    format_count_column_masked,
    format_estimate_ci_column,
    format_number_column,
    format_p_column,
    fill_missing_cci,
    random_effects_meta_analysis,
    save_figure,
    zscore_series,
)

CATEGORY_ORDER = ["noncarrier", "B/LB", "VUS", "P/LP"]
SUBSET_ORDER = [
    "all_with_prediction",
    "diagnosis_code",
    "no_diagnosis_code",
    "noncarrier",
    "plp_carrier",
]
SUBSET_COLORS = {
    "all_with_prediction": "#4E79A7",
    "diagnosis_code": "#F28E2B",
    "no_diagnosis_code": "#B07AA1",
    "noncarrier": "#76B7B2",
    "plp_carrier": "#59A14F",
}
PLOT_SUBSET_ORDER = [
    "all_with_prediction",
    "diagnosis_code",
    "plp_carrier",
]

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
OUTPUT_CSV = CFG["out_04_csv"]
OUTPUT_PLOT = CFG["out_04_plot"]

MIN_N = 30
OUTCOMES = ["total_hpo_pct", "total_util_pct", "overall_pct"]
OUTCOME_LABELS = {
    "total_hpo_pct": "HPO phenotype burden",
    "total_util_pct": "Healthcare utilization burden",
    "overall_pct": "Composite burden",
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


def load_inputs() -> pd.DataFrame:
    carriers = pd.read_csv(
        PARTICIPANT_CLASSIFICATION,
        sep="\t",
        usecols=[ID, "DISEASE", "GENETIC_STATUS", "PATHOGENICITY_CLASS"],
    ).rename(
        columns={
            "DISEASE": "Condition",
            "GENETIC_STATUS": "genetic_status",
            "PATHOGENICITY_CLASS": "path_class",
        }
    )
    carriers["variant_category"] = classify_variant(carriers["path_class"], carriers["genetic_status"])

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

    covariates = pd.read_parquet(
        INPUT_PATH,
        columns=[ID, "Condition", "age", "gender"],
    )

    phenotypes = pd.read_parquet(
        PHENOTYPES,
        columns=[ID, "Condition", "total_hpo_pct", "total_util_pct", "overall_pct", "cci_comorbidity_only"],
    )

    demog_yf = pd.read_parquet(DEMOG_PATH, columns=[ID, "years_followed"]).drop_duplicates(subset=[ID])
    df = predictions.merge(status, on=[ID, "Condition"], how="inner")
    df = df.merge(covariates, on=[ID, "Condition"], how="left")
    df = df.merge(phenotypes, on=[ID, "Condition"], how="left")
    df = df.merge(demog_yf, on=ID, how="left")
    df = df.merge(
        carriers[[ID, "Condition", "variant_category"]],
        on=[ID, "Condition"],
        how="left",
    )
    df = fill_missing_cci(df)
    df["variant_category"] = pd.Categorical(
        df["variant_category"],
        categories=CATEGORY_ORDER,
        ordered=True,
    )

    numeric_cols = ["prediction", "age", "gender", "total_hpo_pct", "total_util_pct", "overall_pct", "cci_comorbidity_only"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def build_subsets(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    base = df[df["prediction"].notna()].copy()
    genetic_base = base[base["variant_category"].notna()].copy()
    subsets = {
        "all_with_prediction": base,
        "diagnosis_code": base[base["case_status"] == 1].copy(),
        "no_diagnosis_code": base[base["case_status"] == 0].copy(),
        "noncarrier": genetic_base[genetic_base["variant_category"] == "noncarrier"].copy(),
        "plp_carrier": genetic_base[genetic_base["variant_category"] == "P/LP"].copy(),
    }
    return subsets


def run_per_disease_regression(
    df: pd.DataFrame,
    outcome: str,
    subset_label: str,
    min_n: int,
) -> pd.DataFrame:
    results = []
    for condition, d in df.groupby("Condition"):
        d = d.copy()
        d = d.dropna(subset=[outcome, "prediction", "age", "gender", "cci_comorbidity_only", "years_followed"])
        if len(d) < min_n:
            continue

        pred_z = zscore_series(pd.to_numeric(d["prediction"], errors="coerce"), ddof=0).rename("prediction_z")
        age_z = zscore_series(pd.to_numeric(d["age"], errors="coerce"), ddof=0).rename("age_z")
        cci_z = zscore_series(pd.to_numeric(d["cci_comorbidity_only"], errors="coerce"), ddof=0).rename("cci_z")
        years_followed_z = zscore_series(pd.to_numeric(d["years_followed"], errors="coerce"), ddof=0).rename("years_followed_z")
        X = pd.concat([pred_z, age_z, d[["gender"]], cci_z, years_followed_z], axis=1).apply(pd.to_numeric, errors="coerce")
        y = zscore_series(d[outcome], ddof=0)
        valid = X.notna().all(axis=1) & y.notna()
        X = X.loc[valid]
        y = y.loc[valid]
        if len(y) < min_n:
            continue

        X = X.loc[:, X.nunique(dropna=False) > 1]
        if "prediction_z" not in X.columns:
            continue
        X = sm.add_constant(X, has_constant="add").astype(float)

        model = sm.OLS(y, X).fit()
        if not np.isfinite(model.params).all() or not np.isfinite(model.bse).all():
            continue

        conf = model.conf_int().loc["prediction_z"]
        results.append(
            {
                "Condition": condition,
                "subset": subset_label,
                "outcome": outcome,
                "n": len(y),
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
    subset_label: str,
) -> pd.DataFrame:
    if per_disease_results.empty:
        return pd.DataFrame()
    return random_effects_meta_analysis(
        per_disease_results,
        condition_label="ALL",
        subset=subset_label,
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

    plot_items: list[tuple[str, pd.DataFrame | None, list[str] | None]] = []
    max_len = 0
    for outcome in outcomes:
        plot_df = results_df[results_df["outcome"] == outcome].copy()
        if plot_df.empty:
            plot_items.append((outcome, None, None))
            continue

        order = forest_disease_order(plot_df["Condition"].unique())

        max_len = max(max_len, len(order))
        plot_items.append((outcome, plot_df, order))

    if not plot_items:
        return

    fig_height = max(4.5, 0.42 * max_len) * len(plot_items)
    fig, axes = plt.subplots(len(plot_items), 1, figsize=(14, fig_height), sharex=False)
    if len(plot_items) == 1:
        axes = [axes]
    show_titles = len(plot_items) > 1

    offsets = {
        "all_with_prediction": 0.15,
        "diagnosis_code": 0.0,
        "plp_carrier": -0.15,
    }

    for ax, (outcome, plot_df, order) in zip(axes, plot_items):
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
                label=display_subset_name(subset),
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
        ax.set_yticklabels(["Meta-analysis" if c == "ALL" else display_condition_name(c) for c in order])
        ax.set_xlabel("Standardized β for predicted expressivity (95% CI)")
        if show_titles:
            ax.set_title(outcome_label)
        ax.grid(axis="x", linestyle="--", alpha=0.3)
        ax.legend(
            **compact_legend_kwargs(loc="best"),
        )

    fig.tight_layout()
    save_figure(fig, output_path)
    plt.close(fig)


def main() -> None:
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PLOT.parent.mkdir(parents=True, exist_ok=True)

    df = load_inputs()
    subsets = build_subsets(df)

    results = []
    for subset_name, subset_df in subsets.items():
        for outcome in OUTCOMES:
            per_disease_results = run_per_disease_regression(subset_df, outcome, subset_name, MIN_N)
            results.append(per_disease_results)
            results.append(run_pooled_meta_analysis(per_disease_results, outcome, subset_name))

    results = [res for res in results if not res.empty]
    if not results:
        print("No results generated.")
        return

    results_df = pd.concat(results, ignore_index=True)
    _non_all = results_df["Condition"] != "ALL"
    _fdr = add_fdr_columns(
        results_df[_non_all],
        p_col="p_value",
        group_cols=["subset", "outcome"],
        q_col="q_value",
    )
    results_df["q_value"] = np.nan
    results_df.loc[_non_all, "q_value"] = _fdr["q_value"].values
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
    ).drop(columns=["_subset_order", "_outcome_order", "_condition_order"])
    export_df = results_df.reindex(columns=RESULT_COLUMNS + ["q_value"])
    export_df = apply_display_names(
        export_df,
        {
            "Condition": "condition",
            "subset": "subset",
            "outcome": "metric",
        },
    )
    export_df["Standardized β (95% CI)"] = format_estimate_ci_column(
        export_df, "coef", "ci_lower", "ci_upper", decimals=2,
    )
    export_df = export_df.drop(columns=["coef", "ci_lower", "ci_upper", "std_error"])
    export_df["p_value"] = format_p_column(export_df["p_value"])
    export_df["q_value"] = format_p_column(export_df["q_value"])
    export_df["n"] = _fmt_count(export_df["n"])
    _meta = export_df["Condition"] == "Meta-analysis"
    export_df.loc[_meta, "Condition"] = (
        "Meta-analysis (n=" + export_df.loc[_meta, "n_studies"].astype(int).astype(str) + ")"
    )
    export_df = export_df.drop(columns=["n_studies", "q_stat"])
    export_df["i2"] = format_number_column(export_df["i2"], decimals=1)
    export_df["tau2"] = format_number_column(export_df["tau2"], decimals=3)
    export_df = export_df.rename(
        columns={
            "Condition": "Disease",
            "subset": "Subset",
            "outcome": "Outcome",
            "p_value": "P value",
            "q_value": "Bonferroni p value",
            "tau2": "Tau squared",
            "i2": "I squared (%)",
        }
    )
    column_order = [
        "Disease", "Subset", "Outcome", "n",
        "Standardized β (95% CI)", "P value", "Bonferroni p value",
        "Tau squared", "I squared (%)",
    ]
    ordered_cols = [c for c in column_order if c in export_df.columns]
    other_cols = [c for c in export_df.columns if c not in ordered_cols]
    export_df = export_df[ordered_cols + other_cols]
    export_df.to_csv(OUTPUT_CSV, index=False)
    plot_results_df = results_df.reindex(columns=RESULT_COLUMNS + ["q_value"])
    plot_regression_grid(plot_results_df, ["overall_pct"], OUTCOME_LABELS, OUTPUT_PLOT)

    print(f"Wrote results to {OUTPUT_CSV}")
    print(f"Wrote plot to {OUTPUT_PLOT}")


if __name__ == "__main__":
    main()
