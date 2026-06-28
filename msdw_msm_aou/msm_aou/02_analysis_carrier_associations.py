import sys
from pathlib import Path
from typing import Optional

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
    forest_disease_order,
    format_count_column,
    format_count_column_masked,
    format_estimate_ci_column,
    format_p_column,
    fill_missing_cci,
    random_effects_meta_analysis,
    save_figure,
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
REGRESSION_PLOT = CFG["out_02_plot"]
REGRESSION_CSV = CFG["out_02_csv"]

apply_publication_style()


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
) -> pd.DataFrame:
    results = []
    outcome_col = "prediction_z" if outcome == "prediction" else outcome
    reference_category = category_order[0]
    carrier_categories = category_order[1:]
    for condition, d in df.groupby("Condition"):
        d = d.copy()
        d = d.dropna(subset=[outcome_col, "age", "gender", "cci_comorbidity_only", "years_followed", category_col])
        if len(d) < min_n:
            continue

        age_z = zscore_series(pd.to_numeric(d["age"], errors="coerce"), ddof=0).rename("age_z")
        cci_z = zscore_series(pd.to_numeric(d["cci_comorbidity_only"], errors="coerce"), ddof=0).rename("cci_z")
        years_followed_z = zscore_series(pd.to_numeric(d["years_followed"], errors="coerce"), ddof=0).rename("years_followed_z")
        X = pd.concat([d[category_col], age_z, d[["gender"]], cci_z, years_followed_z], axis=1)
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


def _build_plot_items(
    results_df: pd.DataFrame,
    outcomes: list[str],
    subset_label: str,
    term_order_list: list[str],
    primary_sort_term: str = "",
) -> tuple[list[tuple[str, Optional[pd.DataFrame], Optional[list[str]]]], int]:
    plot_items: list[tuple[str, Optional[pd.DataFrame], Optional[list[str]]]] = []
    shared_df = results_df[
        (results_df["outcome"].isin(outcomes))
        & (results_df["subset"] == subset_label)
        & (results_df["term"].isin(term_order_list))
    ]
    shared_order = forest_disease_order(shared_df["Condition"].unique()) if not shared_df.empty else []
    max_len = 0
    for outcome in outcomes:
        plot_df = results_df[
            (results_df["outcome"] == outcome)
            & (results_df["subset"] == subset_label)
            & (results_df["term"].isin(term_order_list))
        ].copy()
        if plot_df.empty:
            plot_items.append((outcome, None, None))
            continue
        order = shared_order
        max_len = max(max_len, len(order))
        plot_items.append((outcome, plot_df, order))
    return plot_items, max_len


def _render_panel(
    ax,
    outcome_label: str,
    plot_df: Optional[pd.DataFrame],
    order: Optional[list[str]],
    term_order_list: list[str],
    term_labels: dict[str, str],
    colors: dict[str, str],
    offsets: dict[str, float],
    xlabel: str = "Standardized β vs noncarrier (95% CI)",
    show_y_labels: bool = True,
) -> None:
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
        return

    y_base = np.arange(len(order))
    for term in term_order_list:
        term_df = plot_df[plot_df["term"] == term].set_index("Condition")
        coefs: list[float] = []
        ci_lower: list[float] = []
        ci_upper: list[float] = []
        for condition in order:
            if condition in term_df.index:
                row = term_df.loc[condition]
                coefs.append(row["coef"])
                ci_lower.append(row["ci_lower"])
                ci_upper.append(row["ci_upper"])
            else:
                coefs.append(np.nan)
                ci_lower.append(np.nan)
                ci_upper.append(np.nan)

        coef_arr = np.array(coefs, dtype=float)
        ci_lower_arr = np.array(ci_lower, dtype=float)
        ci_upper_arr = np.array(ci_upper, dtype=float)
        xerr = np.vstack([coef_arr - ci_lower_arr, ci_upper_arr - coef_arr])

        ax.errorbar(
            coef_arr,
            y_base + offsets[term],
            xerr=xerr,
            fmt="o",
            color=colors[term],
            ecolor=colors[term],
            elinewidth=1.5,
            capsize=0,
            label=term_labels.get(term, term),
        )

        if "q_value" in term_df.columns:
            for j, condition in enumerate(order):
                if condition in term_df.index:
                    row = term_df.loc[condition]
                    qval = row["q_value"] if "q_value" in row.index else np.nan
                    if pd.notna(qval) and qval < 0.05 and pd.notna(row["ci_upper"]):
                        ax.annotate(
                            '*',
                            xy=(row["ci_upper"], j + offsets[term]),
                            xytext=(2, 0),
                            textcoords='offset points',
                            color=colors[term],
                            va='center',
                            ha='left',
                        )

    ax.axvline(0, color="black", linestyle="--", linewidth=1)
    ax.set_yticks(y_base)
    if show_y_labels:
        ax.set_yticklabels(["Meta-analysis" if c == "ALL" else display_condition_name(c) for c in order])
    else:
        ax.tick_params(labelleft=False)
    ax.set_xlabel(xlabel)
    ax.set_title(outcome_label)
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    ax.legend(
        **compact_legend_kwargs(loc="upper right"),
    )


def plot_regression_terms_grid(
    results_df: pd.DataFrame,
    outcomes: list[str],
    outcome_labels: dict[str, str],
    output_path: Path,
    subset: str = "overall",
    term_order_list: list[str] = TERM_ORDER,
    term_labels: dict[str, str] = TERM_LABELS,
    colors: Optional[dict[str, str]] = None,
    offsets: Optional[dict[str, float]] = None,
    primary_sort_term: Optional[str] = None,
    xlabel: str = "Standardized β vs noncarrier (95% CI)",
) -> None:
    if colors is None:
        colors = {"P_LP": "#4E79A7", "VUS": "#F28E2B", "B_LB": "#59A14F"}
    if offsets is None:
        offsets = {"P_LP": 0.3, "VUS": 0.0, "B_LB": -0.3}
    if primary_sort_term is None:
        primary_sort_term = term_order_list[0]

    plot_items, max_len = _build_plot_items(
        results_df,
        outcomes,
        subset,
        term_order_list,
        primary_sort_term,
    )
    if not any(item[1] is not None for item in plot_items):
        return

    per_height = max(4.5, 0.45 * max_len) if max_len else 4.5
    ncols = 2
    nrows = (len(plot_items) + 1) // 2
    fig, axes_grid = plt.subplots(
        nrows,
        ncols,
        figsize=(14, per_height * nrows),
        sharex=False,
        sharey=True,
    )
    axes = axes_grid.flatten()
    if len(plot_items) == 1:
        axes = [axes[0]]

    for ax_idx, (ax, (outcome, plot_df, order)) in enumerate(zip(axes, plot_items)):
        outcome_label = outcome_labels.get(outcome, outcome)
        _render_panel(
            ax,
            outcome_label,
            plot_df,
            order,
            term_order_list,
            term_labels,
            colors,
            offsets,
            xlabel=xlabel,
            show_y_labels=(ax_idx % ncols == 0),
        )

    for j in range(len(plot_items), len(axes)):
        axes[j].axis("off")

    fig.tight_layout()
    save_figure(fig, output_path)
    plt.close(fig)


def main() -> None:
    REGRESSION_CSV.parent.mkdir(parents=True, exist_ok=True)
    REGRESSION_PLOT.parent.mkdir(parents=True, exist_ok=True)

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

    outcome_labels = {
        "prediction": "Predicted expressivity",
        "total_hpo_pct": "HPO phenotype burden",
        "total_util_pct": "Healthcare utilization burden",
        "overall_pct": "Composite burden",
    }
    plot_regression_terms_grid(
        combined_results,
        ["prediction", "overall_pct"],
        outcome_labels,
        REGRESSION_PLOT,
    )

    print(f"Wrote table to {REGRESSION_CSV}")
    print(f"Wrote plot to {REGRESSION_PLOT}")


if __name__ == "__main__":
    main()
