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
from scipy.stats import kruskal

from config import MSDW_ESSENTIAL_COHORT_PATH
from utils import (
    add_fdr_columns,
    apply_display_names,
    apply_publication_style,
    compact_legend_kwargs,
    condition_sort_key,
    display_condition_name,
    forest_disease_order,
    format_count_column,
    format_estimate_ci_column,
    format_number_column,
    format_p_column,
    get_non_ml_covariates,
    iter_prediction_files,
    load_case_control_outcomes,
    parse_prediction_filename,
    random_effects_meta_analysis,
    report_plot_path,
    report_table_path,
    save_figure,
    zscore_series,
)

OUTPUT_CSV = report_table_path("06_socioeconomic_associations.csv")
OUTPUT_KW_CSV = report_table_path("06_socioeconomic_associations_kw.csv")
OUTPUT_FOREST_PLOT = report_plot_path("06_socioeconomic_associations_forest.png")

OUTCOMES = ["prediction", "overall_pct"]
OUTCOME_LABELS = {
    "prediction": "Predicted expressivity",
    "overall_pct": "Composite burden",
}

_RACE_NORMALIZE = {
    "white": "White",
    "black": "Black",
    "black or african american": "Black",
    "hispanic": "Hispanic",
    "asian": "Asian",
    "native american": "Native American",
}
RACE_REFERENCE = "White"
RACE_ORDER = ["Black", "Hispanic", "Asian", "Native American"]

TERM_ORDER = ["age_z", "sex", "Asian", "Black", "Hispanic", "Native American", "years_followed_z"]
TERM_DISPLAY = {
    "Black": "Black vs White",
    "Hispanic": "Hispanic vs White",
    "Asian": "Asian vs White",
    "Native American": "Native American vs White",
    "age_z": "Age (per SD)",
    "sex": "Female sex",
    "years_followed_z": "Years followed (per SD)",
}
TERM_COLORS = {
    "Black": "#E15759",
    "Hispanic": "#F28E2B",
    "Asian": "#76B7B2",
    "Native American": "#B07AA1",
    "age_z": "#4E79A7",
    "sex": "#59A14F",
    "years_followed_z": "#EDC948",
}

MIN_N = 30
MIN_RACE_N = 10

apply_publication_style()


def _normalize_race(race_series: pd.Series) -> pd.Series:
    return race_series.astype(str).str.strip().str.lower().map(_RACE_NORMALIZE)


def load_inputs() -> pd.DataFrame:
    prediction_files = iter_prediction_files()
    if not prediction_files:
        raise FileNotFoundError("No prediction files found.")

    demog = pd.read_parquet(
        MSDW_ESSENTIAL_COHORT_PATH,
        columns=["PERSON_ID", "age", "gender", "race", "years_followed"],
    ).drop_duplicates(subset=["PERSON_ID"])
    demog["race_norm"] = _normalize_race(demog["race"])
    demog["is_female"] = (
        demog["gender"].astype(str).str.strip().str.upper().isin({"F", "FEMALE"})
    ).astype(int)
    cci = get_non_ml_covariates()[["PERSON_ID", "cci_comorbidity_only"]]
    demog = demog.merge(cci, on="PERSON_ID", how="left")

    outcomes = load_case_control_outcomes()

    frames = []
    for filepath in prediction_files:
        disease_name, _ = parse_prediction_filename(filepath)
        preds = pd.read_csv(filepath, usecols=["PERSON_ID", "Predicted", "status"])
        cases = preds[preds["status"] == 1][["PERSON_ID", "Predicted"]].copy()
        cases = cases.rename(columns={"Predicted": "prediction"})
        if cases.empty:
            continue

        disease_outcomes = outcomes[
            (outcomes["Condition"] == disease_name) & (outcomes["status"] == 1)
        ][["PERSON_ID", "Condition", "overall_pct"]]

        merged = cases.merge(disease_outcomes, on="PERSON_ID", how="inner")
        merged = merged.merge(demog[["PERSON_ID", "age", "is_female", "race_norm", "cci_comorbidity_only", "years_followed"]], on="PERSON_ID", how="left")
        frames.append(merged)

    if not frames:
        return pd.DataFrame()

    df = pd.concat(frames, ignore_index=True)

    for col in ["prediction", "overall_pct", "age", "cci_comorbidity_only"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df[df["race_norm"].notna()].copy()


def _race_groups_for_condition(cond_df: pd.DataFrame, min_n: int = 1) -> list[str]:
    counts = cond_df["race_norm"].value_counts()
    groups = []
    for race in RACE_ORDER:
        n = counts.get(race, 0)
        if n < min_n:
            continue
        groups.append(race)
    return groups


def run_regression(df: pd.DataFrame) -> pd.DataFrame:
    """Per-condition OLS: outcome ~ race_dummies + age_z + is_female (White = reference).
    Returns one row per (condition, outcome, term) for all race, age, and sex terms."""
    results = []
    for condition in sorted(df["Condition"].unique(), key=condition_sort_key):
        cond_df = df[df["Condition"] == condition].copy()
        non_white = _race_groups_for_condition(cond_df, min_n=MIN_RACE_N)
        if RACE_REFERENCE not in cond_df["race_norm"].values or not non_white:
            continue

        valid_races = [RACE_REFERENCE] + non_white
        cond_df = cond_df[cond_df["race_norm"].isin(valid_races)].copy()
        cond_df["age_z"] = zscore_series(cond_df["age"])
        cond_df["cci_z"] = zscore_series(cond_df["cci_comorbidity_only"])
        cond_df["years_followed_z"] = zscore_series(cond_df["years_followed"])

        for outcome in OUTCOMES:
            valid = cond_df.dropna(subset=[outcome, "age_z", "is_female", "race_norm", "cci_z", "years_followed_z"])
            if len(valid) < MIN_N:
                continue

            race_dummies = pd.get_dummies(valid["race_norm"], prefix="race", drop_first=False, dtype=float)
            if f"race_{RACE_REFERENCE}" in race_dummies.columns:
                race_dummies = race_dummies.drop(columns=[f"race_{RACE_REFERENCE}"])

            X = pd.concat([race_dummies, valid[["age_z", "is_female", "cci_z", "years_followed_z"]].astype(float)], axis=1)
            X = sm.add_constant(X, has_constant="add")
            y = zscore_series(valid[outcome].astype(float))

            try:
                model = sm.OLS(y, X).fit()
            except (ValueError, np.linalg.LinAlgError):
                continue

            conf = model.conf_int()
            n = len(valid)

            for race in non_white:
                param = f"race_{race}"
                if param not in model.params.index:
                    continue
                results.append({
                    "Condition": condition, "outcome": outcome, "term": race, "n": n,
                    "coef": float(model.params[param]),
                    "std_error": float(model.bse[param]),
                    "p_value": float(model.pvalues[param]),
                    "ci_lower": float(conf.loc[param, 0]),
                    "ci_upper": float(conf.loc[param, 1]),
                })

            for param, term_key in [("age_z", "age_z"), ("is_female", "sex"), ("years_followed_z", "years_followed_z")]:
                if param not in model.params.index:
                    continue
                results.append({
                    "Condition": condition, "outcome": outcome, "term": term_key, "n": n,
                    "coef": float(model.params[param]),
                    "std_error": float(model.bse[param]),
                    "p_value": float(model.pvalues[param]),
                    "ci_lower": float(conf.loc[param, 0]),
                    "ci_upper": float(conf.loc[param, 1]),
                })

    return pd.DataFrame(results)


def run_pooled_regression(per_disease_df: pd.DataFrame) -> pd.DataFrame:
    if per_disease_df.empty:
        return pd.DataFrame()
    pooled = []
    for term in TERM_ORDER:
        for outcome in OUTCOMES:
            subset = per_disease_df[
                (per_disease_df["term"] == term) & (per_disease_df["outcome"] == outcome)
            ]
            if len(subset) < 2:
                continue
            result = random_effects_meta_analysis(subset, condition_label="ALL", term=term, outcome=outcome)
            if not result.empty:
                pooled.append(result)
    return pd.concat(pooled, ignore_index=True) if pooled else pd.DataFrame()


def compute_kw_tests(df: pd.DataFrame) -> pd.DataFrame:
    results = []
    for condition in sorted(df["Condition"].unique(), key=condition_sort_key):
        cond_df = df[df["Condition"] == condition]
        all_races = [RACE_REFERENCE] + _race_groups_for_condition(cond_df, min_n=MIN_RACE_N)
        for outcome in OUTCOMES:
            groups, labels = [], []
            for race in all_races:
                vals = cond_df.loc[cond_df["race_norm"] == race, outcome].dropna().values.astype(float)
                if len(vals) >= MIN_RACE_N:
                    groups.append(vals)
                    labels.append(race)
            if len(groups) >= 2:
                stat, p = kruskal(*groups)
                results.append({
                    "Condition": condition, "outcome": outcome,
                    "kw_statistic": float(stat), "kw_p_value": float(p),
                    "n_groups": len(groups), "groups": ", ".join(labels),
                    "n_total": sum(len(g) for g in groups),
                })
    return pd.DataFrame(results)


def plot_regression_forest(results_df: pd.DataFrame, output_path: Path) -> None:
    if results_df.empty:
        return

    terms_present = [t for t in TERM_ORDER if t in results_df["term"].values]
    if not terms_present:
        return

    order = forest_disease_order(results_df["Condition"].unique())
    y_pos = {cond: i for i, cond in enumerate(order)}

    n_cols = len(OUTCOMES)
    fig, axes = plt.subplots(
        1, n_cols,
        figsize=(7 * n_cols, max(4, 0.45 * len(order) + 2)),
        sharey=True,
    )
    if n_cols == 1:
        axes = [axes]

    # Descending so first term (age_z) gets +0.25 → top; matches legend order
    offsets = np.linspace(0.25, -0.25, len(terms_present))
    term_offsets = dict(zip(terms_present, offsets))

    for col_idx, outcome in enumerate(OUTCOMES):
        ax = axes[col_idx]
        outcome_df = results_df[results_df["outcome"] == outcome]
        if outcome_df.empty:
            ax.axis("off")
            continue

        for term in terms_present:
            term_df = outcome_df[outcome_df["term"] == term].set_index("Condition")
            coefs, lowers, uppers, ys = [], [], [], []
            for cond in order:
                if cond in term_df.index:
                    row = term_df.loc[cond]
                    coefs.append(row["coef"])
                    lowers.append(row["ci_lower"])
                    uppers.append(row["ci_upper"])
                    ys.append(y_pos[cond] + term_offsets[term])
            if not coefs:
                continue
            coef_arr = np.array(coefs, dtype=float)
            xerr = np.vstack([coef_arr - np.array(lowers), np.array(uppers) - coef_arr])
            ax.errorbar(
                coef_arr, ys,
                xerr=xerr, fmt="o",
                color=TERM_COLORS[term], ecolor=TERM_COLORS[term],
                elinewidth=1.3, capsize=0,
                label=TERM_DISPLAY[term], markersize=5,
            )

            if "q_value" in term_df.columns:
                for cond in order:
                    if cond in term_df.index:
                        row = term_df.loc[cond]
                        qval = row["q_value"] if "q_value" in row.index else np.nan
                        if pd.notna(qval) and qval < 0.05 and pd.notna(row["ci_upper"]):
                            ax.annotate(
                                '*',
                                xy=(row["ci_upper"], y_pos[cond] + term_offsets[term]),
                                xytext=(2, 0),
                                textcoords='offset points',
                                color=TERM_COLORS[term],
                                va='center',
                                ha='left',
                            )

        ax.axvline(0, color="black", linestyle="--", linewidth=1)
        ax.set_yticks(list(range(len(order))))
        if col_idx == 0:
            ax.set_yticklabels(
                ["Meta-analysis" if c == "ALL" else display_condition_name(c) for c in order],
            )
        else:
            ax.tick_params(labelleft=False)
        ax.set_xlabel("Standardized β (95% CI)")
        ax.set_title(OUTCOME_LABELS.get(outcome, outcome))
        ax.grid(axis="x", linestyle="--", alpha=0.3)
        ax.legend(
            **compact_legend_kwargs(loc="best"),
        )

    fig.tight_layout()
    save_figure(fig, output_path)
    plt.close(fig)


def main() -> None:
    print("Loading data (MSDW diagnosed cases)...")
    df = load_inputs()
    if df.empty:
        print("No data loaded.")
        return

    print(
        f"Loaded {len(df)} case-condition rows across "
        f"{df['Condition'].nunique()} diseases, {df['PERSON_ID'].nunique()} participants"
    )
    print("Race distribution:", df["race_norm"].value_counts().to_dict())

    print("Running per-condition regressions...")
    per_disease_df = run_regression(df)
    print(f"  {len(per_disease_df)} rows across {per_disease_df['Condition'].nunique() if not per_disease_df.empty else 0} conditions")

    print("Running pooled meta-analysis...")
    pooled_df = run_pooled_regression(per_disease_df)

    if per_disease_df.empty:
        print("No regression results generated.")
        return

    results_df = pd.concat(
        [r for r in [per_disease_df, pooled_df] if not r.empty],
        ignore_index=True,
    )
    results_df["_scope"] = np.where(results_df["Condition"] == "ALL", "pooled", "disease_specific")
    results_df = add_fdr_columns(
        results_df,
        p_col="p_value",
        group_cols=["term", "_scope"],
        q_col="q_value",
    )
    results_df.loc[results_df["Condition"] == "ALL", "q_value"] = np.nan

    export_df = apply_display_names(results_df, {"Condition": "condition", "outcome": "metric"})
    export_df["term"] = export_df["term"].map(TERM_DISPLAY).fillna(export_df["term"])
    export_df["Standardized β (95% CI)"] = format_estimate_ci_column(
        export_df, "coef", "ci_lower", "ci_upper", decimals=3,
    )
    export_df = export_df.drop(columns=["coef", "ci_lower", "ci_upper", "std_error", "_scope"], errors="ignore")
    if "n" in export_df.columns:
        export_df["n"] = format_count_column(export_df["n"])
    if "n_studies" in export_df.columns:
        _meta = export_df["Condition"] == "Meta-analysis"
        export_df.loc[_meta, "Condition"] = (
            "Meta-analysis (n=" + export_df.loc[_meta, "n_studies"].astype(int).astype(str) + ")"
        )
        export_df = export_df.drop(columns=["n_studies"])
    export_df["p_value"] = format_p_column(export_df["p_value"])
    export_df["q_value"] = format_p_column(export_df["q_value"])
    export_df = export_df.rename(columns={
        "Condition": "Disease", "outcome": "Outcome", "term": "Predictor",
        "p_value": "P value", "q_value": "Bonferroni p value",
    })
    cols = [
        "Disease", "Outcome", "Predictor", "n",
        "Standardized β (95% CI)", "P value", "Bonferroni p value",
    ]
    export_df[[c for c in cols if c in export_df.columns]].to_csv(OUTPUT_CSV, index=False)
    print(f"Wrote regression results to {OUTPUT_CSV}")

    print("Computing Kruskal-Wallis tests...")
    kw_df = compute_kw_tests(df)
    if not kw_df.empty:
        export_kw = apply_display_names(kw_df, {"Condition": "condition", "outcome": "metric"})
        export_kw["kw_statistic"] = format_number_column(export_kw["kw_statistic"], decimals=2)
        export_kw["kw_p_value"] = format_p_column(export_kw["kw_p_value"])
        export_kw["n_groups"] = format_count_column(export_kw["n_groups"])
        export_kw["n_total"] = format_count_column(export_kw["n_total"])
        export_kw = export_kw.rename(columns={
            "Condition": "Disease", "outcome": "Outcome",
            "kw_statistic": "KW statistic", "kw_p_value": "KW P value",
            "n_groups": "Number of groups", "groups": "Groups included", "n_total": "Total n",
        })
        export_kw.to_csv(OUTPUT_KW_CSV, index=False)
        print(f"Wrote Kruskal-Wallis results to {OUTPUT_KW_CSV}")

    print("Plotting forest plot...")
    plot_regression_forest(results_df, OUTPUT_FOREST_PLOT)
    print(f"Wrote forest plot to {OUTPUT_FOREST_PLOT}")


if __name__ == "__main__":
    main()
