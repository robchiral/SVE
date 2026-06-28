import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

_REPO_ROOT = Path(__file__).resolve().parents[1]
if (_REPO_ROOT / "config.py").is_file() and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from config import parse_dataset_arg
from utils import (
    add_fdr_columns,
    apply_publication_style,
    compact_legend_kwargs,
    condition_sort_key,
    display_condition_name,
    forest_disease_order,
    display_metric_name,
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

CFG = parse_dataset_arg(sys.argv)
IS_AOU = CFG["name"] == "aou"
_fmt_count = format_count_column_masked if IS_AOU else format_count_column
ID = CFG["id_col"]
DATASET_LABEL = CFG["display_name"]

CARRIER_STATUS = CFG["carrier_status"]
LONGITUDINAL_PATH = CFG["longitudinal_change"]
PREDICTIONS_PATH = CFG["predictions"]
PREDICTIONS_OLD_PATH = CFG["predictions_old"]
INPUT_PATH = CFG["ml_input"]
PHENOTYPES = CFG["phenotypes"]
DEMOG_PATH = CFG["demog"]
OUTPUT_CSV = CFG["out_09_csv"]
OUTPUT_PLOT = CFG["out_09_plot"]

MIN_N = 10
SUBSET_ORDER = ["plp_carrier", "noncarrier"]
SUBSET_LABELS = {
    "plp_carrier": "P/LP/pLOF carriers",
    "noncarrier": "Noncarriers",
}
SUBSET_COLORS = {
    "plp_carrier": mpl.rcParamsDefault["axes.prop_cycle"].by_key()["color"][0],
    "noncarrier": mpl.rcParamsDefault["axes.prop_cycle"].by_key()["color"][1],
}
SUBSET_OFFSETS = {
    "plp_carrier": 0.12,
    "noncarrier": -0.12,
}
HPO_ID_ONLY = {
    "brugada syndrome",
    "von willebrand disease",
    "hereditary nonpolyposis colon cancer",
}
NO_HPO = {
    "hereditary breast and ovarian cancer syndrome",
}
RAW_HPO_COLS = ["hpo_system", "hpo_id"]
RAW_UTIL_COL_CANDIDATES = [
    "nights_per_year",
    "inp_days_per_year",
    "visits_per_year",
    "rvu_per_year",
]
METRIC_PANEL_ORDER = ["ml_prediction", "overall_pct"]

apply_publication_style()


def load_genetic_subsets() -> pd.DataFrame:
    carriers = pd.read_csv(
        CARRIER_STATUS,
        sep="\t",
        usecols=[ID, "DISEASE", "GENETIC_STATUS", "PATHOGENICITY_CLASS"],
    ).rename(
        columns={
            "DISEASE": "Condition",
            "GENETIC_STATUS": "genetic_status",
            "PATHOGENICITY_CLASS": "path_class",
        }
    )
    carriers["genetic_status"] = carriers["genetic_status"].fillna("").str.lower()
    carriers["path_class"] = carriers["path_class"].fillna("").str.lower()
    carriers["subset"] = np.select(
        [
            (carriers["genetic_status"] == "affected") & (carriers["path_class"] == "plp"),
            (carriers["genetic_status"] == "noncarrier") & (carriers["path_class"] == "none"),
        ],
        ["plp_carrier", "noncarrier"],
        default=pd.NA,
    )
    return carriers.loc[
        carriers["subset"].notna(),
        [ID, "Condition", "subset"],
    ].drop_duplicates()


def load_predictions(path: Path, colname: str) -> pd.DataFrame:
    df = pd.read_parquet(path, columns=[ID, "Condition", "prediction"])
    return df.rename(columns={"prediction": colname})


def load_covariates() -> pd.DataFrame:
    covariates = pd.read_parquet(
        INPUT_PATH,
        columns=[ID, "Condition", "age", "gender"],
    )
    cci = pd.read_parquet(
        PHENOTYPES,
        columns=[ID, "Condition", "cci_comorbidity_only"],
    )
    demog_yf = pd.read_parquet(
        DEMOG_PATH,
        columns=[ID, "years_followed"],
    ).drop_duplicates(subset=[ID])

    covariates = covariates.merge(cci, on=[ID, "Condition"], how="left")
    covariates = covariates.merge(demog_yf, on=ID, how="left")
    covariates = fill_missing_cci(covariates)
    for col in ["age", "gender", "cci_comorbidity_only", "years_followed"]:
        covariates[col] = pd.to_numeric(covariates[col], errors="coerce")
    return covariates


def _pct_rank_by_condition(df: pd.DataFrame, col: str) -> pd.Series:
    return df[col].groupby(df["Condition"]).transform(
        lambda x: x.rank(pct=True, method="average")
    )


def add_eligible_reference_composite(df: pd.DataFrame) -> pd.DataFrame:
    raw_cols = [
        col
        for col in [*RAW_HPO_COLS, *RAW_UTIL_COL_CANDIDATES]
        if col in df.columns and f"{col}_old" in df.columns
    ]
    util_cols = [col for col in RAW_UTIL_COL_CANDIDATES if col in raw_cols]
    hpo_cols = [col for col in RAW_HPO_COLS if col in raw_cols]
    if not util_cols:
        raise ValueError("Cannot calculate composite burden without old/current utilization columns.")

    base = df.reset_index(drop=True).reset_index().rename(columns={"index": "_row_id"})
    current = base[["_row_id", "Condition", *raw_cols]].copy()
    current["timepoint"] = "current"

    old = base[["_row_id", "Condition", *[f"{col}_old" for col in raw_cols]]].copy()
    old = old.rename(columns={f"{col}_old": col for col in raw_cols})
    old["timepoint"] = "old"

    stacked = pd.concat([old, current], ignore_index=True)
    for col in raw_cols:
        stacked[col] = pd.to_numeric(stacked[col], errors="coerce")

    for col in util_cols:
        stacked[f"{col}_pct"] = _pct_rank_by_condition(stacked, col)
    util_mean = stacked[[f"{col}_pct" for col in util_cols]].mean(axis=1)
    stacked["total_util_pct"] = util_mean.groupby(stacked["Condition"]).transform(
        lambda x: x.rank(pct=True, method="average")
    )

    if hpo_cols:
        for col in hpo_cols:
            stacked[f"{col}_pct"] = _pct_rank_by_condition(stacked, col)
        hpo_pct_cols = [f"{col}_pct" for col in hpo_cols]
        hpo_mean = stacked[hpo_pct_cols].mean(axis=1)
        stacked["total_hpo_pct"] = hpo_mean.groupby(stacked["Condition"]).transform(
            lambda x: x.rank(pct=True, method="average")
        )
        if "hpo_id_pct" in stacked.columns:
            hpo_id_only_mask = stacked["Condition"].isin(HPO_ID_ONLY)
            stacked.loc[hpo_id_only_mask, "total_hpo_pct"] = stacked.loc[
                hpo_id_only_mask, "hpo_id_pct"
            ]
    else:
        stacked["total_hpo_pct"] = pd.NA

    no_hpo_mask = stacked["Condition"].isin(NO_HPO)
    hpo_pct_cols = [col for col in ["hpo_system_pct", "hpo_id_pct", "total_hpo_pct"] if col in stacked.columns]
    if hpo_pct_cols:
        stacked.loc[no_hpo_mask, hpo_pct_cols] = pd.NA

    overall = stacked[["total_hpo_pct", "total_util_pct"]].mean(axis=1)
    overall.loc[no_hpo_mask] = stacked.loc[no_hpo_mask, "total_util_pct"]
    stacked["_overall_raw"] = overall
    stacked["overall_pct"] = _pct_rank_by_condition(stacked, "_overall_raw")

    wide = stacked.pivot(index="_row_id", columns="timepoint", values="overall_pct")
    result = base.drop(columns=["_row_id"])
    result["overall_pct"] = wide["current"].to_numpy()
    result["overall_pct_old"] = wide["old"].to_numpy()
    print(
        "Calculated eligible-reference composite burden from raw columns: "
        + ", ".join(raw_cols)
    )
    return result


def build_merged_frame() -> tuple[pd.DataFrame, list[tuple[str, str]]]:
    genetic_subsets = load_genetic_subsets()
    counts = genetic_subsets.groupby("subset").size().reindex(SUBSET_ORDER).fillna(0).astype(int)
    print(
        "Genetic subset rows: "
        + ", ".join(f"{SUBSET_LABELS[k]}={counts.loc[k]:,}" for k in SUBSET_ORDER)
    )

    lc = pd.read_parquet(LONGITUDINAL_PATH)
    covariates = load_covariates()

    df = genetic_subsets.merge(lc, on=[ID, "Condition"], how="inner")
    df = df.merge(covariates, on=[ID, "Condition"], how="left")
    df = add_eligible_reference_composite(df)

    pred_curr = load_predictions(PREDICTIONS_PATH, "ml_prediction")
    pred_old = load_predictions(PREDICTIONS_OLD_PATH, "ml_prediction_old")
    df = df.merge(pred_curr, on=[ID, "Condition"], how="left")
    df = df.merge(pred_old, on=[ID, "Condition"], how="left")

    metric_pairs: list[tuple[str, str]] = [
        ("ml_prediction", "ml_prediction_old"),
        ("overall_pct", "overall_pct_old"),
    ]

    merged_counts = df.groupby("subset").size().reindex(SUBSET_ORDER).fillna(0).astype(int)
    print(
        "Merged rows with old/current raw-component data: "
        + ", ".join(f"{SUBSET_LABELS[k]}={merged_counts.loc[k]:,}" for k in SUBSET_ORDER)
    )
    print(f"Metric pairs detected: {[p[0] for p in metric_pairs]}")

    return df, metric_pairs


def summarize_disease_metric(df_sub: pd.DataFrame, curr_col: str, old_col: str) -> dict | None:
    pair = df_sub[[curr_col, old_col]].apply(pd.to_numeric, errors="coerce").dropna()
    n = len(pair)
    if n < MIN_N:
        return None
    delta = pair[curr_col] - pair[old_col]
    mean_old = float(pair[old_col].mean())
    mean_new = float(pair[curr_col].mean())
    mean_delta = float(delta.mean())
    sd_delta = float(delta.std(ddof=1)) if n > 1 else float("nan")
    median_delta = float(delta.median())

    se = sd_delta / np.sqrt(n) if n > 1 else float("nan")
    if n > 1 and np.isfinite(se) and se > 0:
        t_crit = stats.t.ppf(0.975, df=n - 1)
        ci_lower = mean_delta - t_crit * se
        ci_upper = mean_delta + t_crit * se
    else:
        ci_lower = float("nan")
        ci_upper = float("nan")

    # Wilcoxon signed-rank on non-zero deltas
    nonzero = delta[delta != 0]
    if len(nonzero) >= MIN_N:
        try:
            _, p_value = stats.wilcoxon(nonzero, zero_method="wilcox", correction=False)
        except ValueError:
            p_value = float("nan")
    else:
        p_value = float("nan")

    if mean_old != 0 and np.isfinite(mean_old):
        relative_change_pct = mean_delta / mean_old * 100.0
    else:
        relative_change_pct = float("nan")

    return {
        "n": n,
        "mean_old": mean_old,
        "mean_new": mean_new,
        "mean_delta": mean_delta,
        "sd_delta": sd_delta,
        "median_delta": median_delta,
        "relative_change_pct": relative_change_pct,
        "std_error": se,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "p_value": p_value,
    }


def adjusted_disease_metric(df_sub: pd.DataFrame, curr_col: str, old_col: str) -> dict[str, dict]:
    required = [
        curr_col,
        old_col,
        "subset",
        "age",
        "gender",
        "cci_comorbidity_only",
        "years_followed",
    ]
    d = df_sub[required].copy()
    d[curr_col] = pd.to_numeric(d[curr_col], errors="coerce")
    d[old_col] = pd.to_numeric(d[old_col], errors="coerce")
    d["delta"] = d[curr_col] - d[old_col]
    for col in ["age", "gender", "cci_comorbidity_only", "years_followed"]:
        d[col] = pd.to_numeric(d[col], errors="coerce")
    d = d.dropna(subset=["delta", "subset", "age", "gender", "cci_comorbidity_only", "years_followed"])
    d = d[d["subset"].isin(SUBSET_ORDER)].copy()

    counts = d["subset"].value_counts().reindex(SUBSET_ORDER).fillna(0)
    if any(counts.loc[subset] < MIN_N for subset in SUBSET_ORDER):
        return {}

    subset_is_carrier = (d["subset"] == "plp_carrier").astype(float).rename("subset_plp_carrier")
    covariate_cols = []
    covariates = []
    for col in ["age", "cci_comorbidity_only", "years_followed"]:
        z = zscore_series(d[col], ddof=0).rename(f"{col}_z")
        if z.notna().any():
            covariate_cols.append(z.name)
            covariates.append(z)

    gender_centered = (d["gender"] - d["gender"].mean()).astype(float).rename("gender_centered")
    if gender_centered.nunique(dropna=True) > 1:
        covariate_cols.append("gender_centered")
        covariates.append(gender_centered)

    X_parts = [subset_is_carrier, *covariates]
    X = pd.concat(X_parts, axis=1).apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(d["delta"], errors="coerce")
    valid = X.notna().all(axis=1) & y.notna()
    X = X.loc[valid]
    y = y.loc[valid]
    d = d.loc[valid]
    counts = d["subset"].value_counts().reindex(SUBSET_ORDER).fillna(0)
    if len(y) < MIN_N or any(counts.loc[subset] < MIN_N for subset in SUBSET_ORDER):
        return {}

    X = X.loc[:, X.nunique(dropna=False) > 1]
    if "subset_plp_carrier" not in X.columns:
        return {}
    X = sm.add_constant(X, has_constant="add").astype(float)
    model = sm.OLS(y, X).fit()
    if not np.isfinite(model.params).all() or not np.isfinite(model.bse).all():
        return {}

    cov = model.cov_params()
    df_resid = model.df_resid
    t_crit = stats.t.ppf(0.975, df=df_resid) if df_resid > 0 else float("nan")

    rows: dict[str, dict] = {}
    for subset_name in SUBSET_ORDER:
        contrast = pd.Series(0.0, index=model.params.index)
        contrast.loc["const"] = 1.0
        if subset_name == "plp_carrier":
            contrast.loc["subset_plp_carrier"] = 1.0
        estimate = float(np.dot(contrast.to_numpy(), model.params.to_numpy()))
        variance = float(np.dot(contrast.to_numpy(), np.dot(cov.to_numpy(), contrast.to_numpy())))
        se = float(np.sqrt(variance)) if variance >= 0 else float("nan")
        if np.isfinite(se) and se > 0 and df_resid > 0:
            ci_lower = estimate - t_crit * se
            ci_upper = estimate + t_crit * se
            p_value = float(2 * stats.t.sf(abs(estimate / se), df=df_resid))
        else:
            ci_lower = float("nan")
            ci_upper = float("nan")
            p_value = float("nan")
        rows[subset_name] = {
            "adjusted_mean_delta": estimate,
            "adjusted_std_error": se,
            "adjusted_ci_lower": ci_lower,
            "adjusted_ci_upper": ci_upper,
            "adjusted_p_value": p_value,
        }
    return rows


def pooled_summary(per_disease: pd.DataFrame) -> dict | None:
    valid = per_disease.dropna(subset=["mean_delta", "std_error"])
    valid = valid[valid["std_error"] > 0]
    if valid.empty:
        return None

    pooled_df = random_effects_meta_analysis(
        valid,
        effect_col="mean_delta",
        se_col="std_error",
    )
    if pooled_df.empty:
        return None
    pooled = pooled_df.iloc[0]

    # Pooled relative change uses the same REML random-effects variance as the mean-delta meta-analysis.
    rel_valid = valid.dropna(subset=["relative_change_pct"])
    rel_valid = rel_valid[rel_valid["std_error"] > 0]
    if rel_valid.empty:
        pooled_relative = float("nan")
    else:
        rel_weights = 1.0 / (rel_valid["std_error"].values ** 2 + float(pooled["tau2"]))
        pooled_relative = float(
            np.sum(rel_weights * rel_valid["relative_change_pct"].values) / np.sum(rel_weights)
        )

    return {
        "n": int(valid["n"].sum()),
        "mean_old": float(np.nan),
        "mean_new": float(np.nan),
        "mean_delta": float(pooled["mean_delta"]),
        "sd_delta": float("nan"),
        "median_delta": float("nan"),
        "relative_change_pct": pooled_relative,
        "std_error": float(pooled["std_error"]),
        "ci_lower": float(pooled["ci_lower"]),
        "ci_upper": float(pooled["ci_upper"]),
        "p_value": float(pooled["p_value"]),
        "n_studies": int(pooled["n_studies"]),
        "tau2": float(pooled["tau2"]),
        "i2": float(pooled["i2"]),
        "q_stat": float(pooled["q_stat"]),
        "hk_scale": float(pooled["hk_scale"]),
    }


def pooled_adjusted_summary(per_disease: pd.DataFrame) -> dict | None:
    required = {"adjusted_mean_delta", "adjusted_std_error"}
    if not required.issubset(per_disease.columns):
        return None
    valid = per_disease.dropna(subset=["adjusted_mean_delta", "adjusted_std_error"])
    valid = valid[valid["adjusted_std_error"] > 0]
    if valid.empty:
        return None

    pooled_df = random_effects_meta_analysis(
        valid,
        effect_col="adjusted_mean_delta",
        se_col="adjusted_std_error",
        output_effect_col="adjusted_mean_delta",
    )
    if pooled_df.empty:
        return None
    pooled = pooled_df.iloc[0]
    return {
        "adjusted_mean_delta": float(pooled["adjusted_mean_delta"]),
        "adjusted_std_error": float(pooled["std_error"]),
        "adjusted_ci_lower": float(pooled["ci_lower"]),
        "adjusted_ci_upper": float(pooled["ci_upper"]),
        "adjusted_p_value": float(pooled["p_value"]),
        "adjusted_n_studies": int(pooled["n_studies"]),
        "adjusted_tau2": float(pooled["tau2"]),
        "adjusted_i2": float(pooled["i2"]),
        "adjusted_q_stat": float(pooled["q_stat"]),
        "adjusted_hk_scale": float(pooled["hk_scale"]),
    }


def compute_results(df: pd.DataFrame, metric_pairs: list[tuple[str, str]]) -> pd.DataFrame:
    rows: list[dict] = []
    for curr_col, old_col in metric_pairs:
        per_disease_by_subset: dict[str, list[dict]] = {subset: [] for subset in SUBSET_ORDER}
        for condition, condition_df in df.groupby("Condition", dropna=False, sort=False):
            adjusted_rows = adjusted_disease_metric(condition_df, curr_col, old_col)
            condition_rows: list[dict] = []
            for subset_name in SUBSET_ORDER:
                sub = condition_df[condition_df["subset"] == subset_name]
                stats_row = summarize_disease_metric(sub, curr_col, old_col)
                if stats_row is None:
                    continue
                stats_row.update(
                    {
                        "Condition": condition,
                        "Metric": curr_col,
                        "subset": subset_name,
                    }
                )
                stats_row.update(adjusted_rows.get(subset_name, {}))
                condition_rows.append(stats_row)

            if not any(row["subset"] == "plp_carrier" for row in condition_rows):
                continue
            for stats_row in condition_rows:
                per_disease_by_subset[stats_row["subset"]].append(stats_row)
                rows.append(stats_row)

        for subset_name, per_disease in per_disease_by_subset.items():
            per_disease_df = pd.DataFrame(per_disease)
            pooled = pooled_summary(per_disease_df)
            if pooled is None:
                continue
            adjusted_pooled = pooled_adjusted_summary(per_disease_df)
            pooled.update(
                {
                    "Condition": "ALL",
                    "Metric": curr_col,
                    "subset": subset_name,
                }
            )
            if adjusted_pooled is not None:
                pooled.update(adjusted_pooled)
            rows.append(pooled)

    if not rows:
        return pd.DataFrame()

    results = pd.DataFrame(rows)
    # FDR per metric across diseases (exclude pooled rows from FDR)
    per_disease_mask = results["Condition"] != "ALL"
    subset = results[per_disease_mask].copy()
    subset = add_fdr_columns(
        subset,
        p_col="p_value",
        group_cols=["Metric", "subset"],
        q_col="q_value",
    )
    results.loc[per_disease_mask, "q_value"] = subset["q_value"].values
    subset = add_fdr_columns(
        subset,
        p_col="adjusted_p_value",
        group_cols=["Metric", "subset"],
        q_col="adjusted_q_value",
    )
    results.loc[per_disease_mask, "adjusted_q_value"] = subset["adjusted_q_value"].values
    results.loc[~per_disease_mask, "q_value"] = float("nan")
    results.loc[~per_disease_mask, "adjusted_q_value"] = float("nan")
    return results


def write_table(results: pd.DataFrame, output_path: Path) -> None:
    out = results.copy()

    metric_order = {name: i for i, name in enumerate(METRIC_PANEL_ORDER)}
    subset_order = {name: i for i, name in enumerate(SUBSET_ORDER)}
    out["_metric_order"] = out["Metric"].map(lambda m: metric_order.get(m, len(metric_order)))
    out["_subset_order"] = out["subset"].map(lambda s: subset_order.get(s, len(subset_order)))
    out["_condition_order"] = out["Condition"].map(
        lambda c: (-1, "") if c == "ALL" else condition_sort_key(c)
    )
    out = out.sort_values(["_metric_order", "_condition_order", "_subset_order"], kind="stable")
    out = out.drop(columns=["_metric_order", "_condition_order", "_subset_order"])

    out["Disease"] = out["Condition"].map(
        lambda c: "Meta-analysis" if c == "ALL" else display_condition_name(c)
    )
    out["Metric_Display"] = out["Metric"].map(display_metric_name)
    out["Subset_Display"] = out["subset"].map(SUBSET_LABELS)

    ordered = out.reindex(
        columns=[
            "Disease",
            "Metric_Display",
            "Subset_Display",
            "n",
            "mean_old",
            "mean_new",
            "mean_delta",
            "ci_lower",
            "ci_upper",
            "adjusted_mean_delta",
            "adjusted_ci_lower",
            "adjusted_ci_upper",
            "p_value",
            "q_value",
            "adjusted_p_value",
            "adjusted_q_value",
        ]
    )
    ordered["Mean change (95% CI)"] = format_estimate_ci_column(
        ordered, "mean_delta", "ci_lower", "ci_upper", decimals=3,
    )
    ordered["Adjusted mean change (95% CI)"] = format_estimate_ci_column(
        ordered, "adjusted_mean_delta", "adjusted_ci_lower", "adjusted_ci_upper", decimals=3,
    )
    ordered = ordered.drop(
        columns=[
            "mean_delta",
            "ci_lower",
            "ci_upper",
            "adjusted_mean_delta",
            "adjusted_ci_lower",
            "adjusted_ci_upper",
        ]
    )
    ordered["mean_old"] = format_number_column(ordered["mean_old"], decimals=3)
    ordered["mean_new"] = format_number_column(ordered["mean_new"], decimals=3)
    ordered["p_value"] = format_p_column(ordered["p_value"])
    ordered["q_value"] = format_p_column(ordered["q_value"])
    ordered["adjusted_p_value"] = format_p_column(ordered["adjusted_p_value"])
    ordered["adjusted_q_value"] = format_p_column(ordered["adjusted_q_value"])
    ordered["n"] = _fmt_count(ordered["n"])
    ordered = ordered.rename(
        columns={
            "Metric_Display": "Metric",
            "Subset_Display": "Subset",
            "n": "n",
            "mean_old": "Mean (old)",
            "mean_new": "Mean (current)",
            "p_value": "P value",
            "q_value": "Bonferroni p value",
            "adjusted_p_value": "Adjusted P value",
            "adjusted_q_value": "Adjusted Bonferroni p value",
        }
    )
    column_order = [
        "Disease", "Metric", "Subset", "n",
        "Mean (old)", "Mean (current)", "Mean change (95% CI)",
        "Adjusted mean change (95% CI)",
        "P value", "Bonferroni p value",
        "Adjusted P value", "Adjusted Bonferroni p value",
    ]
    ordered_cols = [c for c in column_order if c in ordered.columns]
    other_cols = [c for c in ordered.columns if c not in ordered_cols]
    ordered = ordered[ordered_cols + other_cols]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ordered.to_csv(output_path, index=False)
    print(f"Wrote table to {output_path}")


def plot_results(results: pd.DataFrame, metric_pairs: list[tuple[str, str]], output_path: Path) -> None:
    panels = [curr for curr, _ in metric_pairs if curr in results["Metric"].unique()]
    if not panels:
        print("No panels to plot.")
        return

    # Build per-panel ordered disease lists: sorted by per-disease mean_delta desc, meta-analysis on top.
    panel_specs: list[tuple[str, pd.DataFrame, list[str]]] = []
    max_rows = 0
    for metric in panels:
        sub = results[results["Metric"] == metric].copy()
        order = forest_disease_order(sub["Condition"].unique())
        panel_specs.append((metric, sub, order))
        max_rows = max(max_rows, len(order))

    # Build a unified disease order across all panels so y-axis can be shared.
    all_conditions: set = set()
    for _, sub, _ in panel_specs:
        all_conditions.update(sub["Condition"].unique())
    global_order = forest_disease_order(all_conditions)
    global_y_pos = np.arange(len(global_order))
    global_y_labels = [
        "Meta-analysis" if c == "ALL" else display_condition_name(c)
        for c in global_order
    ]

    n_panels = len(panel_specs)
    ncols = min(3, n_panels)
    nrows = (n_panels + ncols - 1) // ncols
    fig_height = max(3.5, 0.38 * len(global_order)) * nrows
    fig_width = max(7.0, 6.0 * ncols)
    fig, axes_grid = plt.subplots(nrows, ncols, figsize=(fig_width, fig_height), sharex=False, sharey=True)
    axes = np.atleast_1d(axes_grid).flatten()

    for ax, (metric, sub, _) in zip(axes, panel_specs):
        labeled_subsets: set[str] = set()
        for subset_name in SUBSET_ORDER:
            subset_df = sub[sub["subset"] == subset_name].set_index("Condition")
            for i, condition in enumerate(global_order):
                if condition not in subset_df.index:
                    continue
                row = subset_df.loc[condition]
                coef = row.get("adjusted_mean_delta", np.nan)
                low = row.get("adjusted_ci_lower", np.nan)
                high = row.get("adjusted_ci_upper", np.nan)
                if not np.isfinite(coef):
                    coef = row["mean_delta"]
                    low = row["ci_lower"]
                    high = row["ci_upper"]
                xerr = [[coef - low], [high - coef]] if np.isfinite(low) and np.isfinite(high) else None
                y_pos = i + SUBSET_OFFSETS[subset_name]
                ax.errorbar(
                    coef,
                    y_pos,
                    xerr=xerr,
                    fmt="o",
                    color=SUBSET_COLORS[subset_name],
                    ecolor=SUBSET_COLORS[subset_name],
                    elinewidth=1.3,
                    capsize=0,
                    label=SUBSET_LABELS[subset_name] if subset_name not in labeled_subsets else None,
                )
                labeled_subsets.add(subset_name)
                qval = row.get("adjusted_q_value", np.nan)
                if pd.notna(qval) and qval < 0.05 and np.isfinite(high):
                    ax.annotate(
                        '*',
                        xy=(high, y_pos),
                        xytext=(2, 0),
                        textcoords='offset points',
                        color=SUBSET_COLORS[subset_name],
                        va='center',
                        ha='left',
                        fontsize=11,
                    )

        ax.axvline(0, color="black", linestyle="--", linewidth=0.8)
        ax.set_yticks(global_y_pos)
        ax.set_yticklabels(global_y_labels)
        label = display_metric_name(metric)
        ax.set_xlabel("Adjusted mean change (95% CI)")
        ax.set_title(label)
        ax.grid(axis="x", linestyle="--", alpha=0.3)
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(handles, labels, **compact_legend_kwargs(loc="best"))

    for j in range(n_panels, len(axes)):
        axes[j].axis("off")

    fig.tight_layout()
    save_figure(fig, output_path)
    plt.close(fig)
    print(f"Wrote plot to {output_path}")


def main() -> None:
    df, metric_pairs = build_merged_frame()
    if not metric_pairs:
        print("No metric pairs found in longitudinal frame; aborting.")
        return

    results = compute_results(df, metric_pairs)
    if results.empty:
        print("No results generated.")
        return

    write_table(results, OUTPUT_CSV)
    plot_results(results, metric_pairs, OUTPUT_PLOT)


if __name__ == "__main__":
    main()
