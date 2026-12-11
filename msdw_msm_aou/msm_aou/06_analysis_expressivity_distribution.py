"""Replacement Figure 6 analyses:
  Part A (06_expressivity_distribution): Non-circular all-carrier expressivity distributions
    ordered by literature-established clinical penetrance tier (High / Moderate / Low),
    comparing P/LP/pLOF, VUS, B/LB, and noncarriers without HPO-based filtering.
  Part B (06b_gene_consequence_expressivity): PTV (LOF) vs missense comparisons among
    P/LP/pLOF carriers and gene-level expressivity gradients across multi-gene diseases.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import mannwhitneyu

_REPO_ROOT = Path(__file__).resolve().parents[1]
if (_REPO_ROOT / "config.py").is_file() and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from config import (
    DISEASE_PENETRANCE_ORDER,
    DISEASE_PENETRANCE_TIER,
    parse_dataset_arg,
)
from utils import (
    add_fdr_columns,
    apply_display_names,
    classify_variant,
    condition_sort_key,
    fill_missing_cci,
    format_count_column,
    format_count_column_masked,
    format_estimate_ci_column,
    format_median_iqr,
    format_number_column,
    format_p_column,
    random_effects_meta_analysis,
    zscore_series,
)

OUTCOMES = ["prediction_pct", "overall_pct"]
GROUP_ORDER = [
    "P/LP/pLOF",
    "VUS",
    "B/LB",
    "Noncarriers",
]
MIN_GROUP = 10
MIN_CONSEQUENCE_N = 5
MIN_GENE_N = 5

CFG = parse_dataset_arg(sys.argv)
IS_AOU = CFG["name"] == "aou"
_fmt_count = format_count_column_masked if IS_AOU else format_count_column
ID = CFG["id_col"]

PARTICIPANT_CLASSIFICATION = CFG["carrier_status"]
PREDICTIONS_PATH = CFG["predictions"]
PHENOTYPES = CFG["phenotypes"]
INPUT_PATH = CFG["ml_input"]
DEMOG_PATH = CFG["demog"]
OUTPUT_CSV = CFG["out_06_csv"]
OUTPUT_STRATA_CSV = CFG["out_06b_strata_csv"]


def load_inputs() -> pd.DataFrame:
    carriers = pd.read_csv(
        PARTICIPANT_CLASSIFICATION,
        sep="\t",
        usecols=[ID, "DISEASE", "GENETIC_STATUS", "PATHOGENICITY_CLASS", "PLP_CONSEQUENCES", "PLP_GENES"],
    ).rename(
        columns={
            "DISEASE": "Condition",
            "GENETIC_STATUS": "genetic_status",
            "PATHOGENICITY_CLASS": "path_class",
        }
    )
    carriers["variant_category"] = classify_variant(
        carriers["path_class"],
        carriers["genetic_status"],
    )
    carriers["group"] = carriers["variant_category"].map({
        "P/LP": "P/LP/pLOF",
        "VUS": "VUS",
        "B/LB": "B/LB",
        "noncarrier": "Noncarriers",
    })

    predictions = pd.read_parquet(
        PREDICTIONS_PATH,
        columns=[ID, "Condition", "prediction", "prediction_pct"],
    )
    phenotypes = pd.read_parquet(
        PHENOTYPES,
        columns=[ID, "Condition", "overall_pct", "cci_comorbidity_only"],
    )
    cov = pd.read_parquet(
        INPUT_PATH,
        columns=[ID, "Condition", "age", "gender"],
    )
    demog = pd.read_parquet(
        DEMOG_PATH,
        columns=[ID, "years_followed"],
    ).drop_duplicates(subset=[ID])

    df = carriers.merge(predictions, on=[ID, "Condition"], how="left")
    df = df.merge(phenotypes, on=[ID, "Condition"], how="left")
    df = df.merge(cov, on=[ID, "Condition"], how="left")
    df = df.merge(demog, on=ID, how="left")
    df = fill_missing_cci(df)

    for col in ["prediction", "prediction_pct", "overall_pct", "age", "gender", "cci_comorbidity_only", "years_followed"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def _penetrance_sort_key(condition: str) -> tuple[int, str]:
    try:
        idx = DISEASE_PENETRANCE_ORDER.index(condition)
    except ValueError:
        idx = len(DISEASE_PENETRANCE_ORDER)
    return idx, condition


# ---------- Part A: All-carrier distributions ordered by penetrance tier ----------

def compute_distribution_stats(df: pd.DataFrame) -> pd.DataFrame:
    results = []
    for condition in sorted(df["Condition"].unique(), key=_penetrance_sort_key):
        cond_df = df[df["Condition"] == condition]
        tier = DISEASE_PENETRANCE_TIER.get(condition, "Other")
        for outcome in OUTCOMES:
            for group_label in GROUP_ORDER:
                vals = cond_df.loc[cond_df["group"] == group_label, outcome].dropna().values.astype(float)
                if len(vals) == 0:
                    continue
                results.append({
                    "Condition": condition,
                    "penetrance_tier": tier,
                    "outcome": outcome,
                    "group": group_label,
                    "n": len(vals),
                    "median": float(np.median(vals)),
                    "iqr_lower": float(np.percentile(vals, 25)),
                    "iqr_upper": float(np.percentile(vals, 75)),
                    "pct_10": float(np.percentile(vals, 10)),
                    "pct_90": float(np.percentile(vals, 90)),
                    "span_p10_p90": float(np.percentile(vals, 90) - np.percentile(vals, 10)),
                })
    return pd.DataFrame(results)


def compute_carrier_vs_noncarrier_mwu(df: pd.DataFrame) -> pd.DataFrame:
    """One-sided MWU: all P/LP/pLOF carriers > noncarriers (no circular HPO filtering)."""
    results = []
    for condition in sorted(df["Condition"].unique(), key=_penetrance_sort_key):
        cond_df = df[df["Condition"] == condition]
        for outcome in OUTCOMES:
            c_vals = cond_df.loc[cond_df["group"] == "P/LP/pLOF", outcome].dropna().values.astype(float)
            nc_vals = cond_df.loc[cond_df["group"] == "Noncarriers", outcome].dropna().values.astype(float)
            if len(c_vals) >= MIN_GROUP and len(nc_vals) >= MIN_GROUP:
                _, p = mannwhitneyu(c_vals, nc_vals, alternative="greater")
                results.append({
                    "Condition": condition,
                    "outcome": outcome,
                    "mwu_p_value": float(p),
                })
    mwu_df = pd.DataFrame(results)
    if not mwu_df.empty:
        mwu_df = add_fdr_columns(mwu_df, p_col="mwu_p_value", group_cols=["outcome"], q_col="mwu_p_adj")
    return mwu_df


# ---------- Part B: PTV vs missense & Gene-level expressivity ----------

def compute_consequence_and_gene_strata(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run (1) PTV/LOF vs missense adjusted regressions among P/LP/pLOF carriers and
    (2) gene-level carrier vs noncarrier regressions & medians for multi-gene diseases."""
    plp = df[df["group"] == "P/LP/pLOF"].copy()

    # 1. PTV (lof) vs missense within P/LP/pLOF carriers
    cons_rows = []
    for cond in sorted(plp["Condition"].unique(), key=condition_sort_key):
        sub = plp[
            (plp["Condition"] == cond)
            & (plp["PLP_CONSEQUENCES"].isin(["lof", "missense"]))
        ].copy()
        for outcome in ["prediction", "overall_pct"]:
            d = sub.dropna(subset=[outcome, "age", "gender", "cci_comorbidity_only", "years_followed"]).copy()
            n_lof = int((d["PLP_CONSEQUENCES"] == "lof").sum())
            n_mis = int((d["PLP_CONSEQUENCES"] == "missense").sum())
            if n_lof < MIN_CONSEQUENCE_N or n_mis < MIN_CONSEQUENCE_N:
                continue
            y = zscore_series(d[outcome], ddof=0)
            X = pd.concat([
                (d["PLP_CONSEQUENCES"] == "lof").astype(float).rename("is_lof"),
                zscore_series(d["age"], ddof=0).rename("age_z"),
                d[["gender"]],
                zscore_series(d["cci_comorbidity_only"], ddof=0).rename("cci_z"),
                zscore_series(d["years_followed"], ddof=0).rename("yrs_z"),
            ], axis=1).apply(pd.to_numeric, errors="coerce")
            valid = X.notna().all(axis=1) & y.notna()
            X, y = X.loc[valid], y.loc[valid]
            X = X.loc[:, X.nunique(dropna=False) > 1]
            if "is_lof" not in X.columns or len(y) < 10:
                continue
            model = sm.OLS(y, sm.add_constant(X, has_constant="add").astype(float)).fit()
            conf = model.conf_int().loc["is_lof"]
            cons_rows.append({
                "Analysis": "PTV vs missense",
                "Condition": cond,
                "Stratum": "PTV (LOF) vs missense",
                "outcome": outcome,
                "n": len(y),
                "n_group1": n_lof,
                "n_group2": n_mis,
                "coef": float(model.params["is_lof"]),
                "std_error": float(model.bse["is_lof"]),
                "ci_lower": float(conf[0]),
                "ci_upper": float(conf[1]),
                "p_value": float(model.pvalues["is_lof"]),
                "median_pct": np.nan,
                "iqr_lower": np.nan,
                "iqr_upper": np.nan,
            })

    cons_df = pd.DataFrame(cons_rows)
    if not cons_df.empty:
        pooled_list = []
        for outcome in ["prediction", "overall_pct"]:
            osub = cons_df[cons_df["outcome"] == outcome]
            if len(osub) >= 2:
                p_row = random_effects_meta_analysis(
                    osub, condition_label="ALL",
                    Analysis="PTV vs missense",
                    Stratum="PTV (LOF) vs missense",
                    outcome=outcome,
                )
                if not p_row.empty:
                    p_row["n_group1"] = int(osub["n_group1"].sum())
                    p_row["n_group2"] = int(osub["n_group2"].sum())
                    pooled_list.append(p_row)
        if pooled_list:
            cons_df = pd.concat([cons_df, *pooled_list], ignore_index=True)
        non_all = cons_df["Condition"] != "ALL"
        fdr = add_fdr_columns(cons_df[non_all], p_col="p_value", group_cols=["outcome"], q_col="q_value")
        cons_df["q_value"] = np.nan
        cons_df.loc[non_all, "q_value"] = fdr["q_value"].values

    # 2. Gene-level carrier vs noncarrier regressions & percentiles for multi-gene diseases
    gene_rows = []
    for cond in sorted(df["Condition"].unique(), key=condition_sort_key):
        cond_df = df[df["Condition"] == cond].copy()
        plp_c = cond_df[cond_df["group"] == "P/LP/pLOF"]
        # Single-gene carriers only for clean gene attribution
        single_gene = plp_c[plp_c["PLP_GENES"].notna() & ~plp_c["PLP_GENES"].astype(str).str.contains(r"\|", na=False)]
        gene_counts = single_gene["PLP_GENES"].value_counts()
        qual_genes = [g for g, cnt in gene_counts.items() if cnt >= MIN_GENE_N]
        if len(qual_genes) < 2:
            continue

        noncarriers = cond_df[cond_df["group"] == "Noncarriers"]
        for outcome, pct_col in [("prediction", "prediction_pct"), ("overall_pct", "overall_pct")]:
            for gene in qual_genes:
                g_sub = single_gene[single_gene["PLP_GENES"] == gene]
                g_vals = g_sub[pct_col].dropna().to_numpy(dtype=float)
                if len(g_vals) < MIN_GENE_N:
                    continue
                reg_df = pd.concat([
                    g_sub.assign(_is_gene=1.0),
                    noncarriers.assign(_is_gene=0.0),
                ], ignore_index=True)
                reg_df = reg_df.dropna(subset=[outcome, "age", "gender", "cci_comorbidity_only", "years_followed"])
                if (reg_df["_is_gene"] == 1.0).sum() < MIN_GENE_N or len(reg_df) < 30:
                    continue
                y = zscore_series(reg_df[outcome], ddof=0)
                X = pd.concat([
                    reg_df[["_is_gene"]],
                    zscore_series(reg_df["age"], ddof=0).rename("age_z"),
                    reg_df[["gender"]],
                    zscore_series(reg_df["cci_comorbidity_only"], ddof=0).rename("cci_z"),
                    zscore_series(reg_df["years_followed"], ddof=0).rename("yrs_z"),
                ], axis=1).apply(pd.to_numeric, errors="coerce")
                valid = X.notna().all(axis=1) & y.notna()
                X, y = X.loc[valid], y.loc[valid]
                X = X.loc[:, X.nunique(dropna=False) > 1]
                if "_is_gene" not in X.columns:
                    continue
                model = sm.OLS(y, sm.add_constant(X, has_constant="add").astype(float)).fit()
                conf = model.conf_int().loc["_is_gene"]
                gene_rows.append({
                    "Analysis": "Gene-level vs noncarrier",
                    "Condition": cond,
                    "Stratum": gene,
                    "outcome": outcome,
                    "n": len(y),
                    "n_group1": int((reg_df.loc[valid, "_is_gene"] == 1.0).sum()),
                    "n_group2": int((reg_df.loc[valid, "_is_gene"] == 0.0).sum()),
                    "coef": float(model.params["_is_gene"]),
                    "std_error": float(model.bse["_is_gene"]),
                    "ci_lower": float(conf[0]),
                    "ci_upper": float(conf[1]),
                    "p_value": float(model.pvalues["_is_gene"]),
                    "median_pct": float(np.median(g_vals)),
                    "iqr_lower": float(np.percentile(g_vals, 25)),
                    "iqr_upper": float(np.percentile(g_vals, 75)),
                })

    gene_df = pd.DataFrame(gene_rows)
    if not gene_df.empty:
        gene_df = add_fdr_columns(gene_df, p_col="p_value", group_cols=["outcome"], q_col="q_value")

    return cons_df, gene_df


def main() -> None:
    for p in [OUTPUT_CSV, OUTPUT_STRATA_CSV]:
        p.parent.mkdir(parents=True, exist_ok=True)

    print("Loading data...")
    df = load_inputs()
    print(f"Loaded {len(df):,} participant-condition rows across {df['Condition'].nunique()} diseases")

    # Part A: Penetrance-tier distributions (all P/LP/pLOF vs VUS vs B/LB vs noncarriers)
    stats_df = compute_distribution_stats(df)
    mwu_df = compute_carrier_vs_noncarrier_mwu(df)
    if not mwu_df.empty:
        stats_df = stats_df.merge(
            mwu_df[["Condition", "outcome", "mwu_p_value", "mwu_p_adj"]],
            on=["Condition", "outcome"],
            how="left",
        )
    else:
        stats_df["mwu_p_value"] = np.nan
        stats_df["mwu_p_adj"] = np.nan

    export_a = apply_display_names(stats_df, {"Condition": "condition", "outcome": "metric"})
    export_a["Median (IQR)"] = export_a.apply(
        lambda r: format_median_iqr(r["median"], r["iqr_lower"], r["iqr_upper"], decimals=3), axis=1
    )
    export_a["10th percentile"] = format_number_column(export_a["pct_10"], decimals=3)
    export_a["90th percentile"] = format_number_column(export_a["pct_90"], decimals=3)
    export_a["10th-90th span"] = format_number_column(export_a["span_p10_p90"], decimals=3)
    export_a["n"] = _fmt_count(export_a["n"])
    export_a["P value"] = format_p_column(export_a["mwu_p_value"])
    export_a["Bonferroni p value"] = format_p_column(export_a["mwu_p_adj"])
    export_a = export_a.rename(columns={
        "Condition": "Disease",
        "penetrance_tier": "Penetrance tier",
        "outcome": "Outcome",
        "group": "Group",
    })[
        [
            "Disease", "Penetrance tier", "Outcome", "Group", "n",
            "Median (IQR)", "10th percentile", "90th percentile", "10th-90th span",
            "P value", "Bonferroni p value",
        ]
    ]
    export_a.to_csv(OUTPUT_CSV, index=False)
    print(f"Wrote penetrance-tier distribution table to {OUTPUT_CSV}")

    # Part B: PTV vs missense + Gene-level expressivity
    cons_df, gene_df = compute_consequence_and_gene_strata(df)
    comb_b = pd.concat([x for x in [cons_df, gene_df] if not x.empty], ignore_index=True)
    if not comb_b.empty:
        exp_b = apply_display_names(comb_b, {"Condition": "condition", "outcome": "metric"})
        exp_b["Standardized β (95% CI)"] = format_estimate_ci_column(
            exp_b, "coef", "ci_lower", "ci_upper", decimals=2
        )
        exp_b["Median percentile (IQR)"] = exp_b.apply(
            lambda r: format_median_iqr(r["median_pct"], r["iqr_lower"], r["iqr_upper"], decimals=3)
            if pd.notna(r.get("median_pct")) else "",
            axis=1,
        )
        exp_b["n"] = _fmt_count(exp_b["n"])
        exp_b["Group 1 n"] = _fmt_count(exp_b["n_group1"])
        exp_b["Group 2 n"] = _fmt_count(exp_b["n_group2"])
        exp_b["P value"] = format_p_column(exp_b["p_value"])
        exp_b["Bonferroni p value"] = format_p_column(exp_b["q_value"])
        exp_b = exp_b.rename(columns={
            "Condition": "Disease",
            "outcome": "Outcome",
        })[
            [
                "Analysis", "Disease", "Stratum", "Outcome", "n", "Group 1 n", "Group 2 n",
                "Standardized β (95% CI)", "Median percentile (IQR)", "P value", "Bonferroni p value",
            ]
        ]
        exp_b.to_csv(OUTPUT_STRATA_CSV, index=False)
        print(f"Wrote gene & consequence table to {OUTPUT_STRATA_CSV}")


if __name__ == "__main__":
    main()
