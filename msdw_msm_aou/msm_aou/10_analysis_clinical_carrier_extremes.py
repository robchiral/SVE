import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import mannwhitneyu

_REPO_ROOT = Path(__file__).resolve().parents[1]
if (_REPO_ROOT / "config.py").is_file() and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from config import parse_dataset_arg
from utils import (
    add_fdr_columns,
    condition_sort_key,
    display_condition_name,
    format_count_column,
    format_count_column_masked,
    format_number,
    format_p_value,
)

CFG = parse_dataset_arg(sys.argv)
IS_AOU = CFG["name"] == "aou"
DATASET_LABEL = CFG["display_name"]
ID = CFG["id_col"]

CARRIER_STATUS = CFG["carrier_status"]
PREDICTIONS_PATH = CFG["predictions"]
PHENOTYPES_PATH = CFG["phenotypes"]
DEMOG_PATH = CFG["demog"]
OUTPUT_CSV = CFG["out_10_csv"]

MIN_STRATUM_N = 10
MIN_TEST_N = MIN_STRATUM_N
_fmt_count = format_count_column_masked if IS_AOU else format_count_column

STRATUM_ORDER = ["Low predicted expressivity", "High predicted expressivity"]

CONTINUOUS_METRICS = [
    ("prediction_pct", "Predicted expressivity percentile", "Predicted expressivity", False),
    ("age", "Age", "Demographics", False),
    ("years_followed", "Years followed", "Demographics", False),
    ("hpo_system", "HPO phenotype breadth", "Clinical burden", True),
    ("hpo_id", "HPO phenotype depth", "Clinical burden", True),
    ("inp_days_per_year", "Annual inpatient days", "Clinical burden", True),
    ("nights_per_year", "Annual inpatient nights", "Clinical burden", True),
    ("visits_per_year", "Annual visits", "Clinical burden", True),
    ("rvu_per_year", "Annual RVU", "Clinical burden", True),
    ("overall_pct", "Composite burden", "Clinical burden", True),
]

BINARY_METRICS = [
    ("is_female", "Female", "Demographics", False),
]


def parquet_columns(path: Path) -> set[str]:
    return set(pq.read_schema(path).names)


def load_inputs() -> pd.DataFrame:
    carriers = pd.read_csv(
        CARRIER_STATUS,
        sep="\t",
        usecols=[ID, "DISEASE", "PATHOGENICITY_CLASS"],
    ).rename(
        columns={
            "DISEASE": "Condition",
            "PATHOGENICITY_CLASS": "path_class",
        }
    )
    carriers["path_class"] = carriers["path_class"].fillna("").str.lower()
    carriers = carriers[carriers["path_class"] == "plp"][[ID, "Condition"]].drop_duplicates()

    predictions = pd.read_parquet(
        PREDICTIONS_PATH,
        columns=[ID, "Condition", "prediction_pct"],
    )

    phenotype_cols = parquet_columns(PHENOTYPES_PATH)
    phenotype_keep = [
        col for col in [
            ID,
            "Condition",
            "hpo_system",
            "hpo_id",
            "inp_days_per_year",
            "nights_per_year",
            "visits_per_year",
            "rvu_per_year",
            "overall_pct",
        ]
        if col in phenotype_cols
    ]
    phenotypes = pd.read_parquet(PHENOTYPES_PATH, columns=phenotype_keep)

    demog_cols = parquet_columns(DEMOG_PATH)
    demog_keep = [col for col in [ID, "age", "gender", "years_followed"] if col in demog_cols]
    demog = pd.read_parquet(DEMOG_PATH, columns=demog_keep).drop_duplicates(subset=[ID]).copy()
    if "gender" in demog.columns:
        demog["is_female"] = (
            demog["gender"].astype(str).str.strip().str.upper().isin({"F", "FEMALE"})
        )
        demog = demog.drop(columns=["gender"])

    df = carriers.merge(predictions, on=[ID, "Condition"], how="inner")
    df = df.merge(phenotypes, on=[ID, "Condition"], how="left")
    df = df.merge(demog, on=ID, how="left")

    numeric_cols = [
        "prediction_pct",
        "age",
        "years_followed",
        "hpo_system",
        "hpo_id",
        "inp_days_per_year",
        "nights_per_year",
        "visits_per_year",
        "rvu_per_year",
        "overall_pct",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def assign_extreme_strata(df: pd.DataFrame) -> pd.DataFrame:
    out = df[df["prediction_pct"].notna()].copy()
    out["stratum"] = pd.Series(pd.NA, index=out.index, dtype="object")
    skipped = []

    for condition, idx in out.groupby("Condition").groups.items():
        scores = out.loc[idx, "prediction_pct"].dropna()
        if scores.empty:
            skipped.append((condition, 0, 0))
            continue
        q1 = scores.quantile(0.25)
        q3 = scores.quantile(0.75)
        if not np.isfinite(q1) or not np.isfinite(q3) or q1 >= q3:
            skipped.append((condition, 0, 0))
            continue
        low_mask = out.loc[idx, "prediction_pct"] <= q1
        high_mask = out.loc[idx, "prediction_pct"] >= q3
        if int(low_mask.sum()) < MIN_STRATUM_N or int(high_mask.sum()) < MIN_STRATUM_N:
            skipped.append((condition, int(low_mask.sum()), int(high_mask.sum())))
            continue
        out.loc[out.loc[idx].index[low_mask], "stratum"] = "Low predicted expressivity"
        out.loc[out.loc[idx].index[high_mask], "stratum"] = "High predicted expressivity"

    out = out[out["stratum"].isin(STRATUM_ORDER)].copy()
    out["stratum"] = pd.Categorical(out["stratum"], categories=STRATUM_ORDER, ordered=True)
    out.attrs["skipped_extreme_strata"] = skipped
    return out


def _continuous_summary(values: pd.Series) -> dict:
    vals = pd.to_numeric(values, errors="coerce").dropna()
    if vals.empty:
        return {"n": 0, "value": np.nan, "q1": np.nan, "q3": np.nan}
    return {
        "n": len(vals),
        "value": float(vals.median()),
        "q1": float(vals.quantile(0.25)),
        "q3": float(vals.quantile(0.75)),
    }


def _binary_summary(values: pd.Series) -> dict:
    vals = values.dropna().astype(bool)
    n = len(vals)
    count = int(vals.sum()) if n else 0
    return {
        "n": n,
        "count": count,
        "value": float(count / n) if n else np.nan,
    }


def _continuous_p_value(low: pd.Series, high: pd.Series) -> float:
    low_vals = pd.to_numeric(low, errors="coerce").dropna().values.astype(float)
    high_vals = pd.to_numeric(high, errors="coerce").dropna().values.astype(float)
    if len(low_vals) < MIN_TEST_N or len(high_vals) < MIN_TEST_N:
        return np.nan
    if np.nanmax(low_vals) == np.nanmin(low_vals) and np.nanmax(high_vals) == np.nanmin(high_vals):
        return np.nan
    try:
        _, p_value = mannwhitneyu(high_vals, low_vals, alternative="greater")
    except ValueError:
        return np.nan
    return float(p_value)


def _binary_p_value(low: pd.Series, high: pd.Series) -> float:
    return np.nan


def compute_summary_rows(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    available_continuous = [spec for spec in CONTINUOUS_METRICS if spec[0] in df.columns]
    available_binary = [spec for spec in BINARY_METRICS if spec[0] in df.columns]

    for condition in sorted(df["Condition"].unique(), key=condition_sort_key):
        cond_df = df[df["Condition"] == condition].copy()
        low_df = cond_df[cond_df["stratum"] == "Low predicted expressivity"]
        high_df = cond_df[cond_df["stratum"] == "High predicted expressivity"]
        if low_df.empty or high_df.empty:
            continue

        for metric, label, domain, test_metric in available_continuous:
            low = _continuous_summary(low_df[metric])
            high = _continuous_summary(high_df[metric])
            p_value = _continuous_p_value(low_df[metric], high_df[metric]) if test_metric else np.nan
            rows.append({
                "Condition": condition,
                "domain": domain,
                "metric": metric,
                "metric_label": label,
                "metric_type": "continuous",
                "test": test_metric,
                "low_n": low["n"],
                "high_n": high["n"],
                "low_value": low["value"],
                "low_q1": low["q1"],
                "low_q3": low["q3"],
                "high_value": high["value"],
                "high_q1": high["q1"],
                "high_q3": high["q3"],
                "difference": high["value"] - low["value"],
                "p_value": p_value,
            })

        for metric, label, domain, test_metric in available_binary:
            low = _binary_summary(low_df[metric])
            high = _binary_summary(high_df[metric])
            p_value = _binary_p_value(low_df[metric], high_df[metric]) if test_metric else np.nan
            rows.append({
                "Condition": condition,
                "domain": domain,
                "metric": metric,
                "metric_label": label,
                "metric_type": "binary",
                "test": test_metric,
                "low_n": low["n"],
                "high_n": high["n"],
                "low_count": low["count"],
                "high_count": high["count"],
                "low_value": low["value"],
                "high_value": high["value"],
                "difference": high["value"] - low["value"],
                "p_value": p_value,
            })

    results = pd.DataFrame(rows)
    if results.empty:
        return results
    tested = results["test"].fillna(False) & results["p_value"].notna()
    results["q_value"] = np.nan
    if tested.any():
        corrected = add_fdr_columns(results.loc[tested].copy(), "p_value", q_col="q_value")
        results.loc[corrected.index, "q_value"] = corrected["q_value"]
    return results


def _format_continuous(row: pd.Series, prefix: str) -> str:
    n = row.get(f"{prefix}_n", 0)
    if pd.isna(n) or int(n) == 0:
        return ""
    vals = [row.get(f"{prefix}_value"), row.get(f"{prefix}_q1"), row.get(f"{prefix}_q3")]
    if any(pd.isna(v) for v in vals):
        return ""
    return f"{vals[0]:.3f} ({vals[1]:.3f}-{vals[2]:.3f})"


def _format_binary(row: pd.Series, prefix: str) -> str:
    n = row.get(f"{prefix}_n", 0)
    count = row.get(f"{prefix}_count", np.nan)
    value = row.get(f"{prefix}_value", np.nan)
    if pd.isna(n) or int(n) == 0 or pd.isna(count) or pd.isna(value):
        return ""
    n = int(n)
    count = int(count)
    count_text = "<20" if IS_AOU and count < 20 else str(count)
    return f"{count_text} ({value * 100:.1f}%)"


def format_export(results: pd.DataFrame) -> pd.DataFrame:
    if results.empty:
        return results

    export = results.copy()
    export["Low predicted expressivity"] = export.apply(
        lambda row: (
            _format_continuous(row, "low")
            if row["metric_type"] == "continuous"
            else _format_binary(row, "low")
        ),
        axis=1,
    )
    export["High predicted expressivity"] = export.apply(
        lambda row: (
            _format_continuous(row, "high")
            if row["metric_type"] == "continuous"
            else _format_binary(row, "high")
        ),
        axis=1,
    )
    export["Difference (high-low)"] = export["difference"].map(
        lambda value: format_number(value, decimals=3)
    )
    export["P value"] = export["p_value"].map(format_p_value)
    export["Bonferroni p value"] = export["q_value"].map(format_p_value)
    export["Low n"] = _fmt_count(export["low_n"])
    export["High n"] = _fmt_count(export["high_n"])
    export["Disease"] = export["Condition"].map(display_condition_name)
    export["Metric"] = export["metric_label"]
    export["Domain"] = export["domain"]
    export = export[
        [
            "Disease",
            "Domain",
            "Metric",
            "Low n",
            "Low predicted expressivity",
            "High n",
            "High predicted expressivity",
            "Difference (high-low)",
            "P value",
            "Bonferroni p value",
        ]
    ]
    return export


def main() -> None:
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading {DATASET_LABEL} inputs...")
    df = load_inputs()
    print(f"Loaded {len(df):,} P/LP/pLOF carrier rows across {df['Condition'].nunique()} diseases")

    df = assign_extreme_strata(df)
    counts = df["stratum"].value_counts()
    print(
        "Assigned carrier-relative quartile strata: "
        + ", ".join(f"{counts.get(stratum, 0):,} {stratum}" for stratum in STRATUM_ORDER)
    )
    skipped = df.attrs.get("skipped_extreme_strata", [])
    if skipped:
        print(
            "Skipped diseases below minimum stratum size "
            f"(n<{MIN_STRATUM_N} in low or high quartile): "
            + "; ".join(
                f"{display_condition_name(condition)} (low={low_n}, high={high_n})"
                for condition, low_n, high_n in skipped
            )
        )

    results = compute_summary_rows(df)
    if results.empty:
        print("No clinical-extreme results generated.")
        return

    export = format_export(results)
    export.to_csv(OUTPUT_CSV, index=False)
    print(f"Wrote table to {OUTPUT_CSV}")

    n_tests = int(results["p_value"].notna().sum())
    n_sig = int((results["q_value"] < 0.05).sum())
    print(f"{n_sig}/{n_tests} tested high-vs-low contrasts Bonferroni-significant")


if __name__ == "__main__":
    main()
