import sys
from pathlib import Path

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
if (_REPO_ROOT / "config.py").is_file() and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from config import TARGET_DISEASES, parse_dataset_arg
from utils import (
    apply_display_names,
    condition_sort_key,
)


CFG = parse_dataset_arg(sys.argv)
ID = CFG["id_col"]
DATASET_LABEL = CFG["display_name"]

PHENO_PATH = CFG["phenotypes"]
STATUS_PATH = CFG["status"]
DEMOG_PATH = CFG["demog"]
CARRIER_STATUS = CFG["carrier_status"]
OUTPUT_CSV = CFG["out_01_csv"]
PHENO_HAS_STATUS = CFG["pheno_has_status_column"]


def _fmt_median_iqr(values, decimals=2):
    if len(values) == 0:
        return ""
    fmt = f".{decimals}f"
    return f"{values.median():{fmt}} ({values.quantile(0.25):{fmt}}\u2013{values.quantile(0.75):{fmt}})"


def _phenotype_summary(subset_df):
    return {
        "HPO phenotype burden": _fmt_median_iqr(subset_df["total_hpo_pct"].dropna(), decimals=2),
        "Healthcare utilization burden": _fmt_median_iqr(subset_df["total_util_pct"].dropna(), decimals=2),
        "Composite burden": _fmt_median_iqr(subset_df["overall_pct"].dropna(), decimals=2),
    }


POOLED_LABEL = "All diseases (pooled)"


def _pooled_row(subset_label, ids, demog):
    """Summarize a set of unique participants without disease-specific burden columns.

    Burden metrics are percentile-scaled within disease, so they are not poolable
    across diseases and are left blank.
    """
    sub_demog = demog[demog[ID].isin(pd.Index(ids).unique())]
    return {
        "Disease": POOLED_LABEL,
        "Subset": subset_label,
        "n": len(sub_demog),
        "Age": _fmt_median_iqr(sub_demog["age"].dropna(), decimals=1),
        "Female (%)": (
            f"{sub_demog['is_female'].mean() * 100:.1f}" if len(sub_demog) else ""
        ),
        "Years followed": _fmt_median_iqr(sub_demog["years_followed"].dropna(), decimals=1),
        "HPO phenotype burden": "",
        "Healthcare utilization burden": "",
        "Composite burden": "",
    }


def generate_descriptive_table():
    print(f"\n--- {DATASET_LABEL} Descriptive Statistics Table ---")

    pheno_cols = [ID, "Condition", "total_hpo_pct", "total_util_pct", "overall_pct"]
    if PHENO_HAS_STATUS:
        pheno_cols.insert(2, "status")
    df_pheno = pd.read_parquet(PHENO_PATH, columns=pheno_cols)

    if not PHENO_HAS_STATUS:
        df_status = pd.read_parquet(
            STATUS_PATH,
            columns=[ID, "Condition", "status"],
        )
        df_status["status"] = pd.to_numeric(df_status["status"], errors="coerce")
        df_pheno = df_pheno.merge(df_status, on=[ID, "Condition"], how="left")

    carriers = pd.read_csv(
        CARRIER_STATUS,
        sep="\t",
        usecols=[ID, "DISEASE", "PATHOGENICITY_CLASS"],
    )
    carriers = carriers.rename(columns={"DISEASE": "Condition"})
    carriers["PATHOGENICITY_CLASS"] = carriers["PATHOGENICITY_CLASS"].fillna("none").str.lower()
    plp = carriers.loc[carriers["PATHOGENICITY_CLASS"] == "plp", [ID, "Condition"]]
    sequenced_ids = carriers[ID].unique()

    demog = pd.read_parquet(
        DEMOG_PATH,
        columns=[ID, "age", "gender", "years_followed"],
    ).drop_duplicates(subset=[ID])
    demog["is_female"] = (
        demog["gender"].astype(str).str.strip().str.upper().isin({"F", "FEMALE"})
    )

    target_pheno = df_pheno[df_pheno["Condition"].isin(TARGET_DISEASES)]
    target_plp = plp[plp["Condition"].isin(TARGET_DISEASES)]
    pooled_rows = [
        _pooled_row("Full analysis cohort", demog[ID], demog),
        _pooled_row("Sequenced cohort", sequenced_ids, demog),
        _pooled_row(
            "Diagnosis code, any disease",
            target_pheno.loc[target_pheno["status"] == 1, ID],
            demog,
        ),
        _pooled_row("P/LP/pLOF carrier, any disease", target_plp[ID], demog),
    ]

    rows = []
    for disease in sorted(TARGET_DISEASES, key=condition_sort_key):
        dx_cases = df_pheno[
            (df_pheno["Condition"] == disease) & (df_pheno["status"] == 1)
        ]
        plp_ids = plp.loc[plp["Condition"] == disease, ID]
        plp_cases = df_pheno[
            (df_pheno["Condition"] == disease)
            & (df_pheno[ID].isin(plp_ids))
        ]

        for subset_label, subset_df in [
            ("Diagnosis code", dx_cases),
            ("P/LP/pLOF carrier", plp_cases),
        ]:
            sub_demog = (
                subset_df[[ID]]
                .drop_duplicates()
                .merge(demog, on=ID, how="inner")
            )
            row = {
                "Disease": disease,
                "Subset": subset_label,
                "n": len(subset_df),
                "Age": _fmt_median_iqr(sub_demog["age"].dropna(), decimals=1),
                "Female (%)": (
                    f"{sub_demog['is_female'].mean() * 100:.1f}"
                    if len(sub_demog)
                    else ""
                ),
                "Years followed": _fmt_median_iqr(
                    sub_demog["years_followed"].dropna(), decimals=1
                ),
            }
            row.update(_phenotype_summary(subset_df))
            rows.append(row)

    result_df = pd.DataFrame(rows)
    result_df = apply_display_names(result_df, {"Disease": "condition"})
    result_df = pd.concat(
        [pd.DataFrame(pooled_rows), result_df], ignore_index=True
    )[result_df.columns]

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(OUTPUT_CSV, index=False)
    print(f"Descriptive statistics saved to {OUTPUT_CSV}")


def main():
    generate_descriptive_table()


if __name__ == "__main__":
    main()
