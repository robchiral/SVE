import sys
from pathlib import Path

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
if (_REPO_ROOT / "config.py").is_file() and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from config import TARGET_DISEASES, parse_dataset_arg
from utils import (
    apply_display_names,
    compute_lab_expressing,
    condition_sort_key,
)


S7_COLUMNS = [
    "Dataset",
    "Disease",
    "Code-based cases",
    "P/LP/pLOF carriers",
    "Carriers with diagnosis code",
    "Carriers with abnormal lab",
    "Carriers with ≥1 HPO code",
    "Carriers expressing disease (any)",
]


def _normalize_condition(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower()


def _sort_for_publication(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["_disease_order"] = out["Disease"].map(condition_sort_key)
    out = out.sort_values("_disease_order").drop(columns=["_disease_order"])
    return out.reset_index(drop=True)


def _ehr_cohort_ids(cfg: dict) -> set:
    id_col = cfg["id_col"]
    cohort = pd.read_parquet(cfg["demog"], columns=[id_col])
    return set(cohort[id_col].dropna().unique())


def _plp_carriers_in_ehr_cohort(cfg: dict) -> pd.DataFrame:
    id_col = cfg["id_col"]
    carriers = pd.read_csv(
        cfg["carrier_status"],
        sep="\t",
        usecols=[id_col, "DISEASE", "PATHOGENICITY_CLASS"],
    )
    carriers = carriers[
        carriers["PATHOGENICITY_CLASS"].fillna("").str.lower().eq("plp")
    ][[id_col, "DISEASE"]].drop_duplicates()
    return carriers[carriers[id_col].isin(_ehr_cohort_ids(cfg))].copy()


def generate_variant_counts(cfg: dict) -> pd.DataFrame:
    variants = pd.read_excel(cfg["variant_summary"])
    variants["Disease"] = _normalize_condition(variants["DISEASE"])

    out = pd.DataFrame(
        {
            "Dataset": cfg["display_name"],
            "Disease": variants["Disease"],
            "Total P/LP/pLOF variants": pd.to_numeric(variants["PLP_COUNT"], errors="coerce").astype("Int64"),
            "ClinVar P/LP variants": pd.to_numeric(variants["PLP_CLINVAR_COUNT"], errors="coerce").astype("Int64"),
            "pLOF variants": pd.to_numeric(variants["PLP_LOF_COUNT"], errors="coerce").astype("Int64"),
            "VUS variants": pd.to_numeric(variants["VUS_COUNT"], errors="coerce").astype("Int64"),
            "B/LB variants": pd.to_numeric(variants["BLB_COUNT"], errors="coerce").astype("Int64"),
        }
    )
    out = apply_display_names(out, {"Disease": "condition"})
    return _sort_for_publication(out)


def _code_case_counts(cfg: dict) -> pd.DataFrame:
    id_col = cfg["id_col"]
    status = pd.read_parquet(cfg["status"], columns=[id_col, "Condition", "status"])
    status = status[status["Condition"].isin(TARGET_DISEASES)].copy()
    status["status"] = pd.to_numeric(status["status"], errors="coerce")
    counts = (
        status.loc[status["status"].eq(1)]
        .groupby("Condition")[id_col]
        .nunique()
        .rename("Code-based cases")
        .reset_index()
        .rename(columns={"Condition": "Disease"})
    )
    counts["Disease"] = _normalize_condition(counts["Disease"])
    return counts


def _carrier_counts(cfg: dict) -> pd.DataFrame:
    id_col = cfg["id_col"]
    carriers = _plp_carriers_in_ehr_cohort(cfg)
    counts = (
        carriers.groupby("DISEASE")[id_col]
        .nunique()
        .rename("P/LP/pLOF carriers")
        .reset_index()
        .rename(columns={"DISEASE": "Disease"})
    )
    counts["Disease"] = _normalize_condition(counts["Disease"])
    return counts


def _carrier_evidence_counts(cfg: dict) -> pd.DataFrame:
    id_col = cfg["id_col"]
    carriers = _plp_carriers_in_ehr_cohort(cfg).rename(columns={"DISEASE": "Disease"})

    status = pd.read_parquet(cfg["status"], columns=[id_col, "Condition", "status"])
    status = status.rename(columns={"Condition": "Disease"})
    status["status"] = pd.to_numeric(status["status"], errors="coerce")

    phenotypes = pd.read_parquet(cfg["phenotypes"], columns=[id_col, "Condition", "hpo_id"])
    phenotypes = phenotypes.rename(columns={"Condition": "Disease"})

    lab_expr = compute_lab_expressing(
        id_col,
        cfg["disease_lab_map"],
        cfg["labs"],
        cfg["demog"],
    )
    lab_expr = lab_expr.rename(columns={"Condition": "Disease"})
    lab_expr["_has_abnormal_lab"] = True

    df = carriers.merge(status, on=[id_col, "Disease"], how="left")
    df = df.merge(phenotypes, on=[id_col, "Disease"], how="left")
    df = df.merge(lab_expr, on=[id_col, "Disease"], how="left")
    df["_has_abnormal_lab"] = df["_has_abnormal_lab"].eq(True)
    df["_has_diagnosis_code"] = df["status"].eq(1)
    df["_has_hpo_code"] = pd.to_numeric(df["hpo_id"], errors="coerce").fillna(0).gt(0)
    df["_expressing_any"] = (
        df["_has_diagnosis_code"]
        | df["_has_abnormal_lab"]
        | df["_has_hpo_code"]
    )

    out = df.groupby("Disease", as_index=False).agg(
        **{
            "Carriers with diagnosis code": ("_has_diagnosis_code", "sum"),
            "Carriers with abnormal lab": ("_has_abnormal_lab", "sum"),
            "Carriers with ≥1 HPO code": ("_has_hpo_code", "sum"),
            "Carriers expressing disease (any)": ("_expressing_any", "sum"),
        }
    )
    out["Disease"] = _normalize_condition(out["Disease"])
    return out


def generate_carrier_case_counts(cfg: dict) -> pd.DataFrame:
    cases = _code_case_counts(cfg)
    carriers = _carrier_counts(cfg)
    evidence = _carrier_evidence_counts(cfg)

    out = cases.merge(carriers, on="Disease", how="outer")
    out = out.merge(evidence, on="Disease", how="left")
    out.insert(0, "Dataset", cfg["display_name"])
    out = apply_display_names(out[S7_COLUMNS], {"Disease": "condition"})
    return _sort_for_publication(out)


def main() -> None:
    cfg = parse_dataset_arg(sys.argv)
    cfg["out_12_variant_counts_csv"].parent.mkdir(parents=True, exist_ok=True)
    generate_variant_counts(cfg).to_csv(cfg["out_12_variant_counts_csv"], index=False)
    generate_carrier_case_counts(cfg).to_csv(cfg["out_12_carrier_case_counts_csv"], index=False)


if __name__ == "__main__":
    main()
