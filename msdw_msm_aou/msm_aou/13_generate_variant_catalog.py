"""Generate complete curated P/LP/pLOF variant catalog with variant-level expressivity.

Lists every observed curated P/LP/pLOF variant per disease with ClinVar/LOFTEE
metadata, carrier counts, and variant-level predicted expressivity and composite
burden summaries.

For All of Us (IS_AOU=True), adheres to the AoU Data and Statistics Dissemination
Policy by masking carrier counts <20 as '<20' and suppressing per-variant summary
statistics when fewer than 20 carriers have non-missing data.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
if (_REPO_ROOT / "config.py").is_file() and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from config import TARGET_DISEASES, parse_dataset_arg
from utils import (
    condition_sort_key,
    display_condition_name,
    format_count_masked,
    format_median_iqr,
)

CFG = parse_dataset_arg(sys.argv)
IS_AOU = CFG["name"] == "aou"
ID = CFG["id_col"]
DATASET_LABEL = CFG["display_name"]
AOU_MIN_CELL = 20

CARRIER_STATUS = CFG["carrier_status"]
VARIANT_MAP = CFG["variant_map"]
PREDICTIONS_PATH = CFG["predictions"]
PHENOTYPES_PATH = CFG["phenotypes"]
STATUS_PATH = CFG["status"]
DEMOG_PATH = CFG["demog"]
OUTPUT_CSV = CFG["out_13_variant_catalog_csv"]


def _fmt_n(val: int) -> str:
    if IS_AOU:
        return format_count_masked(val, mask_below=AOU_MIN_CELL)
    return str(int(val))


def _fmt_summary(vals: np.ndarray) -> str:
    vals = vals[np.isfinite(vals)]
    n = len(vals)
    if n == 0:
        return ""
    if IS_AOU and n < AOU_MIN_CELL:
        return "Suppressed (n<20)"
    if n == 1:
        return f"{vals[0]:.3f}"
    return format_median_iqr(
        float(np.median(vals)),
        float(np.percentile(vals, 25)),
        float(np.percentile(vals, 75)),
        decimals=3,
    )


def main() -> None:
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    ehr_ids = set(pd.read_parquet(DEMOG_PATH, columns=[ID])[ID].dropna().unique())

    carriers = pd.read_csv(
        CARRIER_STATUS,
        sep="\t",
        usecols=[ID, "DISEASE", "PATHOGENICITY_CLASS", "PLP_VARIANTS"],
    )
    carriers = carriers[
        carriers["PATHOGENICITY_CLASS"].fillna("").str.lower().eq("plp")
        & carriers["PLP_VARIANTS"].notna()
        & carriers["PLP_VARIANTS"].astype(str).str.strip().ne("")
        & carriers[ID].isin(ehr_ids)
    ].copy()
    carriers = carriers.rename(columns={"DISEASE": "Condition"})
    carriers = carriers[carriers["Condition"].isin(TARGET_DISEASES)].copy()

    preds = pd.read_parquet(PREDICTIONS_PATH, columns=[ID, "Condition", "prediction_pct"])
    pheno = pd.read_parquet(PHENOTYPES_PATH, columns=[ID, "Condition", "overall_pct"])
    status = pd.read_parquet(STATUS_PATH, columns=[ID, "Condition", "status"])
    status["status"] = pd.to_numeric(status["status"], errors="coerce")

    df = carriers.merge(preds, on=[ID, "Condition"], how="left")
    df = df.merge(pheno, on=[ID, "Condition"], how="left")
    df = df.merge(status, on=[ID, "Condition"], how="left")

    # Explode individual variants for per-variant statistics
    df["BIOBANK_ID"] = df["PLP_VARIANTS"].astype(str).str.split("|")
    exploded = df.explode("BIOBANK_ID")
    exploded["BIOBANK_ID"] = exploded["BIOBANK_ID"].str.strip()
    exploded = exploded[exploded["BIOBANK_ID"].ne("")].copy()

    vmap = pd.read_csv(VARIANT_MAP, sep="\t", dtype=str).fillna("")
    vmap_dedup = vmap.drop_duplicates(subset=["BIOBANK_ID"]).set_index("BIOBANK_ID")

    rows = []
    for (cond, var_id), grp in exploded.groupby(["Condition", "BIOBANK_ID"], sort=False):
        n_total = int(grp[ID].nunique())
        pred_vals = pd.to_numeric(grp["prediction_pct"], errors="coerce").dropna().to_numpy(dtype=float)
        burden_vals = pd.to_numeric(grp["overall_pct"], errors="coerce").dropna().to_numpy(dtype=float)
        n_dx = int((grp["status"] == 1).sum())

        meta = vmap_dedup.loc[var_id] if var_id in vmap_dedup.index else {}
        source = str(meta.get("SOURCE", "")).strip()
        source_disp = "ClinVar P/LP" if "clinvar" in source.lower() else "Non-ClinVar pLOF"
        chrom = str(meta.get("CHROM", "")).strip()
        pos = str(meta.get("POS", "")).strip()
        ref = str(meta.get("CLINVAR_REF", "")).strip()
        alt = str(meta.get("CLINVAR_ALT", "")).strip()
        coord = f"{chrom}:{pos}:{ref}:{alt}" if chrom and pos and ref and alt else var_id

        rows.append({
            "_cond_order": condition_sort_key(cond),
            "_n_sort": -n_total if (not IS_AOU or n_total >= AOU_MIN_CELL) else 0,
            "Dataset": DATASET_LABEL,
            "Disease": display_condition_name(cond),
            "Variant (GRCh38)": coord,
            "Gene": str(meta.get("GENE", "")).strip(),
            "Source": source_disp,
            "ClinVar CLNSIG": str(meta.get("CLNSIG", "")).strip(),
            "ClinVar AlleleID": str(meta.get("ALLELEID", "")).strip().replace(".0", ""),
            "Consequence": str(meta.get("CONSEQUENCE_CATEGORY", "")).strip(),
            "LOFTEE": str(meta.get("LOFTEE", "")).strip(),
            "Carriers (n)": _fmt_n(n_total),
            "Carriers with predicted expressivity (n)": _fmt_n(len(pred_vals)),
            "Carriers with diagnosis code (n)": _fmt_n(n_dx),
            "Predicted expressivity percentile, median (IQR)": _fmt_summary(pred_vals),
            "Composite burden, median (IQR)": _fmt_summary(burden_vals),
        })

    out_df = pd.DataFrame(rows)
    if not out_df.empty:
        out_df = out_df.sort_values(
            ["_cond_order", "_n_sort", "Gene", "Variant (GRCh38)"], kind="stable"
        ).drop(columns=["_cond_order", "_n_sort"])

    out_df.to_csv(OUTPUT_CSV, index=False)
    print(f"Wrote variant catalog ({len(out_df):,} disease-variant rows) to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
