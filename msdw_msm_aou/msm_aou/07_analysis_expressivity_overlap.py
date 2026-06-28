import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if (_REPO_ROOT / "config.py").is_file() and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import pandas as pd

from config import parse_dataset_arg
from utils import (
    apply_display_names,
    compute_lab_expressing,
    condition_sort_key,
    format_count_column,
    format_count_column_masked,
)

CFG = parse_dataset_arg(sys.argv)
IS_AOU = CFG["name"] == "aou"
_fmt_count = format_count_column_masked if IS_AOU else format_count_column
ID = CFG["id_col"]

PARTICIPANT_CLASSIFICATION = CFG["carrier_status"]
STATUS_PATH = CFG["status"]
PHENOTYPES = CFG["phenotypes"]
LABS_PATH = CFG["labs"]
DISEASE_LAB_MAP = CFG["disease_lab_map"]
DEMOG_PATH = CFG["demog"]
OUTPUT_CSV = CFG["out_07_csv"]
VARIANT_MAP = CFG.get("variant_map")


def _split_pipe_values(value: object) -> list[str]:
    if pd.isna(value):
        return []
    return [part.strip() for part in str(value).split("|") if part.strip()]


def _is_clinvar_plp_label(value: object) -> bool:
    if pd.isna(value):
        return False
    labels = {
        label.strip().lower().replace(" ", "_")
        for part in str(value).replace(",", "|").split("|")
        for label in part.split(";")
        if label.strip()
    }
    plp_labels = {
        "pathogenic",
        "likely_pathogenic",
        "pathogenic/likely_pathogenic",
        "likely_pathogenic/pathogenic",
    }
    return bool(labels & plp_labels)


def _variant_map_candidates() -> list[Path]:
    candidates = []
    if VARIANT_MAP is not None:
        candidates.append(Path(VARIANT_MAP))
    candidates.extend([
        PARTICIPANT_CLASSIFICATION.parent / "variant_map.tsv",
        PARTICIPANT_CLASSIFICATION.parent / f"{CFG['name']}_variant_map.tsv",
        PARTICIPANT_CLASSIFICATION.parent.parent / "variants" / "variant_map.tsv",
        PARTICIPANT_CLASSIFICATION.parent.parent / "variants" / f"{CFG['name']}_variant_map.tsv",
    ])
    seen = set()
    unique = []
    for path in candidates:
        if path in seen:
            continue
        seen.add(path)
        unique.append(path)
    return unique


def load_clinvar_variant_ids() -> set[str]:
    for path in _variant_map_candidates():
        if path.is_file():
            variant_map = pd.read_csv(
                path,
                sep="\t",
                usecols=["BIOBANK_ID", "SOURCE", "CLNSIG"],
                dtype=str,
            )
            source = variant_map["SOURCE"].fillna("").str.lower()
            is_clinvar = source.str.contains("clinvar")
            is_plp = variant_map["CLNSIG"].apply(_is_clinvar_plp_label)
            return set(variant_map.loc[is_clinvar & is_plp, "BIOBANK_ID"])

    candidates = "\n  - ".join(str(path) for path in _variant_map_candidates())
    raise FileNotFoundError(
        "Could not find a variant map for the ClinVar P/LP/pLOF subanalysis. "
        f"Checked:\n  - {candidates}"
    )


def load_inputs() -> pd.DataFrame:
    carriers = pd.read_csv(
        PARTICIPANT_CLASSIFICATION,
        sep="\t",
        usecols=[ID, "DISEASE", "PATHOGENICITY_CLASS", "PLP_VARIANTS"],
    ).rename(columns={"DISEASE": "Condition", "PATHOGENICITY_CLASS": "path_class"})
    carriers = carriers[carriers["path_class"] == "plp"].copy()
    clinvar_variant_ids = load_clinvar_variant_ids()
    carriers["has_clinvar_plp"] = carriers["PLP_VARIANTS"].apply(
        lambda value: any(variant in clinvar_variant_ids for variant in _split_pipe_values(value))
    )
    carriers = carriers.drop(columns=["PLP_VARIANTS"])

    status = pd.read_parquet(
        STATUS_PATH,
        columns=[ID, "Condition", "status"],
    ).rename(columns={"status": "case_status"})
    status["case_status"] = pd.to_numeric(status["case_status"], errors="coerce")

    phenotypes = pd.read_parquet(
        PHENOTYPES,
        columns=[ID, "Condition", "hpo_id"],
    )

    df = carriers.merge(status, on=[ID, "Condition"], how="left")
    df = df.merge(phenotypes, on=[ID, "Condition"], how="left")

    for col in ["hpo_id", "case_status"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    lab_expr = compute_lab_expressing(ID, DISEASE_LAB_MAP, LABS_PATH, DEMOG_PATH)
    lab_expr["_meets_lab_criteria"] = True
    df = df.merge(lab_expr, on=[ID, "Condition"], how="left")
    df["_meets_lab_criteria"] = df["_meets_lab_criteria"].notna()

    df["has_dx"] = df["case_status"] == 1
    df["has_lab"] = df["_meets_lab_criteria"]
    df["has_hpo"] = df["hpo_id"].fillna(0) > 0

    return df


def compute_overlap(df: pd.DataFrame) -> pd.DataFrame:
    disease_lab = pd.read_csv(DISEASE_LAB_MAP)
    disease_lab["cutoff_m"] = pd.to_numeric(disease_lab["cutoff_m"], errors="coerce")
    disease_lab["cutoff_f"] = pd.to_numeric(disease_lab["cutoff_f"], errors="coerce")
    has_lab_def = set(
        disease_lab.loc[
            disease_lab["cutoff_m"].notna() | disease_lab["cutoff_f"].notna(),
            "disease",
        ].unique()
    )

    rows = []
    subsets = [
        ("All P/LP/pLOF", df),
        ("ClinVar P/LP", df[df["has_clinvar_plp"]]),
    ]
    for condition in sorted(df["Condition"].unique(), key=condition_sort_key):
        lab_defined = condition in has_lab_def

        for subset_name, subset_df in subsets:
            cdf = subset_df[subset_df["Condition"] == condition]
            dx = cdf["has_dx"]
            lab = cdf["has_lab"]
            hpo = cdf["has_hpo"]

            rows.append({
                "Condition": condition,
                "subset": subset_name,
                "total_plp": len(cdf),
                "expressing_any": int((dx | lab | hpo).sum()),
                "n_dx": int(dx.sum()),
                "n_lab": int(lab.sum()) if lab_defined else np.nan,
                "n_hpo": int(hpo.sum()),
            })

    return pd.DataFrame(rows)


def main() -> None:
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    print("Loading data...")
    df = load_inputs()
    print(f"Loaded {len(df)} P/LP/pLOF carriers across {df['Condition'].nunique()} diseases")
    print(f"ClinVar P/LP carriers: {int(df['has_clinvar_plp'].sum())}")  # ClinVar subset stays as P/LP

    print("Computing expressivity overlap...")
    results = compute_overlap(df)

    export_df = apply_display_names(results, {"Condition": "condition"})
    count_cols = [
        "total_plp", "expressing_any", "n_dx", "n_lab", "n_hpo",
    ]
    for col in count_cols:
        export_df[col] = _fmt_count(export_df[col])
    export_df = export_df.rename(columns={
        "Condition": "Disease",
        "subset": "Subset",
        "total_plp": "Total P/LP/pLOF",
        "expressing_any": "Expressing (any)",
        "n_dx": "Dx",
        "n_lab": "Lab",
        "n_hpo": "1+ HPO",
    })
    export_df.to_csv(OUTPUT_CSV, index=False)
    print(f"Wrote results to {OUTPUT_CSV}")
    print()
    print(export_df.to_string(index=False))


if __name__ == "__main__":
    main()
