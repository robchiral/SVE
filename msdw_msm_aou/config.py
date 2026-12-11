import os
from pathlib import Path

# General/MSDW settings.
TARGET_DISEASES = [
    "arrhythmogenic right ventricular cardiomyopathy",
    "autosomal dominant polycystic kidney disease",
    "brugada syndrome",
    "familial dilated cardiomyopathy",
    "familial hypercholesterolemia",
    "familial hypertrophic cardiomyopathy",
    "hereditary hemorrhagic telangiectasia",
    "hereditary nonpolyposis colon cancer",
    "hereditary spherocytosis",
    "marfan syndrome",
    "neurofibromatosis type 1",
    "von willebrand disease",
]

# MSM ICD-10 codes that are broad/nonspecific for case-control evaluation
# (I42.8 other cardiomyopathies, I49.8 other cardiac arrhythmias, Z15.09 other neoplasm susceptibility).
MSM_NONSPECIFIC_ICD10_DISEASES = frozenset({
    "arrhythmogenic right ventricular cardiomyopathy",
    "brugada syndrome",
    "hereditary nonpolyposis colon cancer",
})

# Clinical onset categories for age-association validation.
DISEASE_ONSET_GROUP = {
    "hereditary spherocytosis": "Early / congenital onset",
    "marfan syndrome": "Early / congenital onset",
    "neurofibromatosis type 1": "Early / congenital onset",
    "von willebrand disease": "Early / congenital onset",
    "arrhythmogenic right ventricular cardiomyopathy": "Adult-progressive onset",
    "autosomal dominant polycystic kidney disease": "Adult-progressive onset",
    "brugada syndrome": "Adult-progressive onset",
    "familial dilated cardiomyopathy": "Adult-progressive onset",
    "familial hypercholesterolemia": "Adult-progressive onset",
    "familial hypertrophic cardiomyopathy": "Adult-progressive onset",
    "hereditary hemorrhagic telangiectasia": "Adult-progressive onset",
    "hereditary nonpolyposis colon cancer": "Adult-progressive onset",
}

# Literature-established clinical penetrance tiers for carrier-level ordering.
# Ordered from highest to lowest typical adult clinical penetrance across AD Mendelian conditions.
DISEASE_PENETRANCE_TIER = {
    "neurofibromatosis type 1": "High penetrance",
    "marfan syndrome": "High penetrance",
    "hereditary hemorrhagic telangiectasia": "High penetrance",
    "autosomal dominant polycystic kidney disease": "High penetrance",
    "familial hypercholesterolemia": "High penetrance",
    "hereditary spherocytosis": "Moderate penetrance",
    "hereditary nonpolyposis colon cancer": "Moderate penetrance",
    "familial hypertrophic cardiomyopathy": "Moderate penetrance",
    "arrhythmogenic right ventricular cardiomyopathy": "Low / incomplete penetrance",
    "familial dilated cardiomyopathy": "Low / incomplete penetrance",
    "brugada syndrome": "Low / incomplete penetrance",
    "von willebrand disease": "Low / incomplete penetrance",
}

DISEASE_PENETRANCE_ORDER = [
    "neurofibromatosis type 1",
    "marfan syndrome",
    "hereditary hemorrhagic telangiectasia",
    "autosomal dominant polycystic kidney disease",
    "familial hypercholesterolemia",
    "hereditary spherocytosis",
    "hereditary nonpolyposis colon cancer",
    "familial hypertrophic cardiomyopathy",
    "arrhythmogenic right ventricular cardiomyopathy",
    "familial dilated cardiomyopathy",
    "brugada syndrome",
    "von willebrand disease",
]

# n_pos_CO cohort quality filter: enabled only for these conditions (always on).
MIN_N_POS_CO_CONDITIONS = frozenset({
    "familial hypercholesterolemia",
    "familial hypertrophic cardiomyopathy",
})
MIN_N_POS_CO_FOR_CASE = 2

ML_INPUT_PATH = os.getenv("ML_INPUT_PATH", "msdw/final/input.parquet")
ML_PHENOTYPES_PATH = os.getenv("ML_PHENOTYPES_PATH", "msdw/final/phenotypes_all.parquet")
ML_RESULTS_DIR = os.getenv("ML_RESULTS_DIR", "ml/predictions")
ML_MODELS_DIR = os.getenv("ML_MODELS_DIR", "ml/models")

MSDW_STATUS_PATH = os.getenv("MSDW_STATUS_PATH", "msdw/final/msdw_status.parquet")
MSDW_ESSENTIAL_COHORT_PATH = os.getenv(
    "MSDW_ESSENTIAL_COHORT_PATH",
    "msdw/cleaned/person_113025_filtered_essential.parquet",
)
MSDW_NON_ML_LABS_PATH = os.getenv(
    "MSDW_NON_ML_LABS_PATH",
    "msdw/labs/all_time/all_time_cleaned_subset.parquet",
)
MSDW_CCI_PATH = os.getenv(
    "MSDW_CCI_PATH",
    "msdw/cci_dx/cci_comorbidity_only.parquet",
)
MSDW_DISEASE_LAB_PATH = os.getenv("MSDW_DISEASE_LAB_PATH", "msdw/labs/disease_lab.csv")
MSDW_RESULTS_DIR = os.getenv("MSDW_RESULTS_DIR", "msdw/results")
MSDW_RESULTS_TABLES_DIR = os.getenv(
    "MSDW_RESULTS_TABLES_DIR",
    os.path.join(MSDW_RESULTS_DIR, "tables"),
)

# --- MSM & AoU Profiles ---

_HERE = Path(__file__).resolve().parent


def _msm_profile() -> dict:
    data = _HERE / "msm"
    tables = _HERE / "msm/results/tables"
    data_out = _HERE / "msm/results/data"
    return {
        "name": "msm",
        "display_name": "MSM",
        "id_col": "subject_id",
        "pheno_has_status_column": True,
        "carrier_status": data / "genetics/participant_disease_classification.tsv",
        "carrier_summary": data / "genetics/carrier_summary.xlsx",
        "variant_summary": data / "genetics/variant_summary.xlsx",
        "variant_map": data / "variants/msm_variant_map.tsv",
        "ml_input": data / "final/msm_input.parquet",
        "ml_input_old": data / "final/msm_input_old.parquet",
        "longitudinal_change": data / "final/longitudinal_change.parquet",
        "status": data / "final/msm_status.parquet",
        "phenotypes": data / "final/phenotypes.parquet",
        "labs": data / "data/20250708_all_time_labs.parquet",
        "demog": data / "data/20250708_cohort.parquet",
        "disease_lab_map": _HERE / "msdw/labs/disease_lab.csv",
        "models_dir": _HERE / "ml/models",
        "predictions": data_out / "msm_predictions.parquet",
        "predictions_old": data_out / "msm_predictions_old.parquet",
        "out_00_results": tables / "00_model_performance_summary.csv",
        "out_01_csv": tables / "01_descriptive_statistics.csv",
        "out_02_csv": tables / "02_carrier_associations_regressions.csv",
        "out_02b_util_csv": tables / "02b_utilization_sensitivity.csv",
        "out_03_csv": tables / "03_lab_associations.csv",
        "out_04_csv": tables / "04_ml_prediction_phenotype_regressions.csv",
        "out_05_csv": tables / "05_variable_expressivity.csv",
        "out_06_csv": tables / "06_expressivity_distribution.csv",
        "out_06b_strata_csv": tables / "06b_gene_consequence_expressivity.csv",
        "out_07_csv": tables / "07_expressivity_overlap.csv",
        "out_08_csv": tables / "08_socioeconomic_associations.csv",
        "out_08_kw_csv": tables / "08_socioeconomic_associations_kw.csv",
        "out_09_csv": tables / "09_longitudinal_change.csv",
        "out_10_csv": tables / "10_clinical_carrier_extremes.csv",
        "out_12_variant_counts_csv": tables / "12_variant_counts.csv",
        "out_12_carrier_case_counts_csv": tables / "12_carrier_case_counts.csv",
        "out_13_variant_catalog_csv": tables / "13_variant_expressivity_catalog.csv",
    }


def _aou_profile() -> dict:
    root = _HERE
    out = root / "results"
    return {
        "name": "aou",
        "display_name": "AoU",
        "id_col": "person_id",
        "pheno_has_status_column": False,
        "carrier_status": root / "variants/participant_disease_classification.tsv",
        "carrier_summary": root / "results/carrier_summary.xlsx",
        "variant_summary": root / "results/variant_summary.xlsx",
        "variant_map": root / "variants/aou_variant_map.tsv",
        "ml_input": root / "data/mle_ml_input.parquet",
        "ml_input_old": root / "data/mle_ml_input_old.parquet",
        "longitudinal_change": root / "data/mle_longitudinal_change.parquet",
        "status": root / "data/mle_case_status.parquet",
        "phenotypes": root / "data/mle_phenotypes.parquet",
        "labs": root / "data/all_time_labs_subset.parquet",
        "demog": root / "data/person.parquet",
        "disease_lab_map": root / "resources/disease_lab.csv",
        "models_dir": root / "ml/models",
        "predictions": root / "ml/predictions.parquet",
        "predictions_old": root / "ml/predictions_old.parquet",
        "out_00_results": out / "00_model_performance_summary.csv",
        "out_01_csv": out / "01_descriptive_statistics.csv",
        "out_02_csv": out / "02_carrier_associations_regressions.csv",
        "out_02b_util_csv": out / "02b_utilization_sensitivity.csv",
        "out_03_csv": out / "03_lab_associations.csv",
        "out_04_csv": out / "04_ml_prediction_phenotype_regressions.csv",
        "out_05_csv": out / "05_variable_expressivity.csv",
        "out_06_csv": out / "06_expressivity_distribution.csv",
        "out_06b_strata_csv": out / "06b_gene_consequence_expressivity.csv",
        "out_07_csv": out / "07_expressivity_overlap.csv",
        "out_08_csv": out / "08_socioeconomic_associations.csv",
        "out_08_kw_csv": out / "08_socioeconomic_associations_kw.csv",
        "out_09_csv": out / "09_longitudinal_change.csv",
        "out_10_csv": out / "10_clinical_carrier_extremes.csv",
        "out_12_variant_counts_csv": out / "12_variant_counts.csv",
        "out_12_carrier_case_counts_csv": out / "12_carrier_case_counts.csv",
        "out_13_variant_catalog_csv": out / "13_variant_expressivity_catalog.csv",
    }


_PROFILES = {
    "msm": _msm_profile,
    "aou": _aou_profile,
}


def get_dataset_config(name: str) -> dict:
    """Return path and output settings for a named external validation cohort."""
    if name not in _PROFILES:
        raise ValueError(f"Unknown dataset '{name}'. Expected one of {sorted(_PROFILES)}.")
    return _PROFILES[name]()


def parse_dataset_arg(argv: list[str]) -> dict:
    """Parse the required dataset argument used by ``msm_aou`` scripts."""
    if len(argv) < 2 or argv[1] not in _PROFILES:
        script = Path(argv[0]).name if argv else "script.py"
        raise SystemExit(f"Usage: python {script} {{{'|'.join(sorted(_PROFILES))}}}")
    return get_dataset_config(argv[1])
