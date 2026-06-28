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
MSDW_RESULTS_PLOTS_DIR = os.getenv(
    "MSDW_RESULTS_PLOTS_DIR",
    os.path.join(MSDW_RESULTS_DIR, "plots"),
)

# --- MSM & AoU Profiles ---

_HERE = Path(__file__).resolve().parent


def _msm_profile() -> dict:
    data = _HERE / "msm"
    tables = _HERE / "msm/results/tables"
    plots = _HERE / "msm/results/plots"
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
        "out_00_plot": plots / "00_model_performance.png",
        "out_01_csv": tables / "01_descriptive_statistics.csv",
        "out_02_csv": tables / "02_carrier_associations_regressions.csv",
        "out_02_plot": plots / "02_carrier_associations_regression_overall.png",
        "out_03_csv": tables / "03_lab_associations.csv",
        "out_03_plot": plots / "03_lab_associations_plot.png",
        "out_04_csv": tables / "04_ml_prediction_phenotype_regressions.csv",
        "out_04_plot": plots / "04_ml_prediction_phenotype_regression_overall.png",
        "out_05_csv": tables / "05_variable_expressivity.csv",
        "out_05_plot": plots / "05_variable_expressivity.png",
        "out_06_csv": tables / "06_expressivity_distribution.csv",
        "out_06_plot": plots / "06_expressivity_distribution.png",
        "out_07_csv": tables / "07_expressivity_overlap.csv",
        "out_08_csv": tables / "08_socioeconomic_associations.csv",
        "out_08_kw_csv": tables / "08_socioeconomic_associations_kw.csv",
        "out_08_forest_plot": plots / "08_socioeconomic_associations_forest.png",
        "out_09_csv": tables / "09_longitudinal_change.csv",
        "out_09_plot": plots / "09_longitudinal_change.png",
        "out_10_csv": tables / "10_clinical_carrier_extremes.csv",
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
        "out_00_plot": out / "00_model_performance.png",
        "out_01_csv": out / "01_descriptive_statistics.csv",
        "out_02_csv": out / "02_carrier_associations_regressions.csv",
        "out_02_plot": out / "02_carrier_associations_regression_overall.png",
        "out_03_csv": out / "03_lab_associations.csv",
        "out_03_plot": out / "03_lab_associations_plot.png",
        "out_04_csv": out / "04_ml_prediction_phenotype_regressions.csv",
        "out_04_plot": out / "04_ml_prediction_phenotype_regression_overall.png",
        "out_05_csv": out / "05_variable_expressivity.csv",
        "out_05_plot": out / "05_variable_expressivity.png",
        "out_06_csv": out / "06_expressivity_distribution.csv",
        "out_06_plot": out / "06_expressivity_distribution.png",
        "out_07_csv": out / "07_expressivity_overlap.csv",
        "out_08_csv": out / "08_socioeconomic_associations.csv",
        "out_08_kw_csv": out / "08_socioeconomic_associations_kw.csv",
        "out_08_forest_plot": out / "08_socioeconomic_associations_forest.png",
        "out_09_csv": out / "09_longitudinal_change.csv",
        "out_09_plot": out / "09_longitudinal_change.png",
        "out_10_csv": out / "10_clinical_carrier_extremes.csv",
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
