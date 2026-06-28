# MSDW and MSM/AoU analysis scripts

The `msdw_msm_aou` directory contains the public analysis code for the MSDW
model-development cohort and the MSM/AoU external-validation analyses. Data
files are not included.

## Shared modules

- `config.py`: disease list, dataset-specific input/output paths, and helpers for
  selecting the `msm` or `aou` analysis profile.
- `utils.py`: shared loading, formatting, plotting, regression, and reporting
  utilities used by the MSDW and MSM/AoU scripts.

## `msdw` scripts

Run from the repository root. These scripts use `msdw_msm_aou/config.py` and
`msdw_msm_aou/utils.py`, read MSDW cohort, lab, phenotype, and prediction
inputs, and write tables and plots under the configured MSDW results
directories.

- `01_Phenotype_analysis.py`: summarizes case-control phenotype and lab burden,
  disease-specific lab distributions, and phenotype correlations.
- `02_Predict_outcome.py`: trains nested cross-validated XGBoost prediction
  models for target diseases and writes prediction files.
- `03_Calculate_metrics.py`: summarizes model discrimination, calibration-style
  ranking metrics, and prediction-performance plots.
- `04_Analyze_associations.py`: tests associations between predicted risk and
  phenotype burden measures.
- `05_Check_covariate_associations.py`: evaluates whether prediction and burden
  metrics are associated with demographic and clinical covariates.
- `06_Socioeconomic_associations.py`: tests socioeconomic associations with
  disease-related metrics and creates forest plots.
- `07_Procedure_severity_associations.py`: analyzes procedure-severity
  associations across target diseases.
- `08_Lipid_med_associations.py`: analyzes lipid medication and LDL
  associations for familial hypercholesterolemia.

## `msm_aou` scripts

Run from the repository root with a dataset argument:

```bash
python3 msdw_msm_aou/msm_aou/01_descriptive_statistics.py msm
python3 msdw_msm_aou/msm_aou/01_descriptive_statistics.py aou
```

The accepted dataset arguments are `msm` and `aou`. Paths are selected by
`msdw_msm_aou/config.py`; scripts write tables and figures to the configured
result directories for the chosen dataset.

- `00_test_models.py`: applies trained models and summarizes prediction
  performance for the selected dataset.
- `01_descriptive_statistics.py`: creates cohort and carrier-status descriptive
  statistics.
- `02_analysis_carrier_associations.py`: estimates phenotype-burden associations
  by carrier pathogenicity, loss-of-function status, and gene-severity contrasts.
- `03_analysis_lab_associations.py`: tests disease-relevant laboratory
  associations by carrier status.
- `04_analysis_ml_prediction_phenotype_associations.py`: relates model-predicted
  risk to observed phenotype and utilization burden.
- `05_analysis_variable_expressivity.py`: summarizes variability in expressivity
  among carriers.
- `06_analysis_expressivity_distribution.py`: compares expressivity distributions
  across carrier groups.
- `07_analysis_expressivity_overlap.py`: summarizes overlap between genetic
  carrier findings and phenotype expressivity.
- `08_analysis_socioeconomic_associations.py`: tests socioeconomic associations
  with disease-related outcomes.
- `09_analysis_longitudinal_change.py`: analyzes longitudinal changes in disease
  burden measures.
- `10_analysis_clinical_carrier_extremes.py`: identifies clinical extremes among
  carrier groups.
