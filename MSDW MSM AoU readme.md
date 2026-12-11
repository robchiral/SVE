# MSDW and MSM/AoU analysis scripts

The `msdw_msm_aou` directory contains the public analysis code for the MSDW
model-development cohort and the MSM/AoU external-validation analyses. Data
files are not included.

## Shared modules

- `config.py`: disease list, clinical onset and penetrance-tier groupings,
  dataset-specific input/output paths, and helpers for selecting the `msm` or
  `aou` analysis profile.
- `utils.py`: shared loading, formatting, regression, meta-analysis,
  bootstrapping, and reporting utilities used by the MSDW and MSM/AoU scripts.

## `msdw` scripts

Run from the `msdw_msm_aou` directory (or set environment variables in
`config.py`). These scripts read MSDW cohort, laboratory, phenotype, and
prediction inputs, and write summary tables under the configured MSDW results
directory.

- `01_Phenotype_analysis.py`: summarizes case-control composite burden,
  disease-related biomarker distributions, and cross-component correlations.
- `02_Predict_outcome.py`: trains 5×5 nested cross-validated XGBoost models for
  predicted expressivity and parallel binary ML-penetrance models, and writes
  out-of-fold predictions.
- `03_Calculate_metrics.py`: evaluates case-control AUROC and within-case
  Spearman correlation with composite burden for predicted expressivity and
  binary ML-penetrance models.
- `04_Analyze_associations.py`: tests associations of predicted expressivity
  and composite burden with disease-related laboratory biomarkers.
- `05_Check_covariate_associations.py`: tests associations of predicted
  expressivity with composite burden, its components, and Charlson Comorbidity
  Index across cases, matched controls, and all controls.
- `06_Socioeconomic_associations.py`: tests associations of age (overall and
  stratified by typical clinical onset), sex, race/ethnicity, and years of
  follow-up with expressivity metrics.
- `07_Procedure_severity_associations.py`: tests associations of predicted
  expressivity with curated major disease-related procedures.
- `08_Lipid_med_associations.py`: tests associations of expressivity metrics
  and LDL cholesterol with lipid-lowering treatment intensity in familial
  hypercholesterolemia.
- `09_shap_feature_importance.py`: computes exact out-of-fold TreeSHAP feature
  importance across the 12 MSDW expressivity models.

## `msm_aou` scripts

Run with a required dataset argument (`msm` or `aou`):

```bash
python3 msdw_msm_aou/msm_aou/01_descriptive_statistics.py msm
python3 msdw_msm_aou/msm_aou/01_descriptive_statistics.py aou
```

Paths and AoU `<20` count masking are selected automatically via
`msdw_msm_aou/config.py`.

- `00_test_models.py`: applies trained MSDW models to current (or historical
  `old`) cohort inputs and summarizes case-control AUROC and within-case
  Spearman correlation.
- `01_descriptive_statistics.py`: generates cohort and carrier-status
  descriptive statistics.
- `02_analysis_carrier_associations.py`: estimates covariate-adjusted
  associations across variant pathogenicity classes (P/LP/pLOF, VUS, B/LB vs.
  noncarriers) and runs the baseline healthcare utilization sensitivity
  analysis.
- `03_analysis_lab_associations.py`: tests disease-related laboratory biomarker
  associations and biomarker availability among P/LP/pLOF carriers.
- `04_analysis_ml_prediction_phenotype_associations.py`: tests associations of
  predicted expressivity with composite burden and its components across
  clinical and genetic subsets.
- `05_analysis_variable_expressivity.py`: quantifies between-variant one-way
  ANOVA R², permutation significance, and within-variant 10th-to-90th
  percentile dispersion among recurrent P/LP/pLOF variants.
- `06_analysis_expressivity_distribution.py`: summarizes expressivity
  distributions across clinical penetrance tiers and variant classes, and runs
  PTV-versus-missense and gene-level regressions in multi-gene diseases.
- `07_analysis_expressivity_overlap.py`: summarizes overlap between genetic
  carrier status and diagnosis, laboratory, and HPO clinical expression.
- `08_analysis_socioeconomic_associations.py`: tests associations of age
  (overall and stratified by clinical onset), sex, race/ethnicity, and years of
  follow-up among P/LP/pLOF carriers.
- `09_analysis_longitudinal_change.py`: estimates within-group longitudinal
  change and carrier-minus-noncarrier differences in change over ≥6 years of
  follow-up.
- `10_analysis_clinical_carrier_extremes.py`: compares clinical burden between
  P/LP/pLOF carriers in the top and bottom quartiles of predicted expressivity.
- `12_generate_supplemental_genetic_tables.py`: summarizes curated variant
  counts, code-based case counts, and carrier expression counts.
- `13_generate_variant_catalog.py`: generates the observed curated P/LP/pLOF
  variant catalog with variant-level expressivity summaries (with AoU `<20`
  masking).
