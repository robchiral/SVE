# Quantifying variable expressivity of Mendelian diseases using machine learning and electronic health records

This repository contains the analysis and variant-curation code for our EHR-based framework quantifying variable expressivity across 12 autosomal dominant Mendelian diseases in the Mount Sinai Data Warehouse (MSDW), Mount Sinai Million (MSM), and *All of Us* Research Program (AoU). Cohort data, trained models, and participant-level outputs are not included.

## Repository layout

- `clinvar/`: ClinVar and VEP/LOFTEE rare variant curation pipeline (`MANE_SELECT` transcript filtering, gene-specific curation rules, and biobank carrier classification). See [ClinVar readme.md](ClinVar%20readme.md).
- `msdw_msm_aou/`: Shared configuration and analysis scripts for MSDW model development (`msdw/`) and MSM/AoU external validation (`msm_aou/`). See [MSDW MSM AoU readme.md](MSDW%20MSM%20AoU%20readme.md).
