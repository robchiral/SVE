# ClinVar carrier pipeline

This pipeline builds rare variant maps from ClinVar plus non-ClinVar predicted loss-of-function (pLOF) variants, exports counted alleles, and classifies every participant by disease, carrier status, and pathogenicity.

The workflow supports MSM and AoU. Downstream `msm_aou` scripts expect the final files at:
- MSM: `msm/variants/msm_variant_map.tsv` and `msm/genetics/participant_disease_classification.tsv`
- AoU: `variants/aou_variant_map.tsv` and `variants/participant_disease_classification.tsv`

## Inputs
- `clinvar/inputs/clinvar.vcf`: ClinVar VCF on GRCh38 (not distributed in this repository)
- `clinvar/inputs/disease_subset.xlsx`: curated disease/code sheet with `Condition`, `OMIM`, and `EFO/MONDO` columns. `EFO/MONDO` can contain multiple EFO, MONDO, or Orphanet terms.
- `clinvar/inputs/clingen_genes.xlsx`: ClinGen definitive autosomal dominant disease genes. Per-(gene, disease) `Include pLOF=YES` controls non-ClinVar pLOF inclusion.
- `clinvar/inputs/ttn_exons_grch38.tsv`: CardioDB GRCh38 *TTN* cardiac exon percentage spliced in (PSI) coordinates used to restrict *TTN* P/LP and pLOF variants to high-PSI (≥90%, ±2 bp) exons.
- MSM: `msm/variants/msm_filtered.snplist`, `msm/variants/msm_filtered_gene_map.txt`, and `msm/genetics/genetic_cohort.parquet`
- AoU: `variants/vat_exome.tsv` and `aou/genetics/genetic_cohort.parquet`

## Step 0: Extract ClinVar Disease Subset

```bash
python3 clinvar/0_extract_clinvar_variants.py \
  --vcf clinvar/inputs/clinvar.vcf \
  --xlsx clinvar/inputs/disease_subset.xlsx \
  --clingen-genes clinvar/inputs/clingen_genes.xlsx \
  --out clinvar/outputs/clinvar_disease_subset.tsv
```

## Step 1: Build VEP Input

The VCF IDs are biobank variant IDs in `CHR:POS:REF:ALT` format. ClinVar `ALLELEID` is retained in INFO for traceability.

MSM:

```bash
python3 clinvar/1_tsv_to_vcf.py \
  --clinvar-tsv clinvar/outputs/clinvar_disease_subset.tsv \
  --clingen-genes clinvar/inputs/clingen_genes.xlsx \
  --snplist msm/variants/msm_filtered.snplist \
  --gene-map msm/variants/msm_filtered_gene_map.txt \
  --out msm/variants/clinvar_msm_vep_input.vcf
```

AoU:

```bash
python3 clinvar/1_tsv_to_vcf_aou.py \
  --clinvar-tsv variants/clinvar_disease_subset.tsv \
  --clingen-genes clinvar/inputs/clingen_genes.xlsx \
  --input-tsv variants/vat_exome.tsv \
  --out variants/clinvar_aou_vep_input.vcf
```

Annotate the Step 1 VCF with Ensembl VEP (`--everything --mane --plugin NMD --plugin LoF,... --af_gnomadg --af_gnomade --tab`) before continuing. Step 2 expects tab-delimited VEP output containing `#Uploaded_variation` and `MANE_SELECT`.

## Step 2: Build Variant Map

MSM:

```bash
python3 clinvar/2_filter_and_prepare_map.py \
  --clinvar clinvar/outputs/clinvar_disease_subset.tsv \
  --clinvar-vcf clinvar/inputs/clinvar.vcf \
  --ttn-exons clinvar/inputs/ttn_exons_grch38.tsv \
  --clingen-genes clinvar/inputs/clingen_genes.xlsx \
  --disease-subset-xlsx clinvar/inputs/disease_subset.xlsx \
  --vep msm/variants/clinvar_msm_vep.txt \
  --out-map msm/variants/msm_variant_map.tsv \
  --out-extract msm/variants/msm_plink_variants.txt \
  --out-a1-allele msm/variants/msm_a1_allele.txt
```

AoU:

```bash
python3 clinvar/2_filter_and_prepare_map.py \
  --clinvar clinvar/outputs/clinvar_disease_subset.tsv \
  --clinvar-vcf clinvar/inputs/clinvar.vcf \
  --ttn-exons clinvar/inputs/ttn_exons_grch38.tsv \
  --clingen-genes clinvar/inputs/clingen_genes.xlsx \
  --disease-subset-xlsx clinvar/inputs/disease_subset.xlsx \
  --vep variants/clinvar_aou_vep.txt \
  --out-map variants/aou_variant_map.tsv \
  --out-extract variants/aou_plink_variants.txt \
  --out-a1-allele variants/aou_a1_allele.txt
```

Step 2 writes:
- `*_variant_map.tsv`: metadata used by the classifier
- `*_plink_variants.txt`: variants to extract/count
- `*_a1_allele.txt`: counted allele for PLINK export

## Step 3: Export Counted Alleles

For MSM PLINK data, export variant-major allele counts with the Step 2 extract and A1 files:

```bash
plink2 --bfile <path/to/cohort_plink_prefix> \
  --extract msm/variants/msm_plink_variants.txt \
  --export Av \
  --export-allele msm/variants/msm_a1_allele.txt \
  --out msm/variants/msm_variant_status
```

The counted allele is ClinVar ALT for ClinVar variants and biobank ALT for non-ClinVar pLOF variants.

For AoU, provide the equivalent sparse counted-allele file at `variants/aou_variant_status.tsv` before Step 5.

## Step 4: Convert MSM PLINK Output To Sparse Format

This writes only nonzero entries as `VAR_ID  SAMPLE_ID  ALT_COUNT`:

```bash
LC_ALL=C awk '
  function dedup_id(id,   i,left,right) {
    for (i=1; i<=length(id); i++) if (substr(id,i,1)=="_") {
      left=substr(id,1,i-1); right=substr(id,i+1)
      if (left==right) return left
    }
    return id
  }
  NR==1 {
    start=7
    for(i=start;i<=NF;i++) sid[i]=dedup_id($i)
    next
  }
  {
    var = $2
    for(i=start;i<=NF;i++) if(($i+0)>0) print var "\t" sid[i] "\t" $i
  }
' msm/variants/msm_variant_status.traw > msm/variants/msm_variant_status.tsv
```

## Step 5: Classify Participants

MSM:

```bash
python3 clinvar/3_classify_biobank_carriers.py \
  --dataset msm \
  --sparse msm/variants/msm_variant_status.tsv \
  --variant-map msm/variants/msm_variant_map.tsv \
  --cohort-parquet msm/genetics/genetic_cohort.parquet \
  --out msm/genetics/participant_disease_classification.tsv \
  --out-summary msm/genetics
```

AoU:

```bash
python3 clinvar/3_classify_biobank_carriers.py \
  --dataset aou \
  --sparse variants/aou_variant_status.tsv \
  --variant-map variants/aou_variant_map.tsv \
  --cohort-parquet aou/genetics/genetic_cohort.parquet \
  --out variants/participant_disease_classification.tsv \
  --out-summary variants
```

Dataset schemas:
- MSM cohort parquet: `sample_name`, `subject_id`, `genetic_sex`; sparse `SAMPLE_ID` must match `sample_name`.
- AoU cohort parquet: `person_id`, `gender`; sparse `SAMPLE_ID` must match `person_id`.

Classifier outputs:
- `participant_disease_classification.tsv`: one row per participant-disease pair with `GENETIC_STATUS`, `PATHOGENICITY_CLASS`, `PLP_VARIANTS`, `PLP_CONSEQUENCES`, and `PLP_GENES`
- `carrier_summary.xlsx`: per-disease participant counts by pathogenicity class
- `variant_summary.xlsx`: per-disease observed variant counts, with PLP split into ClinVar and pLOF

## Filtering And Classification Behavior

Variant map filtering (shared curation rules in `clinvar/curation_rules.py`):
- ClinVar rows require `--min-stars 2` by default, no conflicting classification, and max gnomAD MAF `< 0.001`.
- ClinVar rows are limited to genes listed for the matched disease in `clingen_genes.xlsx`.
- Non-ClinVar pLOF candidate rows require a candidate LOF consequence on a `MANE_SELECT` transcript in a disease-gene pair with `Include pLOF=YES`, `LOFTEE=HC`, max gnomAD MAF `< 0.001`, no `NMD_escaping_variant`, and absence from `clinvar.vcf`. ClinVar `CONSEQUENCE_CATEGORY` and `LOFTEE` annotations are likewise evaluated on `MANE_SELECT` transcripts.
- Gene-specific curation rules restrict *TTN* P/LP and pLOF variants to cardiac exons with PSI ≥90% (±2 bp), restrict *EPCAM* variants to deletions ≥50 bp, and exclude recessive-only *VWF* type 2N and type 3 ClinVar entries.
- Step 2 uses `disease_subset.xlsx` only to keep disease labels canonical between ClinVar rows and pLOF-only rows.
- Candidate LOF consequences are `stop_gained`, `frameshift_variant`, `splice_acceptor_variant`, and `splice_donor_variant`.
- MAF is computed as `min(AF, 1 - AF)`.

Classifier behavior:
- All retained variants are treated as autosomal dominant because `clingen_genes.xlsx` is prefiltered to AD genes.
- Non-ClinVar pLOF rows leave `CLNSIG` blank in the map. The classifier labels retained HC pLOF rows as PLP internally using `SOURCE=lof`, `LOFTEE=HC`, and `CONSEQUENCE_CATEGORY=lof`.
- `PATHOGENICITY_CLASS` values are `plp`, `vus`, `blb`, `other`, and `none`.
- ALT carriers for retained variants have `GENETIC_STATUS=affected`; use `PATHOGENICITY_CLASS` to distinguish PLP, VUS, B/LB, and other variants.
- By default, variants with observed counted-allele frequency `> 0.001` in the sparse file are excluded by `--max-observed-af`.
- Paired non-ClinVar pLOF indels within 10 bp in the same participant and gene whose combined length restores the reading frame are excluded.

Allele orientation:
- The map allows flipped REF/ALT for SNVs only and records `FLIPPED=1`; flipped indels are skipped.
- `--export-allele` makes PLINK count the allele expected by the variant map.
