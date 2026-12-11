import argparse
import csv
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import pandas as pd

from curation_rules import (
    DEFAULT_CLINVAR_VCF_PATH,
    DEFAULT_TTN_EXONS_PATH,
    is_epcam_non_deletion,
    is_in_ttn_high_psi,
    is_plp_clnsig,
    is_recessive_only_vwf,
    load_clinvar_vcf_keys_for_targets,
    load_ttn_high_psi_intervals,
)

# Candidate consequences are screened first; non-ClinVar pLOF retention also
# requires LOFTEE=HC and ClinGen Include pLOF=YES.
LOF_CONSEQUENCES = {
    "stop_gained",
    "frameshift_variant",
    "splice_acceptor_variant",
    "splice_donor_variant",
}

MISSENSE_CONSEQUENCES = {
    "missense_variant",
}

REVIEW_STATUS_STARS = {
    "practice_guideline": 4,
    "reviewed_by_expert_panel": 3,
    "criteria_provided,_multiple_submitters,_no_conflicts": 2,
    "criteria_provided,_single_submitter": 1,
}


@dataclass
class ClinvarRow:
    row: dict


@dataclass
class GeneMeta:
    conditions: set[str] = field(default_factory=set)
    diseases: set[str] = field(default_factory=set)
    plof_conditions: set[str] = field(default_factory=set)
    plof_diseases: set[str] = field(default_factory=set)

    @property
    def include_plof(self) -> bool:
        return bool(self.plof_conditions)


@dataclass
class ManeTranscriptAnnotation:
    has_lof: bool = False
    has_missense: bool = False
    nmd_escaping: bool = False
    loftee: str = ""


@dataclass
class VepVariantSummary:
    chrom: str = ""
    pos: str = ""
    ref: str = ""
    alt: str = ""
    max_maf: float = 0.0
    mane_by_gene: dict[str, ManeTranscriptAnnotation] = field(default_factory=dict)
    has_any_non_mane_lof: bool = False


@dataclass
class FilterStats:
    total_variants: int = 0
    clinvar_seen: int = 0
    clinvar_kept: int = 0
    lof_seen: int = 0
    lof_kept: int = 0
    filtered_missing_clinvar: int = 0
    filtered_review: int = 0
    filtered_conflicting: int = 0
    filtered_maf: int = 0
    filtered_non_lof: int = 0
    filtered_lof_non_mane: int = 0
    filtered_lof_no_gene: int = 0
    filtered_lof_no_plof: int = 0
    filtered_loftee: int = 0
    filtered_lof_nmd: int = 0
    filtered_lof_in_clinvar: int = 0
    filtered_curation_rule: int = 0
    mane_genes_seen: set[str] = field(default_factory=set)


def norm_chrom(chrom: str) -> str:
    chrom = chrom.strip()
    if chrom.lower().startswith("chr"):
        chrom = chrom[3:]
    return chrom


def norm_allele(allele: str) -> str:
    return allele.strip().upper()


def parse_float(value: str | None) -> float | None:
    if value is None:
        return None
    text = value.strip()
    if text in {"", "-", ".", "NA", "na"}:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def review_status_to_stars(value: str | None) -> int:
    if not value:
        return 0
    lowered = value.lower()
    stars = 0
    for key, rating in REVIEW_STATUS_STARS.items():
        if key in lowered:
            stars = max(stars, rating)
    return stars


def has_conflicting_value(value: str | None) -> bool:
    if not value:
        return False
    return "conflicting" in value.lower()


def parse_location(value: str | None) -> tuple[str, str]:
    if not value:
        return "", ""
    text = value.strip()
    if not text:
        return "", ""
    if ":" not in text:
        return norm_chrom(text), ""
    chrom, pos = text.split(":", 1)
    pos = pos.split("-")[0]
    return norm_chrom(chrom), pos


def consequence_has_any(consequence_field: str | None, allowed: set[str]) -> bool:
    if not consequence_field or consequence_field == "-":
        return False
    for consequence in consequence_field.replace(",", "&").split("&"):
        if consequence in allowed:
            return True
    return False


def split_genes(value: str | None) -> set[str]:
    if not value:
        return set()
    text = value.strip()
    if not text or text in {".", "-"}:
        return set()
    tokens: set[str] = set()
    for part in text.replace("|", ";").replace(",", ";").split(";"):
        part = part.strip()
        if not part:
            continue
        for token in part.split():
            token = token.strip()
            if token:
                tokens.add(token)
    return tokens


def split_pipe(value: str | None) -> set[str]:
    if not value:
        return set()
    return {v.strip() for v in value.split("|") if v.strip()}


def normalize_condition(value: object) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return " ".join(str(value).strip().lower().split())


def is_yes(value: object) -> bool:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return False
    return str(value).strip().upper() in {"Y", "YES", "TRUE", "1"}


def load_condition_labels(path: Path) -> dict[str, str]:
    if not path.exists():
        raise FileNotFoundError(f"Disease subset workbook not found: {path}")
    df = pd.read_excel(path)
    if "Condition" not in df.columns:
        raise ValueError("Disease subset workbook missing column: Condition")

    labels: dict[str, str] = {}
    for value in df["Condition"]:
        label = str(value).strip()
        key = normalize_condition(label)
        if key and label and label.lower() != "nan":
            labels.setdefault(key, label)
    return labels


def load_clingen_gene_meta(path: Path, condition_labels: dict[str, str]) -> dict[str, GeneMeta]:
    if not path.exists():
        raise FileNotFoundError(f"ClinGen gene workbook not found: {path}")
    df = pd.read_excel(path)
    required = {"Disease", "Gene", "ClinGen curated disease", "Include pLOF"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"ClinGen gene workbook missing columns: {', '.join(sorted(missing))}")

    gene_meta: dict[str, GeneMeta] = {}
    for _, row in df.iterrows():
        gene = str(row.get("Gene", "")).strip()
        raw_condition = str(row.get("Disease", "")).strip()
        condition = condition_labels.get(normalize_condition(raw_condition), raw_condition)
        if not gene or not condition:
            continue
        meta = gene_meta.setdefault(gene, GeneMeta())
        meta.conditions.add(condition)
        curated = str(row.get("ClinGen curated disease", "")).strip()
        if curated and curated.lower() != "nan":
            meta.diseases.add(curated)
        if is_yes(row.get("Include pLOF")):
            meta.plof_conditions.add(condition)
            if curated and curated.lower() != "nan":
                meta.plof_diseases.add(curated)
    return gene_meta

VariantKey = Tuple[str, str, str, str]


def parse_var_id(var_id: str) -> Optional[VariantKey]:
    parts = var_id.split(":")
    if len(parts) < 4:
        return None
    chrom = parts[0]
    pos = parts[1]
    ref = parts[2]
    alt = ":".join(parts[3:])
    if not (chrom and pos and ref and alt):
        return None
    return chrom, pos, ref, alt


def variant_key(chrom: str, pos: str, ref: str, alt: str) -> VariantKey:
    return (
        norm_chrom(chrom),
        pos.strip(),
        norm_allele(ref),
        norm_allele(alt),
    )


def split_sources(value: str | None) -> set[str]:
    if not value:
        return set()
    text = value.replace(",", "|")
    return {v.strip() for v in text.split("|") if v.strip()}


def collapse_loftee(values: set[str]) -> str:
    if "HC" in values:
        return "HC"
    if "LC" in values:
        return "LC"
    return ""


@dataclass
class VariantAgg:
    chrom: str
    pos: str
    ref: str
    alt: str
    biobank_id: str
    flipped: bool
    sources: set[str] = field(default_factory=set)
    matched_conditions: set[str] = field(default_factory=set)
    disease_names: set[str] = field(default_factory=set)
    clnsig: set[str] = field(default_factory=set)
    loftee: set[str] = field(default_factory=set)
    allele_ids: set[str] = field(default_factory=set)
    genes: set[str] = field(default_factory=set)
    consequence_category: set[str] = field(default_factory=set)


@dataclass
class VariantMapResult:
    rows_loaded: int
    variants_matched: int
    missing_matches: int
    conflict_counter: Dict[str, int]
    out_map: Path
    out_extract: Path
    out_a1: Path


def chrom_sort_key(chrom: str) -> tuple[int, int | str]:
    chrom_upper = chrom.upper()
    if chrom_upper.isdigit():
        return 0, int(chrom_upper)
    order = {"X": 23, "Y": 24, "M": 25, "MT": 25}
    if chrom_upper in order:
        return 1, order[chrom_upper]
    return 2, chrom_upper


def load_vep_biobank_map(path: Path) -> Dict[VariantKey, set[str]]:
    mapping: Dict[VariantKey, set[str]] = {}
    seen_ids: set[str] = set()
    with open(path, "r", encoding="utf-8") as handle:
        header_line: list[str] | None = None
        for line in handle:
            if line.startswith("#Uploaded_variation"):
                header_line = line.lstrip("#").rstrip("\n").split("\t")
                break
        if header_line is None:
            raise ValueError("VEP header not found (expected #Uploaded_variation line).")
        index = {name: idx for idx, name in enumerate(header_line)}
        if "Uploaded_variation" not in index:
            raise ValueError("VEP output missing required column: Uploaded_variation")
        uploaded_idx = index["Uploaded_variation"]

        reader = csv.reader(handle, delimiter="\t")
        for fields in reader:
            if not fields:
                continue
            if fields[0].startswith("#"):
                continue
            if len(fields) <= uploaded_idx:
                continue
            biobank_id = fields[uploaded_idx].strip()
            if not biobank_id or biobank_id in seen_ids:
                continue
            seen_ids.add(biobank_id)

            parsed = parse_var_id(biobank_id)
            if not parsed:
                continue
            key = variant_key(*parsed)
            mapping.setdefault(key, set()).add(biobank_id)

    return mapping


def add_row_to_agg(
    agg: Dict[str, VariantAgg],
    row: dict,
    biobank_id: str,
    flipped: bool,
    conflict_counter: Dict[str, int],
) -> None:
    chrom = norm_chrom(row.get("CHROM", ""))
    pos = row.get("POS", "").strip()
    ref = norm_allele(row.get("REF", ""))
    alt = norm_allele(row.get("ALT", ""))

    entry = agg.get(biobank_id)
    if entry is None:
        entry = VariantAgg(
            chrom=chrom,
            pos=pos,
            ref=ref,
            alt=alt,
            biobank_id=biobank_id,
            flipped=flipped,
        )
        agg[biobank_id] = entry
    else:
        if entry.flipped != flipped:
            conflict_counter["flip"] += 1
            entry.flipped = entry.flipped or flipped
        if entry.alt and alt and entry.alt != alt:
            conflict_counter["alt"] += 1

    entry.sources.update(split_sources(row.get("SOURCE")))
    entry.matched_conditions.update(split_pipe(row.get("MATCHED_CONDITION")))
    entry.disease_names.update(split_pipe(row.get("DISEASE_NAME")))
    entry.clnsig.update(split_pipe(row.get("CLNSIG")))
    entry.loftee.update(split_pipe(row.get("LOFTEE")))
    entry.allele_ids.update(split_pipe(row.get("ALLELEID")))
    entry.genes.update(split_pipe(row.get("GENE")))
    entry.consequence_category.update(split_pipe(row.get("CONSEQUENCE_CATEGORY")))


def aggregate_rows_by_biobank(
    rows: Iterable[dict],
) -> tuple[Dict[str, VariantAgg], Dict[str, int], int]:
    agg: Dict[str, VariantAgg] = {}
    conflict_counter: Dict[str, int] = defaultdict(int)
    missing_matches = 0

    for row in rows:
        biobank_id = (row.get("BIOBANK_ID") or "").strip()
        if not biobank_id:
            missing_matches += 1
            continue
        flipped = str(row.get("FLIPPED", "")).strip() in {"1", "true", "True"}
        add_row_to_agg(agg, row, biobank_id, flipped, conflict_counter)

    return agg, conflict_counter, missing_matches


def write_variant_outputs(
    agg: Dict[str, VariantAgg],
    out_map: Path,
    out_extract: Path,
    out_a1: Path,
    conflict_counter: Dict[str, int],
) -> None:
    out_map.parent.mkdir(parents=True, exist_ok=True)
    out_extract.parent.mkdir(parents=True, exist_ok=True)
    out_a1.parent.mkdir(parents=True, exist_ok=True)

    with open(out_map, "w", newline="", encoding="utf-8") as out_handle:
        writer = csv.writer(out_handle, delimiter="\t")
        writer.writerow(
            [
                "BIOBANK_ID",
                "CHROM",
                "POS",
                "CLINVAR_REF",
                "CLINVAR_ALT",
                "FLIPPED",
                "SOURCE",
                "MATCHED_CONDITION",
                "DISEASE_NAME",
                "CLNSIG",
                "LOFTEE",
                "ALLELEID",
                "GENE",
                "CONSEQUENCE_CATEGORY",
            ]
        )
        for entry in sorted(agg.values(), key=lambda x: (chrom_sort_key(x.chrom), int(x.pos), x.biobank_id)):
            writer.writerow(
                [
                    entry.biobank_id,
                    entry.chrom,
                    entry.pos,
                    entry.ref,
                    entry.alt,
                    "1" if entry.flipped else "0",
                    "|".join(sorted(entry.sources)),
                    "|".join(sorted(entry.matched_conditions)),
                    "|".join(sorted(entry.disease_names)),
                    "|".join(sorted(entry.clnsig)),
                    collapse_loftee(entry.loftee),
                    "|".join(sorted(entry.allele_ids)),
                    "|".join(sorted(entry.genes)),
                    "|".join(sorted(entry.consequence_category)),
                ]
            )

    a1_map: Dict[str, str] = {}
    for entry in agg.values():
        if entry.biobank_id not in a1_map:
            a1_map[entry.biobank_id] = entry.alt
        elif entry.alt and a1_map[entry.biobank_id] != entry.alt:
            conflict_counter["a1"] += 1

    with open(out_extract, "w", encoding="utf-8") as out_handle:
        for var_id in sorted(a1_map):
            out_handle.write(f"{var_id}\n")

    with open(out_a1, "w", encoding="utf-8") as out_handle:
        for var_id, alt in sorted(a1_map.items()):
            out_handle.write(f"{var_id}\t{alt}\n")


def prepare_variant_map_from_rows(
    rows: Iterable[dict],
    out_map: Path,
    out_extract: Path,
    out_a1: Path,
) -> VariantMapResult:
    rows_list = list(rows)
    if not rows_list:
        raise ValueError("No variants loaded from filtered rows. Check inputs.")

    agg, conflict_counter, missing_matches = aggregate_rows_by_biobank(rows_list)
    write_variant_outputs(agg, out_map, out_extract, out_a1, conflict_counter)

    return VariantMapResult(
        rows_loaded=len(rows_list),
        variants_matched=len(agg),
        missing_matches=missing_matches,
        conflict_counter=dict(conflict_counter),
        out_map=out_map,
        out_extract=out_extract,
        out_a1=out_a1,
    )


def print_variant_map_summary(result: VariantMapResult) -> None:
    print(f"Filtered variants loaded: {result.rows_loaded}")
    print(f"Variants matched to BIOBANK_ID: {result.variants_matched}")
    print(f"Rows without BIOBANK_ID: {result.missing_matches}")
    if result.conflict_counter:
        print(f"Conflicts detected: {result.conflict_counter}")
    print(f"Unique variants written: {result.out_extract}")
    print(f"Variant map written: {result.out_map}")
    print(f"A1-allele file written: {result.out_a1}")


def load_clinvar_rows(path: Path) -> tuple[list[ClinvarRow], list[str]]:
    clinvar_rows: list[ClinvarRow] = []

    with open(path, "r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames is None:
            raise ValueError("ClinVar TSV appears to be missing a header.")
        header = list(reader.fieldnames)

        for row in reader:
            clinvar_rows.append(ClinvarRow(dict(row)))

    return clinvar_rows, header


def index_clinvar_by_biobank(
    clinvar_rows: Iterable[ClinvarRow],
    biobank_map: Dict[VariantKey, set[str]],
) -> tuple[Dict[str, list[dict]], int]:
    mapping: Dict[str, list[dict]] = defaultdict(list)
    missing = 0

    for clinvar in clinvar_rows:
        row = clinvar.row
        chrom = row.get("CHROM", "").strip()
        pos = row.get("POS", "").strip()
        ref = norm_allele(row.get("REF", ""))
        alt_field = row.get("ALT", "").strip()
        if not (chrom and pos and ref and alt_field):
            continue
        for alt_raw in alt_field.split(","):
            alt = norm_allele(alt_raw.strip())
            if not alt:
                continue
            key = variant_key(chrom, pos, ref, alt)
            exact_ids = biobank_map.get(key, set())
            flipped = False
            if exact_ids:
                target_ids = exact_ids
            else:
                if len(key[2]) == 1 and len(key[3]) == 1:
                    flipped_key = (key[0], key[1], key[3], key[2])
                    target_ids = biobank_map.get(flipped_key, set())
                    if target_ids:
                        flipped = True
                    else:
                        target_ids = set()
                else:
                    target_ids = set()
            if not target_ids:
                missing += 1
                continue
            for biobank_id in target_ids:
                row_copy = dict(row)
                row_copy["CHROM"] = norm_chrom(chrom)
                row_copy["POS"] = pos
                row_copy["REF"] = ref
                row_copy["ALT"] = alt
                row_copy["BIOBANK_ID"] = biobank_id
                row_copy["FLIPPED"] = "1" if flipped else "0"
                mapping[biobank_id].append(row_copy)

    return mapping, missing


def update_maf(summary: VepVariantSummary, value: float) -> None:
    if value < 0 or value > 1:
        return
    maf = value if value <= 0.5 else 1.0 - value
    if maf > summary.max_maf:
        summary.max_maf = maf


def update_annotation_loftee(ann: ManeTranscriptAnnotation, value: str) -> None:
    if value == "HC":
        ann.loftee = "HC"
    elif value == "LC" and ann.loftee != "HC":
        ann.loftee = "LC"


def build_clinvar_row(
    clinvar_row: dict,
    summary: VepVariantSummary,
    fieldnames: list[str],
) -> dict:
    row = dict(clinvar_row)
    row["SOURCE"] = "clinvar"
    row_genes = split_genes(clinvar_row.get("GENE"))
    matched_anns = [
        summary.mane_by_gene[g]
        for g in row_genes
        if g in summary.mane_by_gene
    ]
    if not matched_anns:
        matched_anns = list(summary.mane_by_gene.values())

    loftee_vals = {ann.loftee for ann in matched_anns if ann.loftee}
    row["LOFTEE"] = collapse_loftee(loftee_vals)
    if any(ann.has_lof for ann in matched_anns):
        row["CONSEQUENCE_CATEGORY"] = "lof"
    elif any(ann.has_missense for ann in matched_anns):
        row["CONSEQUENCE_CATEGORY"] = "missense"
    else:
        row["CONSEQUENCE_CATEGORY"] = "other"
    for name in fieldnames:
        row.setdefault(name, "")
    return row


def build_lof_row(
    summary: VepVariantSummary,
    plof_genes: set[str],
    gene_meta: dict[str, GeneMeta],
    fieldnames: list[str],
) -> dict | None:
    genes = {g for g in plof_genes if g in gene_meta and gene_meta[g].include_plof}
    if not genes:
        return None

    diseases: set[str] = set()
    conditions: set[str] = set()
    for gene in genes:
        meta = gene_meta[gene]
        diseases.update(meta.plof_diseases or meta.diseases)
        conditions.update(meta.plof_conditions)

    row = {name: "" for name in fieldnames}
    row.update(
        {
            "CHROM": summary.chrom,
            "POS": summary.pos,
            "REF": summary.ref,
            "ALT": summary.alt,
            "ALLELEID": "",
            "CLNVC": "LOF",
            "CLNSIG": "",
            "CLNREVSTAT": "",
            "GENE": "|".join(sorted(genes)),
            "DISEASE_NAME": "|".join(sorted(diseases)),
            "MATCHED_CONDITION": "|".join(sorted(conditions)),
            "SOURCE": "lof",
            "LOFTEE": "HC",
            "CONSEQUENCE_CATEGORY": "lof",
        }
    )
    return row


def row_has_clingen_condition_gene(row: dict, gene_meta: dict[str, GeneMeta]) -> bool:
    genes = split_genes(row.get("GENE"))
    conditions = {normalize_condition(c) for c in split_pipe(row.get("MATCHED_CONDITION"))}
    if not genes or not conditions:
        return False

    for gene in genes:
        meta = gene_meta.get(gene)
        if meta is None:
            continue
        meta_conditions = {normalize_condition(c) for c in meta.conditions}
        if conditions & meta_conditions:
            return True
    return False


def filter_variants(
    clinvar_path: Path,
    clingen_genes_path: Path,
    disease_subset_path: Path,
    vep_path: Path,
    biobank_map: Dict[VariantKey, set[str]],
    max_maf: float,
    min_stars: int,
    clinvar_vcf_path: Path | None = None,
    ttn_exons_path: Path | None = None,
    include_mane_plus_clinical: bool = False,
) -> tuple[list[dict], FilterStats]:
    condition_labels = load_condition_labels(disease_subset_path)
    gene_meta = load_clingen_gene_meta(clingen_genes_path, condition_labels)
    clinvar_rows, header = load_clinvar_rows(clinvar_path)
    header.extend(["SOURCE", "LOFTEE", "CONSEQUENCE_CATEGORY"])
    clinvar_rows = [
        row
        for row in clinvar_rows
        if row_has_clingen_condition_gene(row.row, gene_meta)
    ]
    clinvar_by_biobank, missing_clinvar = index_clinvar_by_biobank(
        clinvar_rows,
        biobank_map,
    )
    all_clinvar_keys: set[tuple[str, str, str, str]] = set()
    if clinvar_vcf_path is not None:
        if not clinvar_vcf_path.exists():
            raise FileNotFoundError(f"ClinVar VCF not found: {clinvar_vcf_path}")
        all_clinvar_keys = load_clinvar_vcf_keys_for_targets(
            clinvar_vcf_path,
            set(biobank_map.keys()),
        )
    ttn_hi_intervals: list[tuple[int, int]] = []
    if ttn_exons_path is not None:
        if not ttn_exons_path.exists():
            raise FileNotFoundError(f"TTN high-PSI exon table not found: {ttn_exons_path}")
        ttn_hi_intervals = load_ttn_high_psi_intervals(ttn_exons_path)

    stats = FilterStats()
    stats.filtered_missing_clinvar += missing_clinvar

    rows_out: list[dict] = []
    def record_row(row: dict) -> None:
        rows_out.append(row)

    with open(vep_path, "r", encoding="utf-8") as handle:
        header_line: list[str] | None = None
        for line in handle:
            if line.startswith("#Uploaded_variation"):
                header_line = line.lstrip("#").rstrip("\n").split("\t")
                break
        if header_line is None:
            raise ValueError("VEP header not found (expected #Uploaded_variation line).")

        index = {name: idx for idx, name in enumerate(header_line)}
        required = [
            "Uploaded_variation",
            "Location",
            "Allele",
            "REF_ALLELE",
            "Consequence",
            "SYMBOL",
            "MANE_SELECT",
        ]
        missing = [name for name in required if name not in index]
        if missing:
            raise ValueError(f"VEP output missing required columns: {', '.join(missing)}")

        uploaded_idx = index["Uploaded_variation"]
        location_idx = index["Location"]
        allele_idx = index["Allele"]
        ref_idx = index["REF_ALLELE"]
        consequence_idx = index["Consequence"]
        symbol_idx = index["SYMBOL"]
        mane_select_idx = index["MANE_SELECT"]
        mane_plus_idx = index.get("MANE_PLUS_CLINICAL")
        nmd_idx = index.get("NMD")
        loftee_idx = None
        for key in ("LoF", "LOF", "LoFTEE", "LOFTEE"):
            if key in index:
                loftee_idx = index[key]
                break

        gnomad_indices = [
            idx
            for idx, name in enumerate(header_line)
            if name.startswith("gnomADe_") or name.startswith("gnomADg_")
        ]

        reader = csv.reader(handle, delimiter="\t")
        current_id: str | None = None
        summary: VepVariantSummary | None = None

        def finalize_variant(var_id: str, summary_obj: VepVariantSummary) -> None:
            stats.total_variants += 1
            clinvar_rows_for_id = clinvar_by_biobank.get(var_id, [])
            if clinvar_rows_for_id:
                stats.clinvar_seen += 1
                kept_any = False
                for clinvar_row in clinvar_rows_for_id:
                    review_status = clinvar_row.get("CLNREVSTAT")
                    if (
                        has_conflicting_value(review_status)
                        or has_conflicting_value(clinvar_row.get("CLNSIG"))
                    ):
                        stats.filtered_conflicting += 1
                        continue
                    stars = review_status_to_stars(review_status)
                    if stars < min_stars:
                        stats.filtered_review += 1
                        continue
                    if summary_obj.max_maf >= max_maf:
                        stats.filtered_maf += 1
                        continue
                    row_genes = split_genes(clinvar_row.get("GENE"))
                    if is_epcam_non_deletion(
                        row_genes,
                        clinvar_row.get("REF", ""),
                        clinvar_row.get("ALT", ""),
                    ):
                        stats.filtered_curation_rule += 1
                        continue
                    if is_recessive_only_vwf(row_genes, "clinvar", clinvar_row.get("DISEASE_NAME")):
                        stats.filtered_curation_rule += 1
                        continue
                    if (
                        "TTN" in row_genes
                        and is_plp_clnsig(clinvar_row.get("CLNSIG"))
                        and ttn_hi_intervals
                        and not is_in_ttn_high_psi(
                            clinvar_row.get("CHROM", ""),
                            clinvar_row.get("POS", ""),
                            clinvar_row.get("REF", ""),
                            ttn_hi_intervals,
                        )
                    ):
                        stats.filtered_curation_rule += 1
                        continue
                    row = build_clinvar_row(clinvar_row, summary_obj, header)
                    row["BIOBANK_ID"] = var_id
                    row["FLIPPED"] = clinvar_row.get("FLIPPED", "0")
                    record_row(row)
                    stats.clinvar_kept += 1
                    kept_any = True
                if kept_any:
                    return
                return

            stats.lof_seen += 1
            if all_clinvar_keys:
                vkey = (summary_obj.chrom, summary_obj.pos, summary_obj.ref, summary_obj.alt)
                flipped_vkey = (
                    (summary_obj.chrom, summary_obj.pos, summary_obj.alt, summary_obj.ref)
                    if len(summary_obj.ref) == 1 and len(summary_obj.alt) == 1
                    else None
                )
                if vkey in all_clinvar_keys or (flipped_vkey is not None and flipped_vkey in all_clinvar_keys):
                    stats.filtered_lof_in_clinvar += 1
                    return
            mane_lof_genes = {
                gene
                for gene, ann in summary_obj.mane_by_gene.items()
                if ann.has_lof
            }
            if not mane_lof_genes:
                if summary_obj.has_any_non_mane_lof:
                    stats.filtered_lof_non_mane += 1
                else:
                    stats.filtered_non_lof += 1
                return
            mapped_genes = {g for g in mane_lof_genes if g in gene_meta}
            if not mapped_genes:
                stats.filtered_lof_no_gene += 1
                return
            plof_genes = {g for g in mapped_genes if gene_meta[g].include_plof}
            if not plof_genes:
                stats.filtered_lof_no_plof += 1
                return
            non_nmd_genes = {
                g for g in plof_genes if not summary_obj.mane_by_gene[g].nmd_escaping
            }
            if not non_nmd_genes:
                stats.filtered_lof_nmd += 1
                return
            hc_genes = {
                g for g in non_nmd_genes if summary_obj.mane_by_gene[g].loftee == "HC"
            }
            if not hc_genes:
                stats.filtered_loftee += 1
                return
            if summary_obj.max_maf >= max_maf:
                stats.filtered_maf += 1
                return
            if "TTN" in hc_genes and ttn_hi_intervals and not is_in_ttn_high_psi(
                summary_obj.chrom,
                summary_obj.pos,
                summary_obj.ref,
                ttn_hi_intervals,
            ):
                hc_genes = hc_genes - {"TTN"}
                if not hc_genes:
                    stats.filtered_curation_rule += 1
                    return
            row = build_lof_row(summary_obj, hc_genes, gene_meta, header)
            if row is None:
                stats.filtered_lof_no_gene += 1
                return
            row["BIOBANK_ID"] = var_id
            row["FLIPPED"] = "0"
            record_row(row)
            stats.lof_kept += 1

        for fields in reader:
            if not fields:
                continue
            if fields[0].startswith("#"):
                continue
            if len(fields) <= uploaded_idx:
                continue

            var_id = fields[uploaded_idx]
            if not var_id:
                continue

            if current_id is None:
                current_id = var_id
                summary = VepVariantSummary()
                parsed = parse_var_id(var_id)
                if parsed:
                    summary.chrom = norm_chrom(parsed[0])
                    summary.pos = parsed[1].strip()
                    summary.ref = norm_allele(parsed[2])
                    summary.alt = norm_allele(parsed[3])
            elif var_id != current_id:
                if summary is not None:
                    finalize_variant(current_id, summary)
                current_id = var_id
                summary = VepVariantSummary()
                parsed = parse_var_id(var_id)
                if parsed:
                    summary.chrom = norm_chrom(parsed[0])
                    summary.pos = parsed[1].strip()
                    summary.ref = norm_allele(parsed[2])
                    summary.alt = norm_allele(parsed[3])

            if summary is None:
                continue

            if not summary.chrom or not summary.pos:
                chrom, pos = parse_location(fields[location_idx] if location_idx < len(fields) else "")
                summary.chrom = chrom
                summary.pos = pos

            if not summary.ref:
                ref_val = fields[ref_idx] if ref_idx < len(fields) else ""
                summary.ref = norm_allele(ref_val)
            if not summary.alt:
                alt_val = fields[allele_idx] if allele_idx < len(fields) else ""
                summary.alt = norm_allele(alt_val)

            for idx in gnomad_indices:
                if idx >= len(fields):
                    continue
                value = parse_float(fields[idx])
                if value is None:
                    continue
                update_maf(summary, value)

            consequence_field = fields[consequence_idx] if consequence_idx < len(fields) else ""
            mane_val = (
                fields[mane_select_idx].strip()
                if mane_select_idx < len(fields)
                else ""
            )
            is_mane = bool(mane_val and mane_val not in {"-", "."})
            if not is_mane and include_mane_plus_clinical and mane_plus_idx is not None:
                mane_plus_val = (
                    fields[mane_plus_idx].strip()
                    if mane_plus_idx < len(fields)
                    else ""
                )
                is_mane = bool(mane_plus_val and mane_plus_val not in {"-", "."})

            if not is_mane:
                if consequence_has_any(consequence_field, LOF_CONSEQUENCES):
                    summary.has_any_non_mane_lof = True
                continue

            symbol = (fields[symbol_idx] if symbol_idx < len(fields) else "").strip()
            if not symbol or symbol in {"-", "."}:
                continue
            stats.mane_genes_seen.add(symbol)
            ann = summary.mane_by_gene.setdefault(symbol, ManeTranscriptAnnotation())

            if consequence_has_any(consequence_field, LOF_CONSEQUENCES):
                ann.has_lof = True
            if consequence_has_any(consequence_field, MISSENSE_CONSEQUENCES):
                ann.has_missense = True

            if nmd_idx is not None and nmd_idx < len(fields):
                nmd_value = fields[nmd_idx]
                if "NMD_escaping_variant" in nmd_value:
                    ann.nmd_escaping = True

            if loftee_idx is not None and ann.loftee != "HC" and loftee_idx < len(fields):
                loftee_value = fields[loftee_idx].strip()
                if loftee_value in {"HC", "LC"}:
                    update_annotation_loftee(ann, loftee_value)

        if current_id is not None and summary is not None:
            finalize_variant(current_id, summary)
    print("Filter complete")
    print(f"Total variants processed: {stats.total_variants}")
    print(f"ClinVar variants seen: {stats.clinvar_seen}")
    print(f"ClinVar variants kept: {stats.clinvar_kept}")
    print(f"LOF variants seen (non-ClinVar): {stats.lof_seen}")
    print(f"LOF variants kept: {stats.lof_kept}")
    print(f"Filtered by ClinVar review status < {min_stars}: {stats.filtered_review}")
    print(f"Filtered conflicting ClinVar classifications: {stats.filtered_conflicting}")
    print(f"Filtered by gnomAD max MAF >= {max_maf}: {stats.filtered_maf}")
    print(f"Filtered non-LOF (non-ClinVar): {stats.filtered_non_lof}")
    print(f"Filtered non-MANE-Select LOF (non-ClinVar): {stats.filtered_lof_non_mane}")
    print(f"Filtered LOF without ClinGen gene mapping: {stats.filtered_lof_no_gene}")
    print(f"Filtered LOF in genes without Include pLOF=YES: {stats.filtered_lof_no_plof}")
    print(f"Filtered LOF without LOFTEE=HC: {stats.filtered_loftee}")
    print(f"Filtered LOF with NMD escape: {stats.filtered_lof_nmd}")
    print(f"Filtered LOF already present in ClinVar VCF: {stats.filtered_lof_in_clinvar}")
    print(f"Filtered by gene/mechanism/TTN-PSI curation rules: {stats.filtered_curation_rule}")
    missing_mane_plof = sorted(
        g for g, meta in gene_meta.items() if meta.include_plof and g not in stats.mane_genes_seen
    )
    if missing_mane_plof:
        print(f"WARNING: Include pLOF genes with no MANE_SELECT rows in VEP: {', '.join(missing_mane_plof)}")

    return rows_out, stats


def load_existing_map_snapshot(path: Path) -> dict[str, tuple[str, str, str]]:
    if not path.exists():
        return {}
    snap: dict[str, tuple[str, str, str]] = {}
    with open(path, "r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            vid = (row.get("BIOBANK_ID") or "").strip()
            if vid:
                snap[vid] = (
                    (row.get("SOURCE") or "").strip(),
                    (row.get("GENE") or "").strip(),
                    (row.get("CONSEQUENCE_CATEGORY") or "").strip(),
                )
    return snap


def print_map_diff(
    old_snap: dict[str, tuple[str, str, str]],
    new_map_path: Path,
) -> None:
    if not old_snap:
        return
    new_snap = load_existing_map_snapshot(new_map_path)
    dropped = sorted(set(old_snap) - set(new_snap))
    added = sorted(set(new_snap) - set(old_snap))
    changed_csq = [
        vid for vid in sorted(set(old_snap) & set(new_snap))
        if old_snap[vid][2] != new_snap[vid][2]
    ]
    print("\n--- Diff vs previous variant map ---")
    print(f"Previous unique variants: {len(old_snap)} -> New unique variants: {len(new_snap)}")
    print(f"Dropped variants: {len(dropped)}")
    if dropped:
        by_src_gene: dict[tuple[str, str], int] = defaultdict(int)
        for vid in dropped:
            src, gene, _ = old_snap[vid]
            by_src_gene[(src, gene)] += 1
        for (src, gene), count in sorted(by_src_gene.items(), key=lambda x: (-x[1], x[0])):
            print(f"  dropped [{src}] {gene}: {count}")
    print(f"Added variants: {len(added)}")
    if added:
        by_src_gene = defaultdict(int)
        for vid in added:
            src, gene, _ = new_snap[vid]
            by_src_gene[(src, gene)] += 1
        for (src, gene), count in sorted(by_src_gene.items(), key=lambda x: (-x[1], x[0])):
            print(f"  added [{src}] {gene}: {count}")
        print("NOTE: Added variants > 0 -> re-run Step 3/4 genotype export before Step 5.")
    else:
        print("NOTE: Added variants == 0 -> existing sparse variant_status.tsv already covers all retained variants.")
    print(f"Changed CONSEQUENCE_CATEGORY: {len(changed_csq)}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Filter ClinVar + biobank VEP output to: (1) ClinVar variants of any CLNSIG class "
            "with >= min stars, no conflicting classification, and gnomAD MAF < threshold, "
            "and (2) non-ClinVar pLOF variants in ClinGen Include pLOF genes with LOFTEE=HC "
            "and gnomAD MAF < threshold, then build the plink variant map outputs."
        )
    )
    parser.add_argument("--clinvar", default="clinvar/outputs/clinvar_disease_subset.tsv")
    parser.add_argument("--clinvar-vcf", default=str(DEFAULT_CLINVAR_VCF_PATH))
    parser.add_argument("--ttn-exons", default=str(DEFAULT_TTN_EXONS_PATH))
    parser.add_argument("--clingen-genes", default="clinvar/inputs/clingen_genes.xlsx")
    parser.add_argument("--disease-subset-xlsx", default="clinvar/inputs/disease_subset.xlsx")
    parser.add_argument("--vep", default="msm/variants/clinvar_msm_vep.txt")
    parser.add_argument("--max-maf", type=float, default=0.001)
    parser.add_argument(
        "--min-stars",
        type=int,
        default=2,
        help=(
            "Minimum ClinVar review-status stars for all ClinVar rows. Conflicting "
            "classifications are always excluded."
        ),
    )
    parser.add_argument(
        "--include-mane-plus-clinical",
        action="store_true",
        help="Also accept MANE_PLUS_CLINICAL transcripts in addition to MANE_SELECT.",
    )
    parser.add_argument(
        "--compare-map",
        default=None,
        help="Optional existing *_variant_map.tsv to diff against (defaults to --out-map if it exists).",
    )
    parser.add_argument(
        "--out-map", default="clinvar/outputs/variant_map.tsv"
    )
    parser.add_argument("--out-extract", default="clinvar/outputs/plink_variants.txt")
    parser.add_argument("--out-a1-allele", default="clinvar/outputs/a1_allele.txt")
    args = parser.parse_args()

    compare_path = Path(args.compare_map) if args.compare_map else Path(args.out_map)
    old_snap = load_existing_map_snapshot(compare_path)

    biobank_map = load_vep_biobank_map(Path(args.vep))
    rows, _stats = filter_variants(
        Path(args.clinvar),
        Path(args.clingen_genes),
        Path(args.disease_subset_xlsx),
        Path(args.vep),
        biobank_map,
        args.max_maf,
        args.min_stars,
        clinvar_vcf_path=Path(args.clinvar_vcf) if args.clinvar_vcf else None,
        ttn_exons_path=Path(args.ttn_exons) if args.ttn_exons else None,
        include_mane_plus_clinical=args.include_mane_plus_clinical,
    )

    if not rows:
        raise SystemExit("No filtered variants available to map. Check inputs.")
    result = prepare_variant_map_from_rows(
        rows,
        Path(args.out_map),
        Path(args.out_extract),
        Path(args.out_a1_allele),
    )
    print_variant_map_summary(result)
    print_map_diff(old_snap, Path(args.out_map))


if __name__ == "__main__":
    main()
