"""Shared variant curation rules used by Step 2 and post-filter workflows."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import pandas as pd

DEFAULT_TTN_EXONS_PATH = Path(__file__).resolve().parent / "inputs" / "ttn_exons_grch38.tsv"
DEFAULT_CLINVAR_VCF_PATH = Path(__file__).resolve().parent / "inputs" / "clinvar.vcf"
DEFAULT_CLINGEN_PATH = Path(__file__).resolve().parent / "inputs" / "clingen_genes.xlsx"

MIN_TTN_PSI = 90.0
TTN_SPLICE_PAD_BP = 2
EPCAM_MIN_DELETION_BP = 50


def normalize_condition(value: object) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return " ".join(str(value).strip().lower().split())


def norm_chrom(chrom: object) -> str:
    text = str(chrom).strip()
    if text.lower().startswith("chr"):
        text = text[3:]
    return text


def norm_allele(allele: object) -> str:
    return str(allele).strip().upper()


def is_yes(value: object) -> bool:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return False
    return str(value).strip().upper() in {"Y", "YES", "TRUE", "1"}


def load_clingen_plof_conditions(
    clingen_path: Path = DEFAULT_CLINGEN_PATH,
    condition_labels: dict[str, str] | None = None,
) -> dict[str, set[str]]:
    """Return mapping gene -> set of canonical conditions where Include pLOF == YES."""
    df = pd.read_excel(clingen_path)
    gene_to_plof_conditions: dict[str, set[str]] = {}
    for _, row in df.iterrows():
        gene = str(row.get("Gene", "")).strip()
        raw_cond = str(row.get("Disease", "")).strip()
        if not gene or not raw_cond:
            continue
        if not is_yes(row.get("Include pLOF")):
            continue
        key = normalize_condition(raw_cond)
        cond = condition_labels.get(key, key) if condition_labels else key
        gene_to_plof_conditions.setdefault(gene, set()).add(cond)
    return gene_to_plof_conditions


def load_ttn_high_psi_intervals(
    path: Path = DEFAULT_TTN_EXONS_PATH,
    min_psi: float = MIN_TTN_PSI,
    splice_pad: int = TTN_SPLICE_PAD_BP,
) -> list[tuple[int, int]]:
    """Load CardioDB GRCh38 TTN exons with cardiac PSI >= min_psi (+/- splice_pad bp)."""
    if not path.exists():
        raise FileNotFoundError(f"TTN high-PSI exon table not found: {path}")
    df = pd.read_csv(path, sep="\t")
    hi = df[pd.to_numeric(df["psi_pct"], errors="coerce") >= min_psi]
    return [
        (int(row["start"]) - splice_pad, int(row["end"]) + splice_pad)
        for _, row in hi.iterrows()
    ]


def is_in_ttn_high_psi(
    chrom: object,
    pos: object,
    ref: object,
    hi_intervals: list[tuple[int, int]],
) -> bool:
    if norm_chrom(chrom) != "2":
        return False
    try:
        p1 = int(str(pos).strip())
    except ValueError:
        return False
    ref_len = max(1, len(norm_allele(ref)))
    p2 = p1 + ref_len - 1
    for start, end in hi_intervals:
        if p2 >= start and p1 <= end:
            return True
    return False


def is_epcam_non_deletion(genes: Iterable[str], ref: object, alt: object) -> bool:
    """Only 3' terminal deletions in EPCAM cause Lynch syndrome; point/small variants cause AR tufting enteropathy."""
    gene_set = {str(g).strip() for g in genes if str(g).strip()}
    if "EPCAM" not in gene_set:
        return False
    ref_s = norm_allele(ref)
    alt_s = norm_allele(alt)
    return abs(len(ref_s) - len(alt_s)) < EPCAM_MIN_DELETION_BP


def is_recessive_only_vwf(genes: Iterable[str], source: object, disease_name: object) -> bool:
    """Flag VWF ClinVar entries annotated only for recessive Type 2N or Type 3 (without AD Type 1/2A/2B/2M)."""
    gene_set = {str(g).strip() for g in genes if str(g).strip()}
    if "VWF" not in gene_set:
        return False
    src = str(source or "").lower()
    if "clinvar" not in src:
        return False
    dn = str(disease_name or "")
    if not dn:
        return False
    tokens = [t.strip().lower() for t in dn.split("|") if t.strip()]
    has_2n = any("type_2n" in t or "type 2n" in t for t in tokens)
    has_type3 = any("type_3" in t or "type 3" in t for t in tokens)
    has_ad_type = any(
        re.search(r"type[_ ]1\b|type[_ ]2[abm]\b", t)
        for t in tokens
    )
    # Type 2N is autosomal recessive even when generic "type 2" is co-listed.
    if has_2n and not has_ad_type:
        return True
    # Type 3 without any explicit AD subtype (type 1, 2A, 2B, 2M) is recessive.
    has_generic_type2 = any(re.search(r"type[_ ]2$", t) for t in tokens)
    if has_type3 and not has_ad_type and not has_generic_type2:
        return True
    return False


def is_plp_clnsig(clnsig: object) -> bool:
    text = str(clnsig or "").lower()
    if "conflicting" in text:
        return False
    return "pathogenic" in text


def load_clinvar_vcf_keys_for_targets(
    vcf_path: Path,
    target_keys: set[tuple[str, str, str, str]],
) -> set[tuple[str, str, str, str]]:
    """Return subset of target_keys (chrom, pos, ref, alt) present anywhere in clinvar.vcf (incl. flipped SNVs)."""
    if not target_keys:
        return set()
    target_chrom_pos = {(k[0], k[1]) for k in target_keys}
    found: set[tuple[str, str, str, str]] = set()
    with open(vcf_path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            parts = line.split("\t", 5)
            if len(parts) < 5:
                continue
            chrom = norm_chrom(parts[0])
            pos = parts[1].strip()
            if (chrom, pos) not in target_chrom_pos:
                continue
            ref = norm_allele(parts[3])
            for alt_raw in parts[4].split(","):
                alt = norm_allele(alt_raw)
                key = (chrom, pos, ref, alt)
                if key in target_keys:
                    found.add(key)
                if len(ref) == 1 and len(alt) == 1:
                    flipped = (chrom, pos, alt, ref)
                    if flipped in target_keys:
                        found.add(flipped)
    return found


def load_clinvar_vcf_keys_for_chroms(
    vcf_path: Path,
    allowed_chroms: set[str] | None = None,
) -> set[tuple[str, str, str, str]]:
    """Load all (chrom, pos, ref, alt) keys from clinvar.vcf (optionally restricted to chromosomes)."""
    keys: set[tuple[str, str, str, str]] = set()
    with open(vcf_path, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            parts = line.split("\t", 5)
            if len(parts) < 5:
                continue
            chrom = norm_chrom(parts[0])
            if allowed_chroms is not None and chrom not in allowed_chroms:
                continue
            pos = parts[1].strip()
            ref = norm_allele(parts[3])
            for alt_raw in parts[4].split(","):
                alt = norm_allele(alt_raw)
                keys.add((chrom, pos, ref, alt))
    return keys
