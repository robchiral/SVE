#!/usr/bin/env python3
import argparse
import csv
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

VariantKey = tuple[str, str, str, str]


def sanitize_info(value: str) -> str:
    if not value:
        return "."
    return value.replace(" ", "_").replace(";", "|").replace("=", ":")


def normalize_chrom(chrom: str) -> str:
    chrom = chrom.strip()
    if chrom.lower().startswith("chr"):
        chrom = chrom[3:]
    return chrom


def normalize_allele(allele: str) -> str:
    return allele.strip().upper()


def parse_variant_id(raw: str) -> tuple[str, str, str, str] | None:
    if not raw:
        return None
    text = raw.strip()
    parts = text.split(":")
    if len(parts) < 4:
        return None
    chrom = parts[0]
    pos = parts[1]
    ref = parts[2]
    alt = ":".join(parts[3:])
    if not (chrom and pos and ref and alt):
        return None
    return chrom, pos, ref, alt


def variant_key(chrom: str, pos: str, ref: str, alt: str) -> tuple[str, str, str, str]:
    return (
        normalize_chrom(chrom),
        pos.strip(),
        normalize_allele(ref),
        normalize_allele(alt),
    )


def split_genes(value: str | None) -> set[str]:
    if not value:
        return set()
    text = value.strip()
    if not text or text in {".", "-"}:
        return set()
    tokens: set[str] = set()
    for part in re.split(r"[;,|]", text):
        part = part.strip()
        if not part:
            continue
        for token in re.split(r"\s+", part):
            token = token.strip()
            if token:
                tokens.add(token)
    return tokens


def is_yes(value: object) -> bool:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return False
    return str(value).strip().upper() in {"Y", "YES", "TRUE", "1"}


def load_clingen_plof_genes(path: Path) -> set[str]:
    if not path.exists():
        raise SystemExit(f"ClinGen gene workbook not found: {path}")
    df = pd.read_excel(path)
    required = {"Gene", "Include pLOF"}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"ClinGen gene workbook missing columns: {', '.join(sorted(missing))}")
    genes: set[str] = set()
    for _, row in df.iterrows():
        gene = str(row.get("Gene", "")).strip()
        if gene and is_yes(row.get("Include pLOF")):
            genes.add(gene)
    return genes


def resolve_input_columns(path: Path) -> tuple[int, int]:
    with open(path, "r", encoding="utf-8") as handle:
        reader = csv.reader(handle, delimiter="\t")
        header = next(reader, None)
    if not header:
        raise SystemExit(f"Input TSV is empty or missing a header: {path}")

    header_to_index: dict[str, int] = {}
    for idx, field in enumerate(header):
        if field:
            header_to_index[field.strip()] = idx

    variant_idx = header_to_index.get("vid")
    gene_idx = header_to_index.get("gene_symbol")

    if variant_idx is None:
        raise SystemExit(f"Input TSV is missing required column: vid ({path})")
    if gene_idx is None:
        raise SystemExit(f"Input TSV is missing required column: gene_symbol ({path})")
    return variant_idx, gene_idx


def iter_input_variants(path: Path, variant_idx: int):
    with open(path, "r", encoding="utf-8") as handle:
        reader = csv.reader(handle, delimiter="\t")
        next(reader, None)
        for fields in reader:
            if variant_idx >= len(fields):
                continue
            variant_id = fields[variant_idx].strip()
            parsed = parse_variant_id(variant_id)
            if not parsed:
                continue
            yield variant_key(*parsed)


def iter_input_variants_with_genes(path: Path, variant_idx: int, gene_idx: int):
    with open(path, "r", encoding="utf-8") as handle:
        reader = csv.reader(handle, delimiter="\t")
        next(reader, None)
        for fields in reader:
            if variant_idx >= len(fields):
                continue
            variant_id = fields[variant_idx].strip()
            parsed = parse_variant_id(variant_id)
            if not parsed:
                continue
            genes_raw = fields[gene_idx] if gene_idx < len(fields) else ""
            yield variant_key(*parsed), variant_id, split_genes(genes_raw)


def load_clinvar(
    path: Path,
) -> tuple[
    int,
    list[tuple[VariantKey, VariantKey | None]],
    dict[VariantKey, set[str]],
    dict[VariantKey, set[VariantKey]],
    dict[VariantKey, dict[VariantKey, set[str]]],
]:
    clinvar_total = 0
    clinvar_entries: list[tuple[VariantKey, VariantKey | None]] = []
    exact_allele_ids: dict[VariantKey, set[str]] = {}
    flipped_target_to_orig: dict[VariantKey, set[VariantKey]] = {}
    flipped_allele_ids: dict[VariantKey, dict[VariantKey, set[str]]] = {}

    with open(path, "r", encoding="utf-8") as tsv_in:
        reader = csv.DictReader(tsv_in, delimiter="\t")
        for row in reader:
            chrom = row.get("CHROM", "").strip()
            pos = row.get("POS", "").strip()
            ref = row.get("REF", "").strip()
            alt_field = row.get("ALT", "").strip()
            if not (chrom and pos and ref and alt_field):
                continue
            allele_id = (row.get("ALLELEID") or "").strip()

            ref_norm = normalize_allele(ref)
            for alt in alt_field.split(","):
                alt = normalize_allele(alt.strip())
                if not alt:
                    continue
                clinvar_total += 1
                key = variant_key(chrom, pos, ref_norm, alt)
                exact_allele_ids.setdefault(key, set())
                if allele_id:
                    exact_allele_ids[key].add(allele_id)

                flipped_key: VariantKey | None = None
                if len(key[2]) == 1 and len(key[3]) == 1:
                    flipped_key = (key[0], key[1], key[3], key[2])
                    flipped_target_to_orig.setdefault(flipped_key, set()).add(key)
                    if allele_id:
                        flipped_allele_ids.setdefault(flipped_key, {}).setdefault(key, set()).add(allele_id)
                clinvar_entries.append((key, flipped_key))

    return (
        clinvar_total,
        clinvar_entries,
        exact_allele_ids,
        flipped_target_to_orig,
        flipped_allele_ids,
    )


@dataclass
class VariantRecord:
    chrom: str
    pos: str
    ref: str
    alt: str
    biobank_id: str
    sources: set[str] = field(default_factory=set)
    clinvar_allele_ids: set[str] = field(default_factory=set)
    clinvar_flipped: bool = False


def chrom_sort_key(chrom: str) -> tuple[int, int | str]:
    chrom_upper = chrom.upper()
    if chrom_upper.isdigit():
        return 0, int(chrom_upper)
    order = {"X": 23, "Y": 24, "M": 25, "MT": 25}
    if chrom_upper in order:
        return 1, order[chrom_upper]
    return 2, chrom_upper


def build_info(record: VariantRecord) -> str:
    parts: list[str] = []
    if record.sources:
        sources = ",".join(sorted(record.sources))
        parts.append(f"SOURCE={sanitize_info(sources)}")
    if record.clinvar_allele_ids:
        parts.append(f"CLINVAR_ALLELEID={sanitize_info(','.join(sorted(record.clinvar_allele_ids)))}")
    parts.append(f"BIOBANK_ID={sanitize_info(record.biobank_id)}")
    if record.clinvar_flipped:
        parts.append("FLIPPED")
    return ";".join(parts)


def get_or_create_record(
    records: dict[str, VariantRecord], biobank_id: str, key: VariantKey
) -> VariantRecord:
    rec = records.get(biobank_id)
    if rec is None:
        rec = VariantRecord(
            chrom=key[0],
            pos=key[1],
            ref=key[2],
            alt=key[3],
            biobank_id=biobank_id,
        )
        records[biobank_id] = rec
    return rec


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build a VCF for VEP containing ClinVar variants present in the biobank "
            "input TSV plus biobank variants in ClinGen pLOF-enabled disease genes."
        )
    )
    parser.add_argument("--clinvar-tsv", default="outputs/clinvar_disease_subset.tsv")
    parser.add_argument("--clingen-genes", default="clinvar/inputs/clingen_genes.xlsx")
    parser.add_argument("--input-tsv", default="inputs/vat_exome.tsv")
    parser.add_argument("--out", default="outputs/clinvar_biobank_vep_input.vcf")
    args = parser.parse_args()

    clinvar_path = Path(args.clinvar_tsv)
    clingen_genes_path = Path(args.clingen_genes)
    input_tsv_path = Path(args.input_tsv)
    out_path = Path(args.out)

    if not clinvar_path.exists():
        raise SystemExit(f"ClinVar TSV not found: {clinvar_path}")
    if not input_tsv_path.exists():
        raise SystemExit(f"Input TSV not found: {input_tsv_path}")

    variant_idx, gene_idx = resolve_input_columns(input_tsv_path)
    plof_genes = load_clingen_plof_genes(clingen_genes_path)
    (
        clinvar_total,
        clinvar_entries,
        exact_allele_ids,
        flipped_target_to_orig,
        flipped_allele_ids,
    ) = load_clinvar(clinvar_path)
    exact_clinvar_keys = set(exact_allele_ids.keys())

    exact_present_keys: set[VariantKey] = set()
    flipped_present_orig_keys: set[VariantKey] = set()
    for key in iter_input_variants(input_tsv_path, variant_idx):
        if key in exact_clinvar_keys:
            exact_present_keys.add(key)
        if key in flipped_target_to_orig:
            flipped_present_orig_keys.update(flipped_target_to_orig[key])

    clinvar_kept = 0
    for key, flipped_key in clinvar_entries:
        if key in exact_present_keys:
            clinvar_kept += 1
        elif flipped_key is not None and key in flipped_present_orig_keys:
            clinvar_kept += 1

    records: dict[str, VariantRecord] = {}
    biobank_rows_scanned = 0
    biobank_disease_gene_rows_kept = 0
    for key, biobank_id, genes in iter_input_variants_with_genes(input_tsv_path, variant_idx, gene_idx):
        biobank_rows_scanned += 1

        if key in exact_clinvar_keys:
            rec = get_or_create_record(records, biobank_id, key)
            rec.sources.add("clinvar")
            rec.clinvar_allele_ids.update(exact_allele_ids[key])

        flipped_orig_keys = flipped_target_to_orig.get(key, set())
        if flipped_orig_keys:
            flipped_alleles_to_add: set[str] = set()
            flipped_hit = False
            allele_map_for_target = flipped_allele_ids.get(key, {})
            for orig_key in flipped_orig_keys:
                if orig_key in exact_present_keys:
                    continue
                flipped_hit = True
                flipped_alleles_to_add.update(allele_map_for_target.get(orig_key, set()))
            if flipped_hit:
                rec = get_or_create_record(records, biobank_id, key)
                rec.sources.add("clinvar")
                rec.clinvar_flipped = True
                rec.clinvar_allele_ids.update(flipped_alleles_to_add)

        if genes & plof_genes:
            biobank_disease_gene_rows_kept += 1
            rec = get_or_create_record(records, biobank_id, key)
            rec.sources.add("biobank_gene")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    line_count = 0
    with open(out_path, "w", encoding="utf-8") as vcf_out:
        vcf_out.write("##fileformat=VCFv4.2\n")
        vcf_out.write("##source=clinvar_biobank_vep_input\n")
        vcf_out.write(
            '##INFO=<ID=SOURCE,Number=.,Type=String,Description="Source of variant (clinvar, biobank_gene)">\n'
        )
        vcf_out.write(
            '##INFO=<ID=CLINVAR_ALLELEID,Number=.,Type=String,Description="ClinVar AlleleID(s)">\n'
        )
        vcf_out.write(
            '##INFO=<ID=BIOBANK_ID,Number=.,Type=String,Description="Biobank variant ID(s) from input TSV">\n'
        )
        vcf_out.write(
            '##INFO=<ID=FLIPPED,Number=0,Type=Flag,Description="ClinVar REF/ALT is flipped relative to biobank ID">\n'
        )
        vcf_out.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n")

        for record in sorted(
            records.values(),
            key=lambda r: (chrom_sort_key(r.chrom), int(r.pos) if r.pos.isdigit() else 0, r.ref, r.alt),
        ):
            info_str = build_info(record)
            vcf_out.write(
                f"{record.chrom}\t{record.pos}\t{record.biobank_id}\t{record.ref}\t{record.alt}\t.\t.\t{info_str}\n"
            )
            line_count += 1

    print(f"ClinVar variants scanned: {clinvar_total}")
    print(f"ClinVar variants kept: {clinvar_kept}")
    print(f"Biobank input rows scanned: {biobank_rows_scanned}")
    print(f"Biobank ClinGen pLOF-gene rows kept: {biobank_disease_gene_rows_kept}")
    print(f"VCF lines written: {line_count}")
    print(f"Output: {out_path}")


if __name__ == "__main__":
    main()
