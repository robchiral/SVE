#!/usr/bin/env python3
import argparse
import csv
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd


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


def load_snplist(path: Path) -> dict[tuple[str, str, str, str], set[str]]:
    mapping: dict[tuple[str, str, str, str], set[str]] = {}
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip() or line.startswith("#"):
                continue
            token = line.strip().split()[0]
            parsed = parse_variant_id(token)
            if not parsed:
                continue
            key = variant_key(*parsed)
            mapping.setdefault(key, set()).add(token)
    return mapping


def load_gene_map(path: Path) -> dict[tuple[str, str, str, str], set[str]]:
    mapping: dict[tuple[str, str, str, str], set[str]] = {}

    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            variant_id = fields[0]
            genes_raw = fields[1] if len(fields) > 1 else ""

            parsed = parse_variant_id(variant_id)
            if not parsed:
                continue
            key = variant_key(*parsed)
            genes = split_genes(genes_raw)
            if not genes:
                continue
            mapping.setdefault(key, set()).update(genes)

    return mapping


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


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build a VCF for VEP containing ClinVar variants present in the biobank "
            "SNPLIST plus biobank variants in ClinGen pLOF-enabled disease genes."
        )
    )
    parser.add_argument("--clinvar-tsv", default="outputs/clinvar_disease_subset.tsv")
    parser.add_argument("--clingen-genes", default="clinvar/inputs/clingen_genes.xlsx")
    parser.add_argument("--snplist", default="inputs/msm_filtered.snplist")
    parser.add_argument("--gene-map", default="inputs/msm_filtered_gene_map.txt")
    parser.add_argument("--out", default="outputs/clinvar_biobank_vep_input.vcf")
    args = parser.parse_args()

    clinvar_path = Path(args.clinvar_tsv)
    clingen_genes_path = Path(args.clingen_genes)
    snplist_path = Path(args.snplist)
    gene_map_path = Path(args.gene_map)
    out_path = Path(args.out)

    if not clinvar_path.exists():
        raise SystemExit(f"ClinVar TSV not found: {clinvar_path}")
    if not snplist_path.exists():
        raise SystemExit(f"SNPLIST not found: {snplist_path}")
    if not gene_map_path.exists():
        raise SystemExit(f"Gene map not found: {gene_map_path}")

    snplist = load_snplist(snplist_path)
    gene_map = load_gene_map(gene_map_path)
    plof_genes = load_clingen_plof_genes(clingen_genes_path)

    records: dict[str, VariantRecord] = {}
    clinvar_total = 0
    clinvar_kept = 0

    with open(clinvar_path, "r", encoding="utf-8") as tsv_in:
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
                exact_ids = snplist.get(key, set())
                flipped = False
                if exact_ids:
                    target_ids = exact_ids
                else:
                    if len(key[2]) == 1 and len(key[3]) == 1:
                        flipped_key = (key[0], key[1], key[3], key[2])
                        target_ids = snplist.get(flipped_key, set())
                        if target_ids:
                            flipped = True
                        else:
                            target_ids = set()
                    else:
                        target_ids = set()
                if not target_ids:
                    continue
                clinvar_kept += 1
                for biobank_id in target_ids:
                    parsed = parse_variant_id(biobank_id)
                    if not parsed:
                        continue
                    rec = records.get(biobank_id)
                    if rec is None:
                        rec = VariantRecord(
                            chrom=normalize_chrom(parsed[0]),
                            pos=parsed[1].strip(),
                            ref=normalize_allele(parsed[2]),
                            alt=normalize_allele(parsed[3]),
                            biobank_id=biobank_id,
                        )
                        records[biobank_id] = rec
                    rec.sources.add("clinvar")
                    if allele_id:
                        rec.clinvar_allele_ids.add(allele_id)
                    if flipped:
                        rec.clinvar_flipped = True

    biobank_total = 0
    biobank_kept = 0
    for key, genes in gene_map.items():
        biobank_total += 1
        biobank_ids = snplist.get(key, set())
        if not biobank_ids:
            continue
        filtered_genes = genes & plof_genes
        if not filtered_genes:
            continue
        biobank_kept += 1
        for biobank_id in biobank_ids:
            parsed = parse_variant_id(biobank_id)
            if not parsed:
                continue
            rec = records.get(biobank_id)
            if rec is None:
                rec = VariantRecord(
                    chrom=normalize_chrom(parsed[0]),
                    pos=parsed[1].strip(),
                    ref=normalize_allele(parsed[2]),
                    alt=normalize_allele(parsed[3]),
                    biobank_id=biobank_id,
                )
                records[biobank_id] = rec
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
            '##INFO=<ID=BIOBANK_ID,Number=.,Type=String,Description="Biobank variant ID(s) from snplist">\n'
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
    print(f"Biobank gene-map variants scanned: {biobank_total}")
    print(f"Biobank ClinGen pLOF-gene variants kept: {biobank_kept}")
    print(f"VCF lines written: {line_count}")
    print(f"Output: {out_path}")


if __name__ == "__main__":
    main()
