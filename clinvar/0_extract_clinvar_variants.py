import argparse
import csv
import re
from collections import Counter
from pathlib import Path

import pandas as pd


def parse_omim_cell(value: object) -> list[str]:
    if pd.isna(value):
        return []
    text = str(value)
    parts = re.split(r"[;,]", text)
    ids: list[str] = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        ids.extend(re.findall(r"\d+", part))
    return ids


def parse_code_cell(value: object) -> list[str]:
    if pd.isna(value):
        return []
    text = str(value)
    parts = re.split(r"[;,\s]", text)
    codes: list[str] = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        codes.extend(re.findall(r"[A-Za-z]+[_:]\d+", part))
    return codes


def normalize_code(code: str) -> tuple[str, str] | None:
    if "_" in code:
        prefix, num = code.split("_", 1)
    elif ":" in code:
        prefix, num = code.split(":", 1)
    else:
        return None
    prefix = prefix.upper()
    num = re.sub(r"\D", "", num)
    if not num:
        return None
    return prefix, num


def resolve_code_column(columns: list[str]) -> str:
    if "EFO/MONDO" not in columns:
        raise ValueError("Disease subset workbook missing EFO/MONDO code column.")
    return "EFO/MONDO"


def get_info_value(info: str, key: str) -> str | None:
    pattern = f"{key}="
    start = info.find(pattern)
    if start == -1:
        return None
    start += len(pattern)
    end = info.find(";", start)
    if end == -1:
        end = len(info)
    return info[start:end]

def normalize_condition(value: object) -> str:
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value).strip()).lower()


def load_clingen_condition_genes(path: Path) -> dict[str, set[str]]:
    if not path.exists():
        raise FileNotFoundError(f"ClinGen gene workbook not found: {path}")
    df = pd.read_excel(path)
    required = {"Disease", "Gene"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"ClinGen gene workbook missing columns: {', '.join(sorted(missing))}")

    condition_genes: dict[str, set[str]] = {}
    for _, row in df.iterrows():
        condition = normalize_condition(row.get("Disease"))
        gene = str(row.get("Gene", "")).strip()
        if condition and gene:
            condition_genes.setdefault(condition, set()).add(gene)
    return condition_genes

def extract_gene_names(geneinfo: str | None) -> str:
    if not geneinfo:
        return ""
    symbols: list[str] = []
    for part in geneinfo.split("|"):
        part = part.strip()
        if not part:
            continue
        symbol = part.split(":", 1)[0].strip()
        if not symbol:
            continue
        if symbol.upper().startswith("LOC"):
            continue
        if symbol not in symbols:
            symbols.append(symbol)
    return "|".join(symbols)

def filter_genes_by_clingen(
    gene_symbols: list[str],
    matched_conditions: set[str],
    condition_genes: dict[str, set[str]],
) -> tuple[list[str], list[str]]:
    allowed_by_condition = {
        condition: condition_genes.get(normalize_condition(condition), set())
        for condition in matched_conditions
    }
    matched_conditions_out = [
        condition
        for condition, allowed_genes in allowed_by_condition.items()
        if allowed_genes and any(gene in allowed_genes for gene in gene_symbols)
    ]
    allowed_genes = set().union(
        *(allowed_by_condition[condition] for condition in matched_conditions_out)
    ) if matched_conditions_out else set()
    matched_genes: list[str] = []
    for symbol in gene_symbols:
        if symbol in allowed_genes:
            matched_genes.append(symbol)
    return matched_genes, sorted(matched_conditions_out)

def clean_disease_names(clndn: str | None) -> str:
    if not clndn:
        return ""
    filtered: list[str] = []
    banned = {
        "not provided",
        "not specified",
        "inborn genetic diseases",
        "cardiovascular phenotype",
    }
    for name in clndn.split("|"):
        raw = name.strip()
        if not raw:
            continue
        normalized = raw.replace("_", " ").lower()
        if normalized in banned:
            continue
        filtered.append(raw)
    return "|".join(filtered)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract ClinVar variants by disease codes and ClinGen genes.")
    parser.add_argument("--vcf", default="inputs/clinvar.vcf")
    parser.add_argument("--xlsx", default="inputs/disease_subset.xlsx")
    parser.add_argument("--clingen-genes", default="inputs/clingen_genes.xlsx")
    parser.add_argument("--out", default="outputs/clinvar_disease_subset.tsv")
    args = parser.parse_args()

    vcf_path = Path(args.vcf)
    xlsx_path = Path(args.xlsx)
    out_tsv = Path(args.out)
    out_tsv.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_excel(xlsx_path)
    code_column = resolve_code_column(list(df.columns))
    condition_genes = load_clingen_condition_genes(Path(args.clingen_genes))

    omim_to_conditions: dict[str, set[str]] = {}
    efo_to_conditions: dict[str, set[str]] = {}
    mondo_to_conditions: dict[str, set[str]] = {}
    orphanet_to_conditions: dict[str, set[str]] = {}
    omim_set: set[str] = set()
    efo_codes: set[str] = set()
    mondo_ids: set[str] = set()
    orphanet_ids: set[str] = set()

    for _, row in df.iterrows():
        condition = str(row["Condition"]).strip()

        for omim_id in parse_omim_cell(row["OMIM"]):
            omim_set.add(omim_id)
            omim_to_conditions.setdefault(omim_id, set()).add(condition)

        for code in parse_code_cell(row[code_column]):
            parsed = normalize_code(code)
            if not parsed:
                continue
            prefix, num = parsed
            if prefix == "EFO":
                efo_code = f"EFO_{num.zfill(7)}"
                efo_codes.add(efo_code)
                if condition:
                    efo_to_conditions.setdefault(efo_code, set()).add(condition)
            elif prefix == "MONDO":
                mondo_id = num.zfill(7)
                mondo_ids.add(mondo_id)
                if condition:
                    mondo_to_conditions.setdefault(mondo_id, set()).add(condition)
            elif prefix == "ORPHANET":
                orphanet_id = num
                orphanet_ids.add(orphanet_id)
                if condition:
                    orphanet_to_conditions.setdefault(orphanet_id, set()).add(condition)
            else:
                raise ValueError(f"Unsupported disease code prefix in {code_column}: {prefix}")

    omim_re = re.compile(r"OMIM:(?:PS)?(\d+)")

    total_records = 0
    matched_records = 0
    match_counts: Counter[str] = Counter()
    written_records = 0

    with open(vcf_path, "r", encoding="utf-8") as vcf_in, \
        open(out_tsv, "w", newline="", encoding="utf-8") as tsv_out:
        writer = csv.writer(tsv_out, delimiter="\t")
        writer.writerow([
            "CHROM",
            "POS",
            "REF",
            "ALT",
            "ALLELEID",
            "CLNVC",
            "CLNSIG",
            "CLNREVSTAT",
            "GENE",
            "DISEASE_NAME",
            "MATCHED_CONDITION",
        ])

        for line in vcf_in:
            if line.startswith("#"):
                continue

            total_records += 1
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 8:
                continue

            info = fields[7]
            clndisdb = get_info_value(info, "CLNDISDB") or ""
            clndisdbincl = get_info_value(info, "CLNDISDBINCL") or ""
            clndisdb_all = "|".join([v for v in [clndisdb, clndisdbincl] if v])
            if not clndisdb_all:
                continue

            matched_omim = sorted({omim_id for omim_id in omim_re.findall(clndisdb_all) if omim_id in omim_set})
            matched_mondo = sorted({mid for mid in mondo_ids if f"MONDO:MONDO:{mid}" in clndisdb_all})
            matched_orphanet = sorted({oid for oid in orphanet_ids if f"Orphanet:{oid}" in clndisdb_all})
            matched_efo = sorted({efo for efo in efo_codes if efo in clndisdb_all})

            if not (matched_omim or matched_mondo or matched_orphanet or matched_efo):
                continue

            matched_records += 1

            clndn = clean_disease_names(get_info_value(info, "CLNDN"))
            clnsig = get_info_value(info, "CLNSIG")
            clnrevstat = get_info_value(info, "CLNREVSTAT")
            geneinfo = get_info_value(info, "GENEINFO")
            allele_id = get_info_value(info, "ALLELEID")
            clnvc = get_info_value(info, "CLNVC")
            gene_names_raw = extract_gene_names(geneinfo)
            gene_symbols = [g for g in gene_names_raw.split("|") if g]

            matched_conditions: set[str] = set()
            for omim_id in matched_omim:
                matched_conditions.update(omim_to_conditions.get(omim_id, set()))
            for mondo_id in matched_mondo:
                matched_conditions.update(mondo_to_conditions.get(mondo_id, set()))
            for orphanet_id in matched_orphanet:
                matched_conditions.update(orphanet_to_conditions.get(orphanet_id, set()))
            for efo_code in matched_efo:
                matched_conditions.update(efo_to_conditions.get(efo_code, set()))
            if not matched_conditions:
                continue

            matched_genes, conditions = filter_genes_by_clingen(
                gene_symbols,
                matched_conditions,
                condition_genes,
            )
            if not matched_genes:
                continue

            writer.writerow([
                fields[0],
                fields[1],
                fields[3],
                fields[4],
                allele_id or "",
                clnvc or "",
                clnsig or "",
                clnrevstat or "",
                "|".join(matched_genes),
                clndn or "",
                "|".join(conditions),
            ])
            written_records += 1
            for omim_id in matched_omim:
                match_counts[f"OMIM:{omim_id}"] += 1
            for mid in matched_mondo:
                match_counts[f"MONDO:{mid}"] += 1
            for oid in matched_orphanet:
                match_counts[f"ORPHANET:{oid}"] += 1
            for efo in matched_efo:
                match_counts[f"EFO:{efo}"] += 1

    print(f"Total variant records scanned: {total_records}")
    print(f"Matched records (pre-ClinGen gene filter): {matched_records}")
    print(f"Written records: {written_records}")
    print(f"Matched code buckets (written): {len(match_counts)}")
    for code, count in match_counts.most_common():
        print(f"  {code}: {count} variants")


if __name__ == "__main__":
    main()
