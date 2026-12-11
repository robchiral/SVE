import argparse
import csv
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Set, Tuple

import pandas as pd


@dataclass
class VariantInfo:
    diseases: Set[str]
    genes: Set[str]
    clnsig_rank: int
    clnsig_label: str
    sources: Set[str]
    consequence_category: str
    chrom: str = ""
    pos: int = -1
    indel_delta: int = 0


@dataclass
class ParticipantInfo:
    output_id: str
    sex: int


@dataclass
class CohortData:
    participants: List[ParticipantInfo]
    lookup_map: Dict[str, ParticipantInfo]
    total_samples: int
    male_samples: int


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    description: str
    cohort_help: str
    output_id_column: str
    load_cohort: Callable[[Path], CohortData]
    normalize_sparse_id: Callable[[object], str]


def clnsig_rank_label(values: Iterable[str]) -> Tuple[int, str]:
    has_p = False
    has_lp = False
    has_b = False
    has_lb = False
    has_uncertain = False
    has_conflicting = False

    for raw in values:
        val = raw.strip().lower().replace("_", " ")
        if not val:
            continue
        if "conflicting" in val:
            has_conflicting = True
        if "uncertain" in val:
            has_uncertain = True
        if "pathogenic/likely pathogenic" in val or "likely pathogenic/pathogenic" in val:
            has_p = True
            has_lp = True
        elif "likely pathogenic" in val:
            has_lp = True
        elif "pathogenic" in val and "benign" not in val:
            has_p = True
        if "benign/likely benign" in val or "likely benign/benign" in val:
            has_b = True
            has_lb = True
        elif "likely benign" in val:
            has_lb = True
        elif "benign" in val:
            has_b = True

    has_plp = has_p or has_lp
    has_benign = has_b or has_lb

    if has_conflicting or (has_plp and (has_uncertain or has_benign)):
        return 3, "Conflicting"
    if has_p and has_lp:
        return 6, "Pathogenic/Likely_pathogenic"
    if has_p:
        return 6, "Pathogenic"
    if has_lp:
        return 5, "Likely_pathogenic"
    if has_uncertain:
        return 3, "Uncertain_significance"
    if has_b and has_lb:
        return 2, "Benign/Likely_benign"
    if has_lb:
        return 2, "Likely_benign"
    if has_b:
        return 1, "Benign"
    return 1, "Other"


def load_variant_map(
    path: Path,
    disease_field: str,
) -> Tuple[Dict[str, VariantInfo], List[str]]:
    variant_map: Dict[str, VariantInfo] = {}
    all_diseases: Set[str] = set()

    with open(path, "r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))

    for row in rows:
        var_id = (row.get("BIOBANK_ID") or "").strip()
        if not var_id:
            continue
        sources = {
            s.strip().lower()
            for s in (row.get("SOURCE") or "").replace(",", "|").split("|")
            if s.strip()
        }
        loftee = (row.get("LOFTEE") or "").strip().upper()
        is_lof_only = "clinvar" not in sources and "lof" in sources
        if is_lof_only:
            if loftee != "HC":
                continue

        genes = {g for g in row.get("GENE", "").split("|") if g}
        diseases = {d for d in row.get(disease_field, "").split("|") if d}
        if not diseases:
            continue

        clnsig_values = [c for c in row.get("CLNSIG", "").split("|") if c]
        if is_lof_only:
            rank, label = 5, "pLOF"
        else:
            rank, label = clnsig_rank_label(clnsig_values)
            if label == "Conflicting":
                continue

        consequence_category = (row.get("CONSEQUENCE_CATEGORY") or "other").strip()
        chrom = parse_var_chrom(row.get("CHROM") or var_id)
        try:
            pos_int = int(str(row.get("POS") or "").strip())
        except ValueError:
            pos_int = -1
        ref_s = (row.get("CLINVAR_REF") or "").strip()
        alt_s = (row.get("CLINVAR_ALT") or "").strip()
        indel_delta = len(alt_s) - len(ref_s) if ref_s and alt_s else 0

        info = variant_map.get(var_id)
        if info is None:
            info = VariantInfo(
                diseases=set(),
                genes=set(),
                clnsig_rank=rank,
                clnsig_label=label,
                sources=set(),
                consequence_category=consequence_category,
                chrom=chrom,
                pos=pos_int,
                indel_delta=indel_delta,
            )
            variant_map[var_id] = info
        info.diseases.update(diseases)
        info.genes.update(genes)
        info.sources.update(sources)
        if rank > info.clnsig_rank:
            info.clnsig_rank = rank
            info.clnsig_label = label
        all_diseases.update(diseases)

    return variant_map, sorted(all_diseases)


def iter_rows(path: Path) -> Iterable[List[str]]:
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            yield line.rstrip("\n").split("\t")


def normalize_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    return str(value).strip()


def normalize_numeric_id(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if pd.isna(value):
            return ""
        return str(int(value))
    text = str(value).strip()
    if not text:
        return ""
    if re.fullmatch(r"\d+(\.0+)?", text):
        try:
            return str(int(float(text)))
        except ValueError:
            return text
    return text


def normalize_standard_sex(value: object) -> int:
    if value is None:
        return 0
    if isinstance(value, (int, float)):
        val = int(value)
        return val if val in (1, 2) else 0
    text = str(value).strip().lower()
    if not text:
        return 0
    if text in {"1", "m", "male"}:
        return 1
    if text in {"2", "f", "female"}:
        return 2
    return 0


def normalize_aou_sex(value: object) -> int:
    text = normalize_text(value).lower()
    if text == "m":
        return 1
    if text == "f":
        return 2
    return 0


def load_single_id_cohort(
    path: Path,
    id_column: str,
    sex_column: str,
    normalize_id: Callable[[object], str],
    normalize_sex: Callable[[object], int],
) -> CohortData:
    df = pd.read_parquet(path, columns=[id_column, sex_column])
    participant_map: Dict[str, ParticipantInfo] = {}
    for _, row in df.iterrows():
        output_id = normalize_id(row[id_column])
        if not output_id:
            continue
        sex = normalize_sex(row[sex_column])
        participant_map.setdefault(output_id, ParticipantInfo(output_id, sex))

    participants = list(participant_map.values())
    male_samples = sum(1 for info in participants if info.sex == 1)
    return CohortData(
        participants=participants,
        lookup_map=dict(participant_map),
        total_samples=len(participants),
        male_samples=male_samples,
    )


def load_msm_cohort(path: Path) -> CohortData:
    df = pd.read_parquet(path, columns=["sample_name", "genetic_sex", "subject_id"])
    participant_map: Dict[str, ParticipantInfo] = {}
    lookup_map: Dict[str, ParticipantInfo] = {}

    for _, row in df.iterrows():
        sample_name = normalize_text(row["sample_name"])
        subject_id = normalize_text(row["subject_id"])
        if not sample_name or not subject_id:
            continue
        sex = normalize_standard_sex(row["genetic_sex"])
        info = participant_map.setdefault(subject_id, ParticipantInfo(subject_id, sex))
        lookup_map.setdefault(sample_name, info)

    participants = list(participant_map.values())
    male_samples = sum(1 for info in participants if info.sex == 1)
    return CohortData(
        participants=participants,
        lookup_map=lookup_map,
        total_samples=len(participants),
        male_samples=male_samples,
    )


PATHOGENIC_LABELS = {"Pathogenic", "Likely_pathogenic", "Pathogenic/Likely_pathogenic", "pLOF"}
UNCERTAIN_LABELS = {"Uncertain_significance"}
BENIGN_LABELS = {"Benign", "Likely_benign", "Benign/Likely_benign"}

def classify_status(has_alt: bool) -> str:
    if not has_alt:
        return "noncarrier"
    return "affected"


def pathogenicity_class(path_label: str) -> str:
    if path_label in PATHOGENIC_LABELS:
        return "plp"
    if path_label in UNCERTAIN_LABELS:
        return "vus"
    if path_label in BENIGN_LABELS:
        return "blb"
    if not path_label or path_label == "None":
        return "none"
    return "other"


def combined_status(genetic_status: str, path_class: str) -> str:
    if genetic_status == "noncarrier":
        return "noncarrier"
    if path_class == "plp":
        return genetic_status
    if path_class == "vus":
        return "vus"
    if path_class == "blb":
        return "b/lb"
    if path_class == "none":
        return "noncarrier"
    return "other"


def status_rank(status: str) -> int:
    if status == "affected":
        return 6
    if status == "carrier":
        return 5
    if status == "vus":
        return 3
    if status == "b/lb":
        return 2
    if status == "other":
        return 1
    return 0


def parse_var_chrom(var_id: str) -> str:
    chrom = var_id.split(":", 1)[0].strip().upper()
    if chrom.startswith("CHR"):
        chrom = chrom[3:]
    return chrom


def observed_af_denominator(var_id: str, total_samples: int, male_samples: int) -> float:
    chrom = parse_var_chrom(var_id)
    if chrom == "X":
        return float(male_samples + 2 * (total_samples - male_samples))
    if chrom == "Y":
        return float(male_samples)
    if chrom in {"M", "MT"}:
        return float(total_samples)
    return float(2 * total_samples)


DATASET_SPECS = {
    "msm": DatasetSpec(
        name="msm",
        description="MSM subject_id/sample_name cohort schema",
        cohort_help=(
            "Cohort parquet with columns sample_name, subject_id, genetic_sex. "
            "MSM sparse SAMPLE_ID must be sample_name."
        ),
        output_id_column="subject_id",
        load_cohort=load_msm_cohort,
        normalize_sparse_id=normalize_text,
    ),
    "aou": DatasetSpec(
        name="aou",
        description="All of Us person_id cohort schema",
        cohort_help=(
            "Cohort parquet with columns person_id and gender "
            "(gender is M/F; person_id is the output identifier)."
        ),
        output_id_column="person_id",
        load_cohort=lambda path: load_single_id_cohort(
            path,
            "person_id",
            "gender",
            normalize_numeric_id,
            normalize_aou_sex,
        ),
        normalize_sparse_id=normalize_numeric_id,
    ),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Classify participants per disease using sparse ALT counts + ClinVar metadata."
    )
    parser.add_argument(
        "--dataset",
        choices=sorted(DATASET_SPECS),
        required=True,
        help="Dataset schema to use for cohort parsing and sample ID matching.",
    )
    parser.add_argument("--sparse", required=True, help="Sparse file: VAR_ID SAMPLE_ID ALT_COUNT")
    parser.add_argument("--variant-map", default="outputs/variant_map.tsv")
    parser.add_argument("--disease-field", default="MATCHED_CONDITION")
    parser.add_argument(
        "--cohort-parquet",
        required=True,
        help="Cohort parquet. Required columns depend on --dataset.",
    )
    parser.add_argument("--out", default="outputs/participant_disease_classification.tsv")
    parser.add_argument(
        "--out-summary",
        default="outputs",
        help="Directory to write summary outputs (carrier_summary.xlsx, variant_summary.xlsx).",
    )
    parser.add_argument("--min-alt", type=float, default=1.0)
    parser.add_argument(
        "--max-observed-af",
        type=float,
        default=0.001,
        help=(
            "Exclude variants whose observed counted-allele frequency in the sparse file exceeds "
            "this threshold. Set to a negative value to disable."
        ),
    )
    return parser


def run_classifier(args: argparse.Namespace, spec: DatasetSpec) -> None:
    variant_map, diseases = load_variant_map(
        Path(args.variant_map),
        args.disease_field,
    )
    if not variant_map:
        raise SystemExit("No variants loaded from variant map. Check inputs.")

    observed_plp_variants: Dict[str, Set[str]] = defaultdict(set)
    observed_vus_variants: Dict[str, Set[str]] = defaultdict(set)
    observed_blb_variants: Dict[str, Set[str]] = defaultdict(set)
    observed_plp_clinvar_variants: Dict[str, Set[str]] = defaultdict(set)
    observed_plp_lof_variants: Dict[str, Set[str]] = defaultdict(set)

    sample_disease: Dict[Tuple[str, str], Dict[str, object]] = {}

    cohort = spec.load_cohort(Path(args.cohort_parquet))

    excluded_by_observed_af: Set[str] = set()
    if args.max_observed_af >= 0:
        allele_totals: Dict[str, float] = defaultdict(float)
        for row in iter_rows(Path(args.sparse)):
            if len(row) < 3:
                continue
            if row[0].upper() == "VAR_ID":
                continue
            var_id, sample_id, alt_str = row[:3]
            if var_id not in variant_map:
                continue
            sample_id = spec.normalize_sparse_id(sample_id)
            if not sample_id:
                continue
            try:
                alt_count = float(alt_str)
            except ValueError:
                continue
            if alt_count <= 0:
                continue
            sample_info = cohort.lookup_map.get(sample_id)
            if sample_info is None:
                continue
            allele_totals[var_id] += alt_count

        for var_id, total_alt in allele_totals.items():
            denom = observed_af_denominator(var_id, cohort.total_samples, cohort.male_samples)
            if denom <= 0:
                continue
            observed_af = total_alt / denom
            if observed_af > args.max_observed_af:
                excluded_by_observed_af.add(var_id)

        print(
            "Observed counted-allele AF filter:"
            f" excluded {len(excluded_by_observed_af)} variants > {args.max_observed_af}"
        )

    # Collect eligible carrier calls first so we can filter out in-frame split-MNV
    # pairs of non-ClinVar pLOF indels within <=10 bp in the same participant & gene.
    carrier_calls: List[Tuple[str, ParticipantInfo, VariantInfo, float]] = []
    sample_lof_indels: Dict[Tuple[str, str], List[Tuple[int, int, str]]] = defaultdict(list)

    for row in iter_rows(Path(args.sparse)):
        if len(row) < 3:
            continue
        if row[0].upper() == "VAR_ID":
            continue
        var_id, sample_id, alt_str = row[:3]
        if var_id in excluded_by_observed_af:
            continue
        sample_id = spec.normalize_sparse_id(sample_id)
        if not sample_id:
            continue
        try:
            alt_count = float(alt_str)
        except ValueError:
            continue
        if alt_count < args.min_alt:
            continue
        info = variant_map.get(var_id)
        if not info:
            continue
        sample_info = cohort.lookup_map.get(sample_id)
        if sample_info is None:
            continue
        carrier_calls.append((var_id, sample_info, info, alt_count))
        if (
            "clinvar" not in info.sources
            and "lof" in info.sources
            and info.indel_delta != 0
            and info.indel_delta % 3 != 0
            and info.pos >= 0
        ):
            for gene in info.genes:
                sample_lof_indels[(sample_info.output_id, gene)].append(
                    (info.pos, info.indel_delta, var_id)
                )

    inframe_mnv_exclusions: Set[Tuple[str, str]] = set()
    for (output_id, _gene), items in sample_lof_indels.items():
        if len(items) < 2:
            continue
        items_sorted = sorted(items, key=lambda x: x[0])
        i = 0
        while i < len(items_sorted):
            j = i + 1
            cluster = [items_sorted[i]]
            while j < len(items_sorted) and items_sorted[j][0] - items_sorted[j - 1][0] <= 10:
                cluster.append(items_sorted[j])
                j += 1
            if len(cluster) >= 2 and sum(c[1] for c in cluster) % 3 == 0:
                for _, _, vid in cluster:
                    inframe_mnv_exclusions.add((output_id, vid))
            i = j

    if inframe_mnv_exclusions:
        print(
            f"In-frame split-MNV pLOF filter: excluded {len(inframe_mnv_exclusions)} "
            f"carrier-variant calls across {len({o for o, _ in inframe_mnv_exclusions})} participants"
        )

    for var_id, sample_info, info, alt_count in carrier_calls:
        if (sample_info.output_id, var_id) in inframe_mnv_exclusions:
            continue
        path_class = pathogenicity_class(info.clnsig_label)
        if path_class == "plp":
            for disease in info.diseases:
                observed_plp_variants[disease].add(var_id)
                if "clinvar" in info.sources:
                    observed_plp_clinvar_variants[disease].add(var_id)
                else:
                    observed_plp_lof_variants[disease].add(var_id)
        elif path_class == "vus":
            for disease in info.diseases:
                observed_vus_variants[disease].add(var_id)
        elif path_class == "blb":
            for disease in info.diseases:
                observed_blb_variants[disease].add(var_id)
        for disease in info.diseases:
            key = (sample_info.output_id, disease)
            entry = sample_disease.get(key)
            genetic_status = classify_status(True)
            path_class = pathogenicity_class(info.clnsig_label)
            status = combined_status(genetic_status, path_class)
            status_value = status_rank(status)
            plp_src = "clinvar" if "clinvar" in info.sources else "lof"
            if entry is None:
                entry = {
                    "max_alt": alt_count,
                    "clnsig_rank": info.clnsig_rank,
                    "clnsig_label": info.clnsig_label,
                    "status": status,
                    "status_rank": status_value,
                    "status_pathogenicity": info.clnsig_label,
                    "genetic_status": genetic_status,
                    "path_class": path_class,
                    "plp_variants": {var_id} if path_class == "plp" else set(),
                    "plp_consequences": {info.consequence_category} if path_class == "plp" else set(),
                    "plp_genes": set(info.genes) if path_class == "plp" else set(),
                    "plp_sources": {plp_src} if path_class == "plp" else set(),
                }
                sample_disease[key] = entry
            else:
                if alt_count > entry["max_alt"]:
                    entry["max_alt"] = alt_count
                if info.clnsig_rank > entry["clnsig_rank"]:
                    entry["clnsig_rank"] = info.clnsig_rank
                    entry["clnsig_label"] = info.clnsig_label
                if status_value > entry["status_rank"]:
                    entry["status"] = status
                    entry["status_rank"] = status_value
                    entry["status_pathogenicity"] = info.clnsig_label
                    entry["genetic_status"] = genetic_status
                    entry["path_class"] = path_class
                if path_class == "plp":
                    entry["plp_variants"].add(var_id)
                    entry["plp_consequences"].add(info.consequence_category)
                    entry["plp_genes"].update(info.genes)
                    entry["plp_sources"].add(plp_src)

    plp_counts: Dict[str, int] = defaultdict(int)
    vus_counts: Dict[str, int] = defaultdict(int)
    blb_counts: Dict[str, int] = defaultdict(int)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_summary_dir = Path(args.out_summary)
    if out_summary_dir.suffix:
        print(
            f"Warning: --out-summary expects a directory; using parent {out_summary_dir.parent}"
        )
        out_summary_dir = out_summary_dir.parent
    out_summary_dir.mkdir(parents=True, exist_ok=True)
    out_summary_path = out_summary_dir / "carrier_summary.xlsx"
    out_variant_summary_path = out_summary_dir / "variant_summary.xlsx"

    with open(out_path, "w", encoding="utf-8") as out_handle:
        out_handle.write(
            f"{spec.output_id_column}\tDISEASE\tGENETIC_STATUS\t"
            "PATHOGENICITY_CLASS\tPLP_VARIANTS\tPLP_CONSEQUENCES\tPLP_GENES\tPLP_SOURCES\n"
        )
        for info in cohort.participants:
            for disease in diseases:
                key = (info.output_id, disease)
                entry = sample_disease.get(key)
                if entry:
                    genetic_status = entry["genetic_status"]
                    path_class = entry["path_class"]
                    plp_variants_out = "|".join(sorted(entry["plp_variants"]))
                    plp_consequences_out = "|".join(sorted(entry["plp_consequences"]))
                    plp_genes_out = "|".join(sorted(entry["plp_genes"]))
                    plp_sources_out = "|".join(sorted(entry["plp_sources"]))
                    if path_class == "plp":
                        plp_counts[disease] += 1
                    if path_class == "vus":
                        vus_counts[disease] += 1
                    if path_class == "blb":
                        blb_counts[disease] += 1
                else:
                    genetic_status = "noncarrier"
                    path_class = "none"
                    plp_variants_out = ""
                    plp_consequences_out = ""
                    plp_genes_out = ""
                    plp_sources_out = ""
                out_handle.write(
                    f"{info.output_id}\t{disease}\t"
                    f"{genetic_status}\t{path_class}\t{plp_variants_out}\t"
                    f"{plp_consequences_out}\t{plp_genes_out}\t{plp_sources_out}\n"
                )

    summary_df = pd.DataFrame(
        {
            "DISEASE": diseases,
            "PLP_COUNT": [plp_counts.get(d, 0) for d in diseases],
            "VUS_COUNT": [vus_counts.get(d, 0) for d in diseases],
            "BLB_COUNT": [blb_counts.get(d, 0) for d in diseases],
        }
    )
    summary_df.to_excel(out_summary_path, index=False)

    variant_summary_df = pd.DataFrame(
        {
            "DISEASE": diseases,
            "PLP_COUNT": [len(observed_plp_variants.get(d, set())) for d in diseases],
            "PLP_CLINVAR_COUNT": [
                len(observed_plp_clinvar_variants.get(d, set())) for d in diseases
            ],
            "PLP_LOF_COUNT": [
                len(observed_plp_lof_variants.get(d, set())) for d in diseases
            ],
            "VUS_COUNT": [len(observed_vus_variants.get(d, set())) for d in diseases],
            "BLB_COUNT": [len(observed_blb_variants.get(d, set())) for d in diseases],
        }
    )
    variant_summary_df.to_excel(out_variant_summary_path, index=False)

    print(f"Wrote participant classification: {out_path}")
    print(f"Wrote summary: {out_summary_path}")
    print(f"Wrote variant summary: {out_variant_summary_path}")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    run_classifier(args, DATASET_SPECS[args.dataset])


if __name__ == "__main__":
    main()
