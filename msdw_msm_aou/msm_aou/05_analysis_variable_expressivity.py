import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
if (_REPO_ROOT / "config.py").is_file() and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from config import parse_dataset_arg
from utils import (
    add_fdr_columns,
    apply_display_names,
    apply_publication_style,
    compact_legend_kwargs,
    condition_sort_key,
    display_condition_name,
    forest_disease_order,
    format_count_column,
    format_count_column_masked,
    format_number_column,
    format_p_column,
    save_figure,
)

OUTCOMES = ["prediction", "overall_pct"]
OUTCOME_LABELS = {
    "prediction": "Predicted expressivity",
    "overall_pct": "Composite burden",
}
OUTCOME_COLORS = {
    "prediction": "#4E79A7",
    "overall_pct": "#E15759",
}
MIN_GENOTYPE_SIZE = 2
MIN_DISPERSION_GENOTYPE_SIZE = 5
MIN_GENOTYPES = 2
N_PERMUTATIONS = 10_000
SEED = 42

CFG = parse_dataset_arg(sys.argv)
IS_AOU = CFG["name"] == "aou"
_fmt_count = format_count_column_masked if IS_AOU else format_count_column
ID = CFG["id_col"]

PARTICIPANT_CLASSIFICATION = CFG["carrier_status"]
PREDICTIONS_PATH = CFG["predictions"]
STATUS_PATH = CFG["status"]
PHENOTYPES = CFG["phenotypes"]
OUTPUT_CSV = CFG["out_05_csv"]
OUTPUT_PLOT = CFG["out_05_plot"]

apply_publication_style()


def load_inputs() -> pd.DataFrame:
    carriers = pd.read_csv(
        PARTICIPANT_CLASSIFICATION,
        sep="\t",
        usecols=[ID, "DISEASE", "PATHOGENICITY_CLASS", "PLP_VARIANTS"],
    ).rename(columns={"DISEASE": "Condition", "PATHOGENICITY_CLASS": "path_class"})
    carriers = carriers[carriers["path_class"] == "plp"].copy()
    carriers = carriers[carriers["PLP_VARIANTS"].notna() & (carriers["PLP_VARIANTS"] != "")].copy()

    predictions = pd.read_parquet(
        PREDICTIONS_PATH,
        columns=[ID, "Condition", "prediction"],
    )

    status = pd.read_parquet(
        STATUS_PATH,
        columns=[ID, "Condition", "status"],
    ).rename(columns={"status": "case_status"})
    status["case_status"] = pd.to_numeric(status["case_status"], errors="coerce")

    phenotypes = pd.read_parquet(
        PHENOTYPES,
        columns=[ID, "Condition", "overall_pct"],
    )

    df = carriers.merge(predictions, on=[ID, "Condition"], how="left")
    df = df.merge(status, on=[ID, "Condition"], how="left")
    df = df.merge(phenotypes, on=[ID, "Condition"], how="left")

    for col in ["prediction", "overall_pct", "case_status"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def compute_eta_squared(values: np.ndarray, groups: np.ndarray) -> float:
    grand_mean = values.mean()
    ss_total = np.sum((values - grand_mean) ** 2)
    if ss_total == 0:
        return np.nan
    _, indices = np.unique(groups, return_inverse=True)
    group_sums = np.bincount(indices, weights=values)
    group_counts = np.bincount(indices).astype(float)
    ss_between = np.sum(group_counts * (group_sums / group_counts - grand_mean) ** 2)
    return float(ss_between / ss_total)


def compute_within_genotype_dispersion(
    subset: pd.DataFrame,
    outcome: str,
    min_genotype_size: int = MIN_DISPERSION_GENOTYPE_SIZE,
) -> dict:
    valid = subset.dropna(subset=[outcome, "PLP_VARIANTS"]).copy()
    if valid.empty:
        return {
            "n_dispersion_genotypes": 0,
            "median_within_variant_p10_p90_range": np.nan,
        }

    genotype_counts = valid["PLP_VARIANTS"].value_counts()
    dispersion_genotypes = genotype_counts[genotype_counts >= min_genotype_size].index
    if len(dispersion_genotypes) == 0:
        return {
            "n_dispersion_genotypes": 0,
            "median_within_variant_p10_p90_range": np.nan,
        }

    ranges = []
    for genotype in dispersion_genotypes:
        values = valid.loc[valid["PLP_VARIANTS"] == genotype, outcome].to_numpy(dtype=float)
        ranges.append(float(np.percentile(values, 90) - np.percentile(values, 10)))

    n_dispersion = int(len(dispersion_genotypes))
    return {
        "n_dispersion_genotypes": n_dispersion,
        "median_within_variant_p10_p90_range": float(np.median(ranges)),
    }



def permutation_test(
    values: np.ndarray,
    groups: np.ndarray,
    n_permutations: int = N_PERMUTATIONS,
    seed: int = SEED,
) -> dict:
    observed_eta2 = compute_eta_squared(values, groups)
    if np.isnan(observed_eta2):
        return {
            "eta_squared": np.nan,
            "permutation_p_value": np.nan,
        }

    n = len(values)
    _, group_indices = np.unique(groups, return_inverse=True)
    k = int(group_indices.max() + 1)
    group_counts = np.bincount(group_indices).astype(float)
    grand_mean = values.mean()
    ss_total = np.sum((values - grand_mean) ** 2)

    indicator = np.zeros((n, k))
    indicator[np.arange(n), group_indices] = 1.0

    rng = np.random.default_rng(seed)
    perm_values = np.tile(values, (n_permutations, 1))
    rng.permuted(perm_values, axis=1, out=perm_values)

    perm_group_sums = perm_values @ indicator
    perm_group_means = perm_group_sums / group_counts
    perm_ss_between = np.sum(
        group_counts * (perm_group_means - grand_mean) ** 2, axis=1,
    )
    perm_eta2 = perm_ss_between / ss_total

    count_ge = int(np.sum(perm_eta2 >= observed_eta2))
    p_value = (count_ge + 1) / (n_permutations + 1)
    return {
        "eta_squared": observed_eta2,
        "permutation_p_value": p_value,
    }


def run_analysis(df: pd.DataFrame) -> pd.DataFrame:
    results = []
    for condition in sorted(df["Condition"].unique(), key=condition_sort_key):
        cond_df = df[df["Condition"] == condition].copy()
        for outcome in OUTCOMES:
            subset = cond_df.dropna(subset=[outcome, "PLP_VARIANTS"])
            if subset.empty:
                continue

            genotype_counts = subset["PLP_VARIANTS"].value_counts()
            multi_genotypes = genotype_counts[genotype_counts >= MIN_GENOTYPE_SIZE].index
            n_singletons = int((genotype_counts < MIN_GENOTYPE_SIZE).sum())
            n_singleton_carriers = int(genotype_counts[genotype_counts < MIN_GENOTYPE_SIZE].sum())
            dispersion_fields = compute_within_genotype_dispersion(subset, outcome)

            analysis_df = subset[subset["PLP_VARIANTS"].isin(multi_genotypes)].copy()
            n_genotypes = len(multi_genotypes)
            n_carriers = len(analysis_df)

            if n_genotypes < MIN_GENOTYPES or n_carriers < 4:
                results.append({
                    "Condition": condition,
                    "outcome": outcome,
                    "n_carriers_total": len(subset),
                    "n_carriers_analyzed": n_carriers,
                    "n_genotypes": n_genotypes,
                    "n_singleton_genotypes": n_singletons,
                    "n_singleton_carriers": n_singleton_carriers,
                    "eta_squared": np.nan,
                    "permutation_p_value": np.nan,
                    **dispersion_fields,
                })
                continue

            values = analysis_df[outcome].values.astype(float)
            groups = analysis_df["PLP_VARIANTS"].values

            result = permutation_test(values, groups)
            null_eta2 = (n_genotypes - 1) / (n_carriers - 1) if n_carriers > 1 else np.nan
            results.append({
                "Condition": condition,
                "outcome": outcome,
                "n_carriers_total": len(subset),
                "n_carriers_analyzed": n_carriers,
                "n_genotypes": n_genotypes,
                "n_singleton_genotypes": n_singletons,
                "n_singleton_carriers": n_singleton_carriers,
                "null_eta2": null_eta2,
                **result,
                **dispersion_fields,
            })
            print(
                f"  {condition} / {outcome}: "
                f"n={n_carriers}, genotypes={n_genotypes}, "
                f"eta2={result['eta_squared']:.4f}, "
                f"p={result['permutation_p_value']:.4f}"
            )

    return pd.DataFrame(results)


def plot_results(results_df: pd.DataFrame, output_path: Path) -> None:
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    plot_df = results_df[results_df["eta_squared"].notna()].copy()
    if plot_df.empty:
        return

    fig, axes = plt.subplots(1, len(OUTCOMES), figsize=(12, 5), sharey=True)
    if len(OUTCOMES) == 1:
        axes = [axes]

    order = forest_disease_order(plot_df["Condition"].unique())
    y_pos = np.arange(len(order))

    for ax, outcome in zip(axes, OUTCOMES):
        outcome_df = plot_df[plot_df["outcome"] == outcome].set_index("Condition")
        eta2_vals = []
        null_vals = []
        colors = []
        for condition in order:
            if condition in outcome_df.index:
                row = outcome_df.loc[condition]
                eta2_vals.append(row["eta_squared"])
                q = row.get("q_value", np.nan)
                is_sig = pd.notna(q) and q < 0.05
                colors.append(OUTCOME_COLORS[outcome] if is_sig else "#AAAAAA")
                null_vals.append(float(row.get("null_eta2", np.nan)))
            else:
                eta2_vals.append(np.nan)
                colors.append("#AAAAAA")
                null_vals.append(np.nan)

        eta2_arr = np.array(eta2_vals, dtype=float)
        null_arr = np.array(null_vals, dtype=float)

        ax.barh(y_pos, eta2_arr, color=colors, height=0.6, edgecolor="white")

        for i in range(len(order)):
            null = null_arr[i]
            if np.isfinite(null):
                ax.vlines(null, i - 0.32, i + 0.32, colors="black", linewidth=1.2,
                          linestyles="dashed", zorder=4)

        for i, condition in enumerate(order):
            if condition in outcome_df.index:
                row = outcome_df.loc[condition]
                n = int(row["n_carriers_analyzed"])
                g = int(row["n_genotypes"])
                eta2 = eta2_arr[i]
                x_ref = eta2 if np.isfinite(eta2) else 0.0
                if IS_AOU and n < 20:
                    annotation = "n<20, g<20"
                else:
                    annotation = f"n={n}, g={g}"
                ax.text(
                    x_ref + 0.012,
                    i,
                    annotation,
                    va="center",
                    fontsize=8,
                    color="#555555",
                )

        finite_x = np.concatenate([
            eta2_arr[np.isfinite(eta2_arr)],
            null_arr[np.isfinite(null_arr)],
        ])
        x_max = float(np.max(finite_x)) if len(finite_x) > 0 else 1.0
        ax.set_xlim(0, x_max + 0.22)

        ax.set_yticks(y_pos)
        ax.set_yticklabels([display_condition_name(c) for c in order])
        ax.set_xlabel("Unadjusted one-way ANOVA R\u00b2 (\u03b7\u00b2)")
        ax.set_title(OUTCOME_LABELS.get(outcome, outcome))
        ax.axvline(0, color="black", linewidth=0.5)
        ax.grid(axis="x", linestyle="--", alpha=0.3)

        legend_elements = [
            Patch(facecolor=OUTCOME_COLORS[outcome], label="Bonferroni p < 0.05"),
            Patch(facecolor="#AAAAAA", label="Not significant"),
            Line2D([0], [0], color="black", linewidth=1.5, linestyle="dashed", label="Null \u03b7\u00b2"),
        ]
        ax.legend(
            handles=legend_elements,
            **compact_legend_kwargs(loc="lower right"),
        )

    fig.tight_layout()
    save_figure(fig, output_path)
    plt.close(fig)


def main() -> None:
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PLOT.parent.mkdir(parents=True, exist_ok=True)

    print("Loading data...")
    df = load_inputs()
    print(f"Loaded {len(df)} P/LP/pLOF carriers across {df['Condition'].nunique()} diseases")

    print("Running permutation tests...")
    results_df = run_analysis(df)

    if results_df.empty:
        print("No results generated.")
        return

    testable = results_df[results_df["permutation_p_value"].notna()]
    if not testable.empty:
        results_df = add_fdr_columns(
            results_df,
            p_col="permutation_p_value",
            group_cols=["outcome"],
            q_col="q_value",
        )
    else:
        results_df["q_value"] = np.nan

    outcome_order = {name: idx for idx, name in enumerate(OUTCOMES)}
    results_df["_outcome_order"] = results_df["outcome"].map(outcome_order)
    results_df["_condition_order"] = results_df["Condition"].map(condition_sort_key)
    results_df = results_df.sort_values(
        ["_outcome_order", "_condition_order"],
        kind="stable",
    ).drop(columns=["_outcome_order", "_condition_order"])

    export_df = apply_display_names(
        results_df,
        {"Condition": "condition", "outcome": "metric"},
    )
    for col in [
        "n_carriers_total", "n_carriers_analyzed", "n_genotypes",
        "n_singleton_genotypes", "n_singleton_carriers", "n_dispersion_genotypes",
    ]:
        export_df[col] = _fmt_count(export_df[col])
    for col in [
        "eta_squared", "null_eta2", "median_within_variant_p10_p90_range",
    ]:
        export_df[col] = format_number_column(export_df[col], decimals=3)
    export_df["q_value"] = format_p_column(export_df["q_value"])
    export_df = export_df.drop(
        columns=["permutation_p_value"],
    )
    export_df = export_df.rename(columns={
        "Condition": "Disease",
        "outcome": "Outcome",
        "n_carriers_total": "Total P/LP/pLOF carriers",
        "n_carriers_analyzed": "Recurrent-variant carriers",
        "n_genotypes": "Recurrent genotypes (n >= 2)",
        "n_dispersion_genotypes": "Genotypes for dispersion (n >= 5)",
        "n_singleton_genotypes": "Singleton genotypes",
        "n_singleton_carriers": "Singleton carriers",
        "null_eta2": "Null R2 (eta squared)",
        "eta_squared": "Variant R2 (eta squared)",
        "q_value": "Permutation Bonferroni p value",
        "median_within_variant_p10_p90_range": "Median within-variant 10th-90th range",
    })
    export_df = export_df[
        [
            "Disease",
            "Outcome",
            "Total P/LP/pLOF carriers",
            "Recurrent-variant carriers",
            "Recurrent genotypes (n >= 2)",
            "Null R2 (eta squared)",
            "Variant R2 (eta squared)",
            "Permutation Bonferroni p value",
            "Genotypes for dispersion (n >= 5)",
            "Median within-variant 10th-90th range",
        ]
    ]
    export_df.to_csv(OUTPUT_CSV, index=False)
    print(f"Wrote results to {OUTPUT_CSV}")

    plot_results(results_df, OUTPUT_PLOT)
    print(f"Wrote plot to {OUTPUT_PLOT}")


if __name__ == "__main__":
    main()
