import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

_REPO_ROOT = Path(__file__).resolve().parents[1]
if (_REPO_ROOT / "config.py").is_file() and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from config import parse_dataset_arg
from utils import (
    apply_display_names,
    apply_publication_style,
    classify_variant,
    compact_legend_kwargs,
    compute_lab_expressing,
    condition_sort_key,
    display_condition_name,
    format_count_column,
    format_count_column_masked,
    format_median_iqr,
    format_number_column,
    format_p_column,
    save_figure,
)

OUTCOMES = ["prediction_pct", "overall_pct"]
OUTCOME_LABELS = {
    "prediction_pct": "Predicted expressivity percentile",
    "overall_pct": "Composite burden",
}
GROUP_ORDER = [
    "Penetrant P/LP/pLOF",
    "Non-penetrant P/LP/pLOF",
    "VUS",
    "B/LB",
    "Noncarriers",
]
EXCLUDED_POSSIBLE_GROUP = "Possible penetrant P/LP/pLOF (excluded)"
_STANDARD_COLORS = mpl.rcParamsDefault["axes.prop_cycle"].by_key()["color"]
GROUP_COLORS = dict(zip(GROUP_ORDER, _STANDARD_COLORS))
MIN_GROUP = 10

CFG = parse_dataset_arg(sys.argv)
IS_AOU = CFG["name"] == "aou"
_fmt_count = format_count_column_masked if IS_AOU else format_count_column
ID = CFG["id_col"]

PARTICIPANT_CLASSIFICATION = CFG["carrier_status"]
PREDICTIONS_PATH = CFG["predictions"]
STATUS_PATH = CFG["status"]
PHENOTYPES = CFG["phenotypes"]
LABS_PATH = CFG["labs"]
DISEASE_LAB_MAP = CFG["disease_lab_map"]
DEMOG_PATH = CFG["demog"]
OUTPUT_CSV = CFG["out_06_csv"]
OUTPUT_PLOT = CFG["out_06_plot"]

apply_publication_style()


def load_inputs() -> pd.DataFrame:
    carriers = pd.read_csv(
        PARTICIPANT_CLASSIFICATION,
        sep="\t",
        usecols=[ID, "DISEASE", "GENETIC_STATUS", "PATHOGENICITY_CLASS"],
    ).rename(
        columns={
            "DISEASE": "Condition",
            "GENETIC_STATUS": "genetic_status",
            "PATHOGENICITY_CLASS": "path_class",
        }
    )
    carriers["variant_category"] = classify_variant(
        carriers["path_class"],
        carriers["genetic_status"],
    )

    predictions = pd.read_parquet(
        PREDICTIONS_PATH,
        columns=[ID, "Condition", "prediction_pct"],
    )

    status = pd.read_parquet(
        STATUS_PATH,
        columns=[ID, "Condition", "status"],
    ).rename(columns={"status": "case_status"})
    status["case_status"] = pd.to_numeric(status["case_status"], errors="coerce")

    phenotypes = pd.read_parquet(
        PHENOTYPES,
        columns=[ID, "Condition", "hpo_id", "overall_pct"],
    )

    df = carriers.merge(predictions, on=[ID, "Condition"], how="left")
    df = df.merge(status, on=[ID, "Condition"], how="left")
    df = df.merge(phenotypes, on=[ID, "Condition"], how="left")

    for col in ["prediction_pct", "overall_pct", "hpo_id", "case_status"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    lab_expr = compute_lab_expressing(ID, DISEASE_LAB_MAP, LABS_PATH, DEMOG_PATH)
    lab_expr["_meets_lab_criteria"] = True
    df = df.merge(lab_expr, on=[ID, "Condition"], how="left")
    df["_meets_lab_criteria"] = df["_meets_lab_criteria"].fillna(False)

    plp_mask = df["variant_category"] == "P/LP"
    penetrant = plp_mask & ((df["case_status"] == 1) | df["_meets_lab_criteria"])
    possible_penetrant = plp_mask & ~penetrant & (df["hpo_id"].fillna(0) > 0)
    non_penetrant = plp_mask & ~penetrant & ~possible_penetrant
    df["group"] = np.select(
        [
            penetrant,
            possible_penetrant,
            non_penetrant,
            df["variant_category"] == "VUS",
            df["variant_category"] == "B/LB",
            df["variant_category"] == "noncarrier",
        ],
        [
            "Penetrant P/LP/pLOF",
            EXCLUDED_POSSIBLE_GROUP,
            "Non-penetrant P/LP/pLOF",
            "VUS",
            "B/LB",
            "Noncarriers",
        ],
        default="Unknown",
    )

    return df


def compute_distribution_stats(df: pd.DataFrame) -> pd.DataFrame:
    results = []
    for condition in sorted(df["Condition"].unique(), key=condition_sort_key):
        cond_df = df[df["Condition"] == condition]
        for outcome in OUTCOMES:
            for group_label in GROUP_ORDER:
                vals = cond_df.loc[cond_df["group"] == group_label, outcome].dropna().values.astype(float)
                if len(vals) == 0:
                    continue
                mean_val = float(np.mean(vals))
                results.append({
                    "Condition": condition,
                    "outcome": outcome,
                    "group": group_label,
                    "n": len(vals),
                    "median": float(np.median(vals)),
                    "iqr_lower": float(np.percentile(vals, 25)),
                    "iqr_upper": float(np.percentile(vals, 75)),
                    "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan,
                    "cv": float(np.std(vals, ddof=1) / mean_val) if len(vals) > 1 and mean_val > 0 else np.nan,
                    "pct_10": float(np.percentile(vals, 10)),
                    "pct_90": float(np.percentile(vals, 90)),
                })
    return pd.DataFrame(results)


def compute_mwu_tests(df: pd.DataFrame) -> pd.DataFrame:
    """One-sided MWU: penetrant P/LP/pLOF > non-penetrant P/LP/pLOF."""
    results = []
    for condition in sorted(df["Condition"].unique(), key=condition_sort_key):
        cond_df = df[df["Condition"] == condition]
        for outcome in OUTCOMES:
            pen_vals = cond_df.loc[
                cond_df["group"] == "Penetrant P/LP/pLOF", outcome
            ].dropna().values.astype(float)
            non_vals = cond_df.loc[
                cond_df["group"] == "Non-penetrant P/LP/pLOF", outcome
            ].dropna().values.astype(float)
            if len(pen_vals) >= MIN_GROUP and len(non_vals) >= MIN_GROUP:
                stat, p = mannwhitneyu(pen_vals, non_vals, alternative="greater")
                results.append({
                    "Condition": condition,
                    "outcome": outcome,
                    "mwu_p_value": float(p),
                    "n_penetrant_mwu": len(pen_vals),
                    "n_nonpenetrant_mwu": len(non_vals),
                })
    mwu_df = pd.DataFrame(results)
    if not mwu_df.empty:
        n_tests = len(mwu_df)
        mwu_df["mwu_p_adj"] = (mwu_df["mwu_p_value"] * n_tests).clip(upper=1.0)
    return mwu_df


def plot_distributions(
    df: pd.DataFrame,
    stats_df: pd.DataFrame,
    mwu_df: pd.DataFrame,
    output_path: Path,
) -> None:
    qualifying = stats_df[stats_df["n"] >= MIN_GROUP]
    valid_conditions = set(qualifying["Condition"].unique())

    if not valid_conditions:
        return

    # Alphabetical disease order, displayed top-to-bottom on an inverted y-axis.
    order = sorted(valid_conditions, key=condition_sort_key)
    n_diseases = len(order)
    y_spacing = 0.90
    y_pos = {cond: i * y_spacing for i, cond in enumerate(order)}

    n_groups = len(GROUP_ORDER)
    # Negative offset appears higher on the inverted y-axis; penetrant P/LP/pLOF is first.
    offsets = np.linspace(-0.28, 0.28, n_groups)
    group_offsets = dict(zip(GROUP_ORDER, offsets))
    violin_width = 0.10
    y_pad = max(abs(offsets)) + violin_width / 2 + 0.08

    # Pre-index significant results for quick lookup: (Condition, outcome) → True
    sig_set = set()
    if not mwu_df.empty and "mwu_p_adj" in mwu_df.columns:
        sig_set = set(
            mwu_df.loc[mwu_df["mwu_p_adj"] < 0.05, ["Condition", "outcome"]]
            .itertuples(index=False, name=None)
        )

    n_cols = len(OUTCOMES)
    fig, axes = plt.subplots(
        1, n_cols,
        figsize=(7 * n_cols, max(4, 0.44 * n_diseases + 1.6)),
        sharey=True,
    )
    if n_cols == 1:
        axes = [axes]

    def _violin_sample(values, condition, group, outcome, max_points=4000):
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]
        if len(values) <= max_points:
            return values
        seed_text = f"{condition}:{group}:{outcome}"
        seed = sum((i + 1) * ord(char) for i, char in enumerate(seed_text))
        rng = np.random.default_rng(seed)
        return rng.choice(values, size=max_points, replace=False)

    for col_idx, outcome in enumerate(OUTCOMES):
        ax = axes[col_idx]

        # Track penetrant P/LP/pLOF IQR upper per condition for asterisk placement
        pen_iqr_upper: dict[str, float] = {}

        for group in GROUP_ORDER:
            grp_stats = stats_df[
                (stats_df["outcome"] == outcome) & (stats_df["group"] == group)
            ].set_index("Condition")

            medians, lowers, uppers, ys = [], [], [], []
            for cond in order:
                if cond not in grp_stats.index:
                    continue
                row = grp_stats.loc[cond]
                if row["n"] < MIN_GROUP:
                    continue
                raw_vals = df.loc[
                    (df["Condition"] == cond) & (df["group"] == group),
                    outcome,
                ].dropna().values.astype(float)
                violin_vals = _violin_sample(raw_vals, cond, group, outcome)
                y = y_pos[cond] + group_offsets[group]
                if len(violin_vals) >= 2 and np.nanmax(violin_vals) > np.nanmin(violin_vals):
                    violin = ax.violinplot(
                        [violin_vals],
                        positions=[y],
                        vert=False,
                        widths=violin_width,
                        showmeans=False,
                        showmedians=False,
                        showextrema=False,
                    )
                    for body in violin["bodies"]:
                        body.set_facecolor(GROUP_COLORS[group])
                        body.set_edgecolor(GROUP_COLORS[group])
                        body.set_alpha(0.20)
                        body.set_linewidth(0.6)
                        body.set_zorder(2)
                medians.append(row["median"])
                lowers.append(row["iqr_lower"])
                uppers.append(row["iqr_upper"])
                ys.append(y)
                if group == "Penetrant P/LP/pLOF":
                    pen_iqr_upper[cond] = float(row["iqr_upper"])

            if not medians:
                continue

            med_arr = np.array(medians, dtype=float)
            xerr = np.vstack([
                med_arr - np.array(lowers, dtype=float),
                np.array(uppers, dtype=float) - med_arr,
            ])
            ax.errorbar(
                med_arr, ys,
                xerr=xerr, fmt="x",
                color=GROUP_COLORS[group], ecolor=GROUP_COLORS[group],
                capsize=0, markersize=4, elinewidth=0.9,
                label=group, zorder=3,
            )

        # Asterisks for Bonferroni-significant penetrant > non-penetrant P/LP/pLOF
        for cond in order:
            if (cond, outcome) in sig_set and cond in pen_iqr_upper:
                x_ast = pen_iqr_upper[cond] + 0.02
                y_ast = y_pos[cond] + group_offsets["Penetrant P/LP/pLOF"]
                ax.text(
                    x_ast, y_ast, "*",
                    color=GROUP_COLORS["Penetrant P/LP/pLOF"],
                    ha="left", va="center", fontsize=16, fontweight="bold", zorder=4,
                )

        ax.set_yticks([y_pos[cond] for cond in order])
        if col_idx == 0:
            ax.set_yticklabels(
                [display_condition_name(c) for c in order],
            )
        else:
            ax.tick_params(labelleft=False)
        ax.set_ylim(y_pos[order[-1]] + y_pad, y_pos[order[0]] - y_pad)
        ax.grid(axis="x", linestyle="--", alpha=0.3)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Within-disease percentile")
        ax.set_title(OUTCOME_LABELS.get(outcome, outcome))
        ax.set_xlim(-0.02, 1.05)

    handles = [
        Line2D(
            [0], [0],
            marker="s",
            linestyle="",
            color=GROUP_COLORS[group],
            markerfacecolor=GROUP_COLORS[group],
            markeredgecolor=GROUP_COLORS[group],
            markersize=5,
            label=group,
        )
        for group in GROUP_ORDER
    ]
    labels = GROUP_ORDER
    axes[0].legend(
        handles,
        labels,
        **compact_legend_kwargs(loc="upper left", ncol=1, handlelength=0.8),
    )

    fig.tight_layout()
    save_figure(fig, output_path)
    plt.close(fig)


def main() -> None:
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PLOT.parent.mkdir(parents=True, exist_ok=True)

    print("Loading data...")
    df = load_inputs()
    counts = df["group"].value_counts()
    excluded_possible = int(counts.get(EXCLUDED_POSSIBLE_GROUP, 0))
    print(
        f"Loaded {len(df)} participant-condition rows across {df['Condition'].nunique()} diseases: "
        + ", ".join(f"{counts.get(g, 0)} {g}" for g in GROUP_ORDER)
        + f", {excluded_possible} possible penetrant P/LP/pLOF excluded"
    )

    print("Computing distribution statistics...")
    stats_df = compute_distribution_stats(df)

    print("Running Penetrant vs Non-penetrant MWU tests...")
    mwu_df = compute_mwu_tests(df)
    if not mwu_df.empty:
        n_tests = len(mwu_df)
        n_sig = int((mwu_df["mwu_p_adj"] < 0.05).sum())
        print(f"  {n_sig}/{n_tests} Bonferroni-significant (alpha=0.05/{n_tests}={0.05/n_tests:.4f})")

    if stats_df.empty:
        print("No results generated.")
        return

    # Merge MWU results into main stats table
    if not mwu_df.empty:
        stats_df = stats_df.merge(
            mwu_df[["Condition", "outcome", "mwu_p_adj"]],
            on=["Condition", "outcome"],
            how="left",
        )
    else:
        stats_df["mwu_p_adj"] = np.nan

    export_df = apply_display_names(
        stats_df,
        {"Condition": "condition", "outcome": "metric"},
    )
    export_df["Median (IQR)"] = export_df.apply(
        lambda row: format_median_iqr(
            row["median"], row["iqr_lower"], row["iqr_upper"], decimals=3,
        ),
        axis=1,
    )
    export_df = export_df.drop(columns=["median", "iqr_lower", "iqr_upper", "sd", "cv"])
    export_df["pct_10"] = format_number_column(export_df["pct_10"], decimals=3)
    export_df["pct_90"] = format_number_column(export_df["pct_90"], decimals=3)
    export_df["n"] = _fmt_count(export_df["n"])
    export_df["mwu_p_adj"] = format_p_column(export_df["mwu_p_adj"])
    export_df = export_df.rename(columns={
        "Condition": "Disease",
        "outcome": "Outcome",
        "group": "Group",
        "n": "n",
        "pct_10": "10th percentile",
        "pct_90": "90th percentile",
        "mwu_p_adj": "Bonferroni-corrected p value (penetrant vs non-penetrant P/LP/pLOF)",
    })
    column_order = [
        "Disease", "Outcome", "Group", "n",
        "Median (IQR)", "10th percentile", "90th percentile",
        "Bonferroni-corrected p value (penetrant vs non-penetrant P/LP/pLOF)",
    ]
    ordered_cols = [c for c in column_order if c in export_df.columns]
    other_cols = [c for c in export_df.columns if c not in ordered_cols]
    export_df = export_df[ordered_cols + other_cols]
    export_df.to_csv(OUTPUT_CSV, index=False)
    print(f"Wrote results to {OUTPUT_CSV}")

    plot_distributions(df, stats_df, mwu_df, OUTPUT_PLOT)
    print(f"Wrote plot to {OUTPUT_PLOT}")


if __name__ == "__main__":
    main()
