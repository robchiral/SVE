import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import xgboost as xgb
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score

_REPO_ROOT = Path(__file__).resolve().parents[1]
if (_REPO_ROOT / "config.py").is_file() and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from config import parse_dataset_arg
from utils import (
    apply_publication_style,
    bootstrap_ci,
    condition_sort_key,
    display_condition_name,
    forest_disease_order,
    format_count_column,
    format_count_column_masked,
    format_estimate_ci_column,
    save_figure,
)


CFG = parse_dataset_arg(sys.argv)
IS_AOU = CFG["name"] == "aou"
_fmt_count = format_count_column_masked if IS_AOU else format_count_column
ID = CFG["id_col"]
DATASET_LABEL = CFG["display_name"]

TIMEPOINT = sys.argv[2] if len(sys.argv) > 2 else "current"
if TIMEPOINT not in {"current", "old"}:
    raise SystemExit(f"Usage: python {Path(sys.argv[0]).name} {{msm|aou}} [current|old]")

if TIMEPOINT == "old":
    INPUT_PATH = CFG["ml_input_old"]
    PREDICTIONS_OUTPUT = CFG["predictions_old"]
else:
    INPUT_PATH = CFG["ml_input"]
    PREDICTIONS_OUTPUT = CFG["predictions"]

STATUS_PATH = CFG["status"]
PHENO_PATH = CFG["phenotypes"]
MODELS_DIR = CFG["models_dir"]
OUTPUT_RESULTS = CFG["out_00_results"]
OUTPUT_PLOT = CFG["out_00_plot"]
CARRIER_STATUS = CFG["carrier_status"]

MIN_PERFORMANCE_CASES = 10
PLOT_SUBSETS = {"dx"}
SUBSET_ORDER = ["dx", "plp_dx"]
SUBSET_LABELS = {
    "dx": "Diagnosis code",
    "plp_dx": "Diagnosis code + P/LP/pLOF",
}
SPEARMAN_COLS = ["overall_pct"]


def load_data(input_path: Path, status_path: Path, phenotypes_path: Path):
    print(f"Loading {DATASET_LABEL} data...")
    df_input = pd.read_parquet(input_path)
    df_input = df_input.drop(columns=["status"], errors="ignore")

    df_status = pd.read_parquet(status_path, columns=[ID, "Condition", "status"])
    df_status["status"] = pd.to_numeric(df_status["status"], errors="coerce")
    df_status = df_status[df_status["status"].isin([0, 1])].copy()
    df_input = df_input.merge(df_status, on=[ID, "Condition"], how="left")

    df_pheno = pd.read_parquet(
        phenotypes_path,
        columns=[ID, "Condition", "overall_pct"],
    )

    return df_input, df_pheno


def load_carrier_status(carrier_path: Path) -> pd.DataFrame:
    print("Loading carrier classifications...")
    usecols = [ID, "DISEASE", "GENETIC_STATUS", "PATHOGENICITY_CLASS"]
    carriers = pd.read_csv(carrier_path, sep="\t", usecols=usecols)
    carriers = carriers.rename(
        columns={
            "DISEASE": "Condition",
            "GENETIC_STATUS": "genetic_status",
            "PATHOGENICITY_CLASS": "path_class",
        }
    )
    carriers["genetic_status"] = carriers["genetic_status"].fillna("noncarrier").str.lower()
    carriers["path_class"] = carriers["path_class"].fillna("none").str.lower()
    return carriers[[ID, "Condition", "genetic_status", "path_class"]]


def get_disease_models(models_root: Path) -> list[Path]:
    disease_dirs = [d for d in models_root.iterdir() if d.is_dir()]
    return sorted(disease_dirs, key=lambda p: p.name)


def predict_for_disease(disease_dir: Path, df_input, df_pheno, df_carriers):
    disease_name = disease_dir.name.replace("_", " ")
    print(f"\nProcessing {disease_name}...")

    mask = df_input["Condition"] == disease_name
    df_disease_input = df_input[mask].copy()

    if df_disease_input.empty:
        print(f"  No input data found for {disease_name} in {DATASET_LABEL} cohort.")
        return None

    pheno_mask = df_pheno["Condition"] == disease_name
    df_disease_pheno = df_pheno[pheno_mask].copy()

    carriers_mask = df_carriers["Condition"] == disease_name
    df_disease_carriers = df_carriers.loc[
        carriers_mask,
        [ID, "genetic_status", "path_class"],
    ].copy()

    df_merged = df_disease_input.merge(
        df_disease_pheno[[ID, *SPEARMAN_COLS]],
        on=ID,
        how="left",
    )
    df_merged = df_merged.merge(df_disease_carriers, on=ID, how="left")
    df_merged["genetic_status"] = df_merged["genetic_status"].fillna("no_genetic_data")
    df_merged["path_class"] = df_merged["path_class"].fillna("no_genetic_data")

    metadata_cols = [
        "Condition",
        ID,
        "status",
        *SPEARMAN_COLS,
        "genetic_status",
        "path_class",
    ]

    feature_cols = [c for c in df_merged.columns if c not in metadata_cols]

    X = df_merged[feature_cols].copy()

    model_files = sorted(disease_dir.glob("*.json"))

    if not model_files:
        print(f"  No models found in {disease_dir}")
        return None

    print(f"  Found {len(model_files)} models.")

    preds_accum = np.zeros(len(X))
    n_models = 0

    for model_file in model_files:
        model = xgb.XGBRegressor()
        model.load_model(str(model_file))

        expected = model.get_booster().feature_names
        if expected is not None and list(X.columns) != list(expected):
            missing = [f for f in expected if f not in X.columns]
            if missing:
                raise ValueError(
                    f"Input is missing features expected by model: {missing}"
                )
            X = X[list(expected)]

        preds = model.predict(X)

        preds_accum += preds
        n_models += 1

    avg_preds = preds_accum / n_models

    # Percentile rank among all subjects with a prediction for this disease (0–1)
    prediction_pct = rankdata(avg_preds, method="average") / len(avg_preds)

    common_controls_mask = (
        (df_merged["status"] == 0)
        & (df_merged["genetic_status"] == "noncarrier")
    )

    dx_cases_mask = df_merged["status"] == 1
    plp_dx_cases_mask = dx_cases_mask & (df_merged["path_class"] == "plp")

    subset_defs = [
        ("dx", dx_cases_mask),
        ("plp_dx", plp_dx_cases_mask),
    ]

    subset_rows = []
    if TIMEPOINT == "old":
        subset_defs = []

    for key, cases_mask in subset_defs:
        subset_mask = cases_mask | common_controls_mask
        labels = cases_mask.loc[subset_mask].astype(int)
        scores = avg_preds[subset_mask.to_numpy()]

        auroc = np.nan
        auroc_lo, auroc_hi = np.nan, np.nan
        if len(labels) >= 10 and labels.nunique() > 1:
            auroc = roc_auc_score(labels, scores)
            auroc_lo, auroc_hi = bootstrap_ci("auroc", labels, scores)

        sp = {}
        sp_lo = {}
        sp_hi = {}
        for col in SPEARMAN_COLS:
            sp_mask = cases_mask & df_merged[col].notna()
            if sp_mask.sum() >= 10:
                y1 = df_merged.loc[sp_mask, col]
                y2 = avg_preds[sp_mask.to_numpy()]
                sp[col], _ = spearmanr(y1, y2)
                sp_lo[col], sp_hi[col] = bootstrap_ci("spearman", y1, y2)
            else:
                sp[col] = np.nan
                sp_lo[col], sp_hi[col] = np.nan, np.nan

        n_cases = int(cases_mask.sum())
        n_controls = int(common_controls_mask.sum())
        label = SUBSET_LABELS[key]
        print(f"  {label}: n_cases={n_cases}, n_controls={n_controls}, AUROC={auroc:.4f}")
        for col in SPEARMAN_COLS:
            print(f"    Spearman ({col}): {sp[col]:.4f}")

        subset_rows.append({
            "Subset": key,
            "Disease": disease_name,
            "N_Cases": n_cases,
            "N_Controls": n_controls,
            "N_Subjects": n_cases + n_controls,
            "AUROC": auroc,
            "AUROC_Lo": auroc_lo,
            "AUROC_Hi": auroc_hi,
            **{f"Spearman_{col}": sp[col] for col in SPEARMAN_COLS},
            **{f"Spearman_{col}_Lo": sp_lo[col] for col in SPEARMAN_COLS},
            **{f"Spearman_{col}_Hi": sp_hi[col] for col in SPEARMAN_COLS},
        })

    preds_df = df_merged[
        [
            ID,
            "Condition",
            "status",
            "genetic_status",
            "path_class",
            *SPEARMAN_COLS,
        ]
    ].copy()
    preds_df["Condition"] = disease_name
    preds_df["prediction"] = avg_preds
    preds_df["prediction_pct"] = prediction_pct

    return subset_rows, preds_df


def plot_performance(results: list[dict], output_path: Path) -> None:
    apply_publication_style()

    auroc_rows = []
    spearman_rows = []
    for row in results:
        if row["Subset"] not in PLOT_SUBSETS or row["N_Cases"] < MIN_PERFORMANCE_CASES:
            continue
        disease = display_condition_name(row["Disease"])
        subset = SUBSET_LABELS[row["Subset"]]
        if pd.notna(row["AUROC"]):
            auroc_rows.append({
                "Disease": disease, "Subset": subset, 
                "AUROC": row["AUROC"], 
                "AUROC_Lo": row["AUROC_Lo"], 
                "AUROC_Hi": row["AUROC_Hi"]
            })
        sp_val = row["Spearman_overall_pct"]
        if pd.notna(sp_val):
            spearman_rows.append({
                "Disease": disease, "Subset": subset, 
                "Spearman rho": sp_val,
                "Case_Spearman_Lo": row["Spearman_overall_pct_Lo"],
                "Case_Spearman_Hi": row["Spearman_overall_pct_Hi"]
            })

    auroc_df = pd.DataFrame(auroc_rows)
    spearman_df = pd.DataFrame(spearman_rows)
    if auroc_df.empty and spearman_df.empty:
        return

    all_diseases: set[str] = set()
    for df_tmp in [auroc_df, spearman_df]:
        if not df_tmp.empty:
            all_diseases.update(df_tmp["Disease"].unique())
    disease_order = forest_disease_order(all_diseases)

    fig_height = max(4, 0.45 * len(disease_order))
    fig, (ax_auroc, ax_sp) = plt.subplots(1, 2, figsize=(14, fig_height), sharey=True)

    if not auroc_df.empty:
        subsets = auroc_df["Subset"].unique().tolist()
        n_subsets = len(subsets)
        palette = sns.color_palette(n_colors=n_subsets)
        labeled_subsets = set()
        for j, disease in enumerate(disease_order):
            for s_idx, subset in enumerate(subsets):
                row = auroc_df[(auroc_df["Disease"] == disease) & (auroc_df["Subset"] == subset)]
                if not row.empty:
                    val = row["AUROC"].iloc[0]
                    low = row["AUROC_Lo"].iloc[0]
                    high = row["AUROC_Hi"].iloc[0]
                    offset = 0 if n_subsets == 1 else 0.2 - (0.4 * s_idx / (n_subsets - 1))
                    y_pos = j + offset
                    if pd.notna(val) and pd.notna(low) and pd.notna(high):
                        xerr = [[max(0.0, val - low)], [max(0.0, high - val)]]
                        ax_auroc.errorbar(val, y_pos, xerr=xerr, fmt="o", color=palette[s_idx], markersize=6, capsize=0, elinewidth=1.3)
                    elif pd.notna(val):
                        ax_auroc.plot(val, y_pos, "o", color=palette[s_idx], markersize=6)
        ax_auroc.axvline(0.5, color="black", linestyle="--", linewidth=1)
        ax_auroc.set_yticks(range(len(disease_order)))
        ax_auroc.set_yticklabels(disease_order)
        ax_auroc.set_xlabel("AUROC")
        ax_auroc.set_ylabel("")
        ax_auroc.set_title("")
        ax_auroc.grid(axis="x", linestyle="--", alpha=0.3)
    else:
        ax_auroc.axis("off")

    if not spearman_df.empty:
        subsets = spearman_df["Subset"].unique().tolist()
        n_subsets = len(subsets)
        palette = sns.color_palette(n_colors=n_subsets)
        labeled_subsets = set()
        for j, disease in enumerate(disease_order):
            for s_idx, subset in enumerate(subsets):
                row = spearman_df[(spearman_df["Disease"] == disease) & (spearman_df["Subset"] == subset)]
                if not row.empty:
                    val = row["Spearman rho"].iloc[0]
                    low = row["Case_Spearman_Lo"].iloc[0]
                    high = row["Case_Spearman_Hi"].iloc[0]
                    offset = 0 if n_subsets == 1 else 0.2 - (0.4 * s_idx / (n_subsets - 1))
                    y_pos = j + offset
                    if pd.notna(val) and pd.notna(low) and pd.notna(high):
                        xerr = [[max(0.0, val - low)], [max(0.0, high - val)]]
                        ax_sp.errorbar(val, y_pos, xerr=xerr, fmt="o", color=palette[s_idx], markersize=6, capsize=0, elinewidth=1.3)
                    elif pd.notna(val):
                        ax_sp.plot(val, y_pos, "o", color=palette[s_idx], markersize=6)
        ax_sp.axvline(0, color="black", linestyle="--", linewidth=1)
        ax_sp.set_yticks(range(len(disease_order)))
        ax_sp.set_yticklabels(disease_order)
        ax_sp.set_xlabel("Composite burden Spearman ρ (cases only)")
        ax_sp.set_ylabel("")
        ax_sp.set_title("")
        ax_sp.grid(axis="x", linestyle="--", alpha=0.3)
    else:
        ax_sp.axis("off")

    fig.tight_layout()
    save_figure(fig, output_path)
    plt.close(fig)
    print(f"Performance plot saved to {output_path}")


def save_predictions(df_preds: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ext = output_path.suffix.lower()
    if ext == ".csv":
        df_preds.to_csv(output_path, index=False)
    else:
        df_preds.to_parquet(output_path, index=False)


def main():
    df_input, df_pheno = load_data(INPUT_PATH, STATUS_PATH, PHENO_PATH)
    df_carriers = load_carrier_status(CARRIER_STATUS)
    disease_dirs = get_disease_models(MODELS_DIR)

    results = []
    predictions = []

    for disease_dir in disease_dirs:
        res = predict_for_disease(disease_dir, df_input, df_pheno, df_carriers)
        if res:
            subset_rows, preds_df = res
            results.extend(subset_rows)
            predictions.append(preds_df)

    if results:
        df_res = pd.DataFrame(results)
        df_res["_subset_order"] = df_res["Subset"].map(
            {k: i for i, k in enumerate(SUBSET_ORDER)}
        )
        df_res["_disease_order"] = df_res["Disease"].map(condition_sort_key)
        df_res = df_res.sort_values(
            ["_subset_order", "_disease_order"],
            kind="stable",
        ).drop(columns=["_subset_order", "_disease_order"])
        df_res["Disease"] = df_res["Disease"].map(display_condition_name)
        df_res["Subset"] = df_res["Subset"].map(SUBSET_LABELS)
        df_res["AUROC_CI"] = format_estimate_ci_column(df_res, "AUROC", "AUROC_Lo", "AUROC_Hi", decimals=3)
        for col in SPEARMAN_COLS:
            df_res[f"Spearman_{col}_CI"] = format_estimate_ci_column(
                df_res, f"Spearman_{col}", f"Spearman_{col}_Lo", f"Spearman_{col}_Hi", decimals=3
            )
            
        df_res = df_res[df_res["N_Cases"] >= MIN_PERFORMANCE_CASES]
        ordered_cols = [
            "Subset",
            "Disease",
            "N_Subjects",
            "N_Cases",
            "N_Controls",
            "AUROC_CI",
            "Spearman_overall_pct_CI",
        ]
        df_res = df_res[ordered_cols]
        df_res = df_res.rename(
            columns={
                "Subset": "Cohort",
                "N_Subjects": "n",
                "N_Cases": "Case n",
                "N_Controls": "Control n",
                "AUROC_CI": "AUROC (95% CI)",
                "Spearman_overall_pct_CI": "Composite burden Spearman rho (95% CI)",
            }
        )
        for col in ["n", "Case n", "Control n"]:
            df_res[col] = _fmt_count(df_res[col])
        out_ext = OUTPUT_RESULTS.suffix.lower()
        OUTPUT_RESULTS.parent.mkdir(parents=True, exist_ok=True)
        if out_ext in {".xlsx", ".xls"}:
            df_res.to_excel(OUTPUT_RESULTS, index=False)
        else:
            df_res.to_csv(OUTPUT_RESULTS, index=False)
        print(f"\nResults saved to {OUTPUT_RESULTS}")
        print(df_res)

        plot_performance(results, OUTPUT_PLOT)
    else:
        print("No results generated.")

    if predictions:
        df_preds = pd.concat(predictions, ignore_index=True)
        save_predictions(df_preds, PREDICTIONS_OUTPUT)
        print(f"\nPredictions saved to {PREDICTIONS_OUTPUT}")


if __name__ == "__main__":
    main()
