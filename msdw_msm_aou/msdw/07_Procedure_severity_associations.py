import re
import sys
import textwrap
import warnings
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from statsmodels.tools.sm_exceptions import PerfectSeparationError

from config import TARGET_DISEASES
from utils import (
    PUBLICATION_COLORS,
    apply_display_names,
    apply_publication_style,
    compact_legend_kwargs,
    condition_sort_key,
    display_condition_name,
    fill_missing_cci,
    find_prediction_file,
    forest_disease_order,
    format_count_column,
    format_estimate_ci_column,
    format_p_column,
    get_non_ml_covariates,
    load_case_control_outcomes,
    random_effects_meta_analysis,
    report_plot_path,
    report_table_path,
    save_figure,
    zscore_series,
)


BASE_DIR = _REPO_ROOT
PROCEDURE_EVENTS_PATH = (
    BASE_DIR / "msdw" / "utilisation" / "procedures" / "procedures_severity_113025.parquet"
)

OUTPUT_CSV = report_table_path("07_procedure_severity_associations.csv")
OBSOLETE_COUNTS_CSV = report_table_path("07_procedure_severity_cohort_counts.csv")
OUTPUT_PLOT = report_plot_path("07_procedure_severity_associations.png")

MIN_N = 30
MIN_POSITIVE_N = 10
MIN_NEGATIVE_N = 10

PROXY_DISPLAY_NAMES = {
    "Alcohol septal ablation/transcatheter septal reduction": "Alcohol septal ablation",
    "Aortic root/ascending aortic repair or replacement": "Aortic root/ascending repair",
    "Colectomy/proctocolectomy": "Colectomy/proctocolectomy",
    "CNS AVM embolization": "CNS AVM embolization",
    "Heart transplantation": "Heart transplant",
    "ICD implantation/replacement": "ICD implant/replacement",
    "ICD/CRT-D implantation/replacement": "ICD/CRT-D implant/replacement",
    "Kidney transplantation": "Kidney transplant",
    "LDL/lipoprotein apheresis": "LDL/Lp(a) apheresis",
    "Liver transplantation": "Liver transplant",
    "LVAD/VAD implantation or replacement": "LVAD/VAD implant/replacement",
    "Neurofibroma/peripheral nerve sheath tumor excision": "Neurofibroma/PNST excision",
    "Non-CNS AVM embolization": "Non-CNS AVM embolization",
    "Proctectomy/rectal cancer resection": "Proctectomy/rectal resection",
    "Spinal deformity fusion": "Spinal fusion",
    "Ventricular tachycardia/ventricular ectopy ablation": "VT/VE ablation",
}

PROCEDURE_CPT_MAPPINGS = [
    (
        "Arrhythmogenic right ventricular cardiomyopathy",
        "ICD implantation/replacement",
        "33230 33231 33240 33249 33262 33263 33264 33270 33271",
    ),
    (
        "Arrhythmogenic right ventricular cardiomyopathy",
        "Ventricular tachycardia/ventricular ectopy ablation",
        "93654 93655",
    ),
    ("Arrhythmogenic right ventricular cardiomyopathy", "Heart transplantation", "33945"),
    (
        "Autosomal dominant polycystic kidney disease",
        "Kidney transplantation",
        "50360 50365",
    ),
    (
        "Autosomal dominant polycystic kidney disease",
        "Native nephrectomy",
        "50220 50225 50340 50546",
    ),
    (
        "Brugada syndrome",
        "ICD implantation/replacement",
        "33230 33231 33240 33249 33262 33263 33264 33270 33271",
    ),
    (
        "Familial dilated cardiomyopathy",
        "ICD/CRT-D implantation/replacement",
        "33224 33225 33230 33231 33240 33249 33262 33263 33264 33270 33271",
    ),
    (
        "Familial dilated cardiomyopathy",
        "LVAD/VAD implantation or replacement",
        "33975 33976 33979 33981 33982 33983",
    ),
    ("Familial dilated cardiomyopathy", "Heart transplantation", "33945"),
    ("Familial hypercholesterolemia", "LDL/lipoprotein apheresis", "36516"),
    (
        "Familial hypercholesterolemia",
        "PCI",
        "92920 92921 92924 92925 92928 92929 92930 92933 92934 92937 92938 "
        "92941 92943 92944 92945 92980 92981 92982 92984 92995 92996",
    ),
    (
        "Familial hypercholesterolemia",
        "CABG",
        "33510 33511 33512 33513 33514 33516 33517 33518 33519 33521 33522 "
        "33523 33533 33534 33535 33536",
    ),
    ("Familial hypertrophic cardiomyopathy", "Septal myectomy", "33416"),
    (
        "Familial hypertrophic cardiomyopathy",
        "Alcohol septal ablation/transcatheter septal reduction",
        "93583",
    ),
    (
        "Familial hypertrophic cardiomyopathy",
        "ICD implantation/replacement",
        "33230 33231 33240 33249 33262 33263 33264 33270 33271",
    ),
    ("Familial hypertrophic cardiomyopathy", "Heart transplantation", "33945"),
    (
        "Hereditary hemorrhagic telangiectasia",
        "Non-CNS AVM embolization",
        "37204 37242",
    ),
    ("Hereditary hemorrhagic telangiectasia", "CNS AVM embolization", "61624"),
    ("Hereditary hemorrhagic telangiectasia", "Liver transplantation", "47135"),
    (
        "Hereditary nonpolyposis colon cancer / Lynch syndrome",
        "Colectomy/proctocolectomy",
        "44140 44141 44143 44144 44145 44146 44147 44150 44151 44155 44156 "
        "44157 44158 44160 44204 44205 44206 44207 44208 44210 44211 44212",
    ),
    (
        "Hereditary nonpolyposis colon cancer / Lynch syndrome",
        "Proctectomy/rectal cancer resection",
        "45110 45111 45112 45113 45114 45116 45119 45123 45126 45395 45397",
    ),
    ("Hereditary spherocytosis", "Splenectomy", "38100 38101 38102 38120"),
    (
        "Hereditary spherocytosis",
        "Cholecystectomy",
        "47562 47563 47564 47600 47605 47610 47612 47620",
    ),
    (
        "Marfan syndrome",
        "Aortic root/ascending aortic repair or replacement",
        "33858 33859 33860 33863 33864",
    ),
    (
        "Neurofibromatosis type 1",
        "Neurofibroma/peripheral nerve sheath tumor excision",
        "64788 64790 64792",
    ),
    (
        "Neurofibromatosis type 1",
        "Spinal deformity fusion",
        "22800 22802 22804 22808 22810 22812",
    ),
]

RESULT_COLUMNS = [
    "Condition",
    "subset",
    "model_status",
    "n",
    "n_procedure",
    "n_no_procedure",
    "n_mapped_cpt_codes",
    "n_procedure_proxies",
    "procedure_proxies",
    "mapped_cpt_codes",
    "n_studies",
    "coef",
    "std_error",
    "ci_lower",
    "ci_upper",
    "odds_ratio",
    "or_ci_lower",
    "or_ci_upper",
    "p_value",
    "bonferroni_p_value",
    "tau2",
    "i2",
    "q_stat",
    "meta_method",
    "skip_detail",
]

SUBSET_ORDER = ["cases", "all_controls"]
SUBSET_LABELS = {
    "cases": "Cases",
    "all_controls": "Controls",
}
SUBSET_COLORS = {
    "cases": PUBLICATION_COLORS["case"],
    "all_controls": PUBLICATION_COLORS["control"],
}
SUBSET_SELECTORS = {
    "cases": lambda df: df[df["status"] == 1].copy(),
    "all_controls": lambda df: df[df["status"] == 0].copy(),
}

STATUS_LABELS = {
    "fit": "Fit",
    "meta_analysis": "Meta-analysis",
    "skipped_missing_prediction_file": "Skipped: missing prediction file",
    "skipped_model_fit_failed": "Skipped: model fit failed",
    "skipped_no_mapped_cpt_codes": "Skipped: no mapped CPT codes",
    "skipped_n_below_minimum": f"Skipped: N < {MIN_N}",
    "skipped_procedure_positive_below_minimum": f"Skipped: procedure n < {MIN_POSITIVE_N}",
    "skipped_procedure_negative_below_minimum": f"Skipped: no-procedure n < {MIN_NEGATIVE_N}",
}

apply_publication_style()


def _normalize_condition(value: str) -> str:
    value = re.sub(r"\s+", " ", str(value).strip().lower())
    if "/" in value:
        value = value.split("/", 1)[0].strip()
    return value


def load_procedure_map() -> pd.DataFrame:
    rows = []
    for disease, proxy, codes in PROCEDURE_CPT_MAPPINGS:
        for code in codes.split():
            rows.append(
                {
                    "Condition": _normalize_condition(disease),
                    "procedure_proxy": proxy,
                    "CONCEPT_CODE": code,
                }
            )

    if not rows:
        raise ValueError("No CPT mappings configured.")
    return pd.DataFrame(rows).drop_duplicates()


def build_procedure_lookup(procedure_map: pd.DataFrame) -> dict[str, set[str]]:
    procedure_events = pd.read_parquet(
        PROCEDURE_EVENTS_PATH,
        columns=["PERSON_ID", "CONCEPT_CODE"],
    )
    procedure_events["CONCEPT_CODE"] = procedure_events["CONCEPT_CODE"].astype(str).str.strip()

    lookup = {}
    for condition, mapping in procedure_map.groupby("Condition"):
        codes = set(mapping["CONCEPT_CODE"])
        person_ids = procedure_events.loc[
            procedure_events["CONCEPT_CODE"].isin(codes),
            "PERSON_ID",
        ]
        lookup[condition] = set(person_ids)
    return lookup


def load_covariates() -> pd.DataFrame:
    covariates = get_non_ml_covariates()[
        ["PERSON_ID", "age", "is_female", "years_followed", "cci_comorbidity_only"]
    ].copy()
    return fill_missing_cci(covariates)


def _mapping_payload(mapping: pd.DataFrame) -> dict:
    codes = sorted(mapping["CONCEPT_CODE"].unique())
    proxies = sorted(mapping["procedure_proxy"].unique())
    return {
        "n_mapped_cpt_codes": len(codes),
        "n_procedure_proxies": len(proxies),
        "procedure_proxies": "; ".join(proxies),
        "mapped_cpt_codes": ", ".join(codes),
    }


def _format_disease_proxy_label(condition: str, row: pd.Series | None) -> str:
    if condition == "ALL":
        return "Meta-analysis"

    disease_label = display_condition_name(condition)
    if row is None or "procedure_proxies" not in row.index or pd.isna(row["procedure_proxies"]):
        return disease_label

    proxies = [
        PROXY_DISPLAY_NAMES.get(proxy.strip(), proxy.strip())
        for proxy in str(row["procedure_proxies"]).split(";")
        if proxy.strip()
    ]
    if not proxies:
        return disease_label

    proxy_label = "; ".join(proxies)
    proxy_lines = textwrap.wrap(proxy_label, width=56, break_long_words=False)
    if len(proxy_lines) > 2:
        proxy_lines = [proxy_lines[0], textwrap.shorten(" ".join(proxy_lines[1:]), width=56)]
    return f"{disease_label}\n{chr(10).join(proxy_lines)}"


def _eligibility_status(n: int, n_procedure: int, n_no_procedure: int, n_codes: int) -> str:
    if n_codes == 0:
        return "skipped_no_mapped_cpt_codes"
    if n < MIN_N:
        return "skipped_n_below_minimum"
    if n_procedure < MIN_POSITIVE_N:
        return "skipped_procedure_positive_below_minimum"
    if n_no_procedure < MIN_NEGATIVE_N:
        return "skipped_procedure_negative_below_minimum"
    return "eligible"


def _fit_logistic(df: pd.DataFrame) -> dict | None:
    d = df[
        [
            "has_severity_procedure",
            "Predicted",
            "age",
            "is_female",
            "years_followed",
            "cci_comorbidity_only",
        ]
    ].copy()
    d = d.dropna(
        subset=["has_severity_procedure", "Predicted", "age", "is_female", "years_followed"]
    )
    if len(d) < MIN_N:
        return None

    y = d["has_severity_procedure"].astype(int)
    X = pd.concat(
        [
            zscore_series(d["Predicted"], ddof=0).rename("prediction_z"),
            zscore_series(d["age"], ddof=0).rename("age_z"),
            d[["is_female"]].apply(pd.to_numeric, errors="coerce"),
            zscore_series(d["years_followed"], ddof=0).rename("years_followed_z"),
            zscore_series(d["cci_comorbidity_only"], ddof=0).rename("cci_z"),
        ],
        axis=1,
    )
    valid = X.notna().all(axis=1) & y.notna()
    X = X.loc[valid]
    y = y.loc[valid]
    if len(y) < MIN_N:
        return None

    X = X.loc[:, X.nunique(dropna=False) > 1]
    if "prediction_z" not in X.columns:
        return None
    X = sm.add_constant(X, has_constant="add").astype(float)

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = sm.GLM(y.astype(float), X, family=sm.families.Binomial()).fit()
    except (PerfectSeparationError, np.linalg.LinAlgError, ValueError):
        return None

    if "prediction_z" not in model.params.index:
        return None
    if not np.isfinite(model.params["prediction_z"]) or not np.isfinite(model.bse["prediction_z"]):
        return None

    conf = model.conf_int().loc["prediction_z"]
    coef = float(model.params["prediction_z"])
    ci_lower = float(conf[0])
    ci_upper = float(conf[1])
    return {
        "coef": coef,
        "std_error": float(model.bse["prediction_z"]),
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "odds_ratio": float(np.exp(coef)),
        "or_ci_lower": float(np.exp(ci_lower)),
        "or_ci_upper": float(np.exp(ci_upper)),
        "p_value": float(model.pvalues["prediction_z"]),
    }


def _load_prediction_cases(condition: str) -> tuple[pd.DataFrame | None, str | None]:
    try:
        predictions = pd.read_csv(find_prediction_file(condition))
    except FileNotFoundError as exc:
        return None, str(exc)

    required = {"PERSON_ID", "Predicted", "status"}
    missing = required - set(predictions.columns)
    if missing:
        return None, f"Missing required prediction columns: {sorted(missing)}"

    predictions["status"] = pd.to_numeric(predictions["status"], errors="coerce")
    return predictions[["PERSON_ID", "Predicted", "status"]].copy(), None


def _row(
    condition: str,
    subset: str,
    model_status: str,
    n: int,
    n_procedure: int,
    n_no_procedure: int,
    mapping: pd.DataFrame,
) -> dict:
    result = {
        "Condition": condition,
        "subset": subset,
        "model_status": model_status,
        "n": n,
        "n_procedure": n_procedure,
        "n_no_procedure": n_no_procedure,
    }
    result.update(_mapping_payload(mapping))
    return result


def run_analysis() -> pd.DataFrame:
    procedure_map = load_procedure_map()
    procedure_lookup = build_procedure_lookup(procedure_map)
    covariates = load_covariates()

    rows = []
    for condition in sorted(TARGET_DISEASES, key=condition_sort_key):
        mapping = procedure_map[procedure_map["Condition"] == condition].copy()
        procedure_ids = procedure_lookup.get(condition, set())
        predictions, prediction_error = _load_prediction_cases(condition)

        if predictions is None:
            for subset in SUBSET_ORDER:
                result = _row(
                    condition,
                    subset,
                    "skipped_missing_prediction_file",
                    0,
                    0,
                    0,
                    mapping,
                )
                result["skip_detail"] = prediction_error
                rows.append(result)
            continue

        outcomes = load_case_control_outcomes(condition)[["PERSON_ID", "status"]]
        df = predictions.merge(
            outcomes,
            on="PERSON_ID",
            how="inner",
            suffixes=("", "_outcome"),
        )
        if "status_outcome" in df.columns:
            mismatch = df["status"].ne(df["status_outcome"])
            if mismatch.any():
                raise ValueError(f"Status mismatch after merging outcomes for {condition}.")
            df = df.drop(columns=["status_outcome"])
        df = df.merge(covariates, on="PERSON_ID", how="left")
        df["Condition"] = condition
        df["has_severity_procedure"] = df["PERSON_ID"].isin(procedure_ids).astype(int)

        for subset, selector in SUBSET_SELECTORS.items():
            subset_df = selector(df)
            n = len(subset_df)
            n_procedure = int(subset_df["has_severity_procedure"].sum()) if not subset_df.empty else 0
            n_no_procedure = int(n - n_procedure)
            model_status = _eligibility_status(
                n,
                n_procedure,
                n_no_procedure,
                len(mapping["CONCEPT_CODE"].unique()),
            )
            result = _row(condition, subset, model_status, n, n_procedure, n_no_procedure, mapping)

            if model_status == "eligible":
                fit = _fit_logistic(subset_df)
                if fit is None:
                    result["model_status"] = "skipped_model_fit_failed"
                else:
                    result.update(fit)
                    result["model_status"] = "fit"
            rows.append(result)

    results_df = pd.DataFrame(rows)
    fit_mask = results_df["model_status"] == "fit"
    results_df["bonferroni_p_value"] = np.nan
    for subset in SUBSET_ORDER:
        subset_fit = fit_mask & (results_df["subset"] == subset)
        p_values = pd.to_numeric(results_df.loc[subset_fit, "p_value"], errors="coerce")
        valid = p_values.notna()
        if valid.any():
            _, adjusted_p_values, _, _ = multipletests(
                p_values.loc[valid],
                method="bonferroni",
            )
            results_df.loc[p_values.index[valid], "bonferroni_p_value"] = adjusted_p_values

    pooled_rows = []
    for subset in SUBSET_ORDER:
        fit_rows = results_df[
            (results_df["model_status"] == "fit") & (results_df["subset"] == subset)
        ]
        if len(fit_rows) < 2:
            continue
        pooled = random_effects_meta_analysis(
            fit_rows,
            condition_label="ALL",
            subset=subset,
            model_status="meta_analysis",
        )
        if not pooled.empty:
            pooled["n_procedure"] = int(fit_rows["n_procedure"].sum())
            pooled["n_no_procedure"] = int(fit_rows["n_no_procedure"].sum())
            pooled["odds_ratio"] = np.exp(pooled["coef"])
            pooled["or_ci_lower"] = np.exp(pooled["ci_lower"])
            pooled["or_ci_upper"] = np.exp(pooled["ci_upper"])
            pooled["bonferroni_p_value"] = np.nan
            pooled_rows.append(pooled)

    if pooled_rows:
        results_df = pd.concat([results_df, *pooled_rows], ignore_index=True, sort=False)

    subset_order = {name: idx for idx, name in enumerate(SUBSET_ORDER)}
    results_df["_subset_order"] = results_df["subset"].map(subset_order)
    results_df["_condition_order"] = results_df["Condition"].map(
        lambda condition: (-1, "") if condition == "ALL" else condition_sort_key(condition)
    )
    results_df = results_df.sort_values(["_subset_order", "_condition_order"], kind="stable")
    results_df = results_df.drop(columns=["_subset_order", "_condition_order"])
    return results_df.reindex(columns=RESULT_COLUMNS)


def plot_forest(results_df: pd.DataFrame, output_path: Path) -> None:
    plot_df = results_df[
        results_df["model_status"].isin(["fit", "meta_analysis"])
        & results_df["odds_ratio"].notna()
    ].copy()
    if plot_df.empty:
        return

    available_by_subset = [
        set(plot_df.loc[plot_df["subset"] == subset, "Condition"])
        for subset in SUBSET_ORDER
    ]
    shared_conditions = set.intersection(*available_by_subset) if available_by_subset else set()
    plot_df = plot_df[plot_df["Condition"].isin(shared_conditions)].copy()
    if plot_df.empty:
        return

    disease_order = forest_disease_order(plot_df["Condition"].unique())
    y_base = np.arange(len(disease_order))
    offsets = {
        subset: np.linspace(0.14, -0.14, len(SUBSET_ORDER))[idx]
        for idx, subset in enumerate(SUBSET_ORDER)
    }

    fig_height = max(3.8, 0.52 * len(disease_order))
    fig, ax = plt.subplots(figsize=(9.5, fig_height))
    for subset in SUBSET_ORDER:
        subset_df = plot_df[plot_df["subset"] == subset].set_index("Condition")
        values = []
        lowers = []
        uppers = []
        for condition in disease_order:
            if condition in subset_df.index:
                row = subset_df.loc[condition]
                values.append(float(row["odds_ratio"]))
                lowers.append(float(row["or_ci_lower"]))
                uppers.append(float(row["or_ci_upper"]))
            else:
                values.append(np.nan)
                lowers.append(np.nan)
                uppers.append(np.nan)

        value_arr = np.array(values, dtype=float)
        low_arr = np.array(lowers, dtype=float)
        up_arr = np.array(uppers, dtype=float)
        ax.errorbar(
            value_arr,
            y_base + offsets[subset],
            xerr=np.vstack([value_arr - low_arr, up_arr - value_arr]),
            fmt="o",
            color=SUBSET_COLORS[subset],
            ecolor=SUBSET_COLORS[subset],
            elinewidth=1.3,
            capsize=0,
            label=SUBSET_LABELS[subset],
        )

        for j, condition in enumerate(disease_order):
            if condition in subset_df.index:
                row = subset_df.loc[condition]
                adjusted_p = (
                    row["bonferroni_p_value"]
                    if "bonferroni_p_value" in row.index
                    else np.nan
                )
                if (
                    pd.notna(adjusted_p)
                    and adjusted_p < 0.05
                    and pd.notna(row["or_ci_upper"])
                ):
                    ax.annotate(
                        "*",
                        xy=(row["or_ci_upper"], j + offsets[subset]),
                        xytext=(2, 0),
                        textcoords="offset points",
                        color=SUBSET_COLORS[subset],
                        va="center",
                        ha="left",
                    )

    label_rows = plot_df.drop_duplicates(subset=["Condition"]).set_index("Condition")
    ax.axvline(1, color="black", linestyle="--", linewidth=1)
    ax.set_xlabel("Odds ratio per 1-SD higher predicted expressivity (95% CI)")
    ax.set_yticks(y_base)
    ax.set_yticklabels(
        [
            _format_disease_proxy_label(
                condition,
                label_rows.loc[condition] if condition in label_rows.index else None,
            )
            for condition in disease_order
        ],
    )
    ax.tick_params(axis="y", pad=4)
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    ax.legend(
        **compact_legend_kwargs(loc="upper right"),
    )
    fig.tight_layout()
    save_figure(fig, output_path, dpi=300)
    plt.close(fig)


def format_results_table(results_df: pd.DataFrame) -> pd.DataFrame:
    export_df = apply_display_names(results_df, {"Condition": "condition", "subset": "subset"})
    meta_mask = export_df["Condition"] == "Meta-analysis"
    if "n_studies" in export_df.columns:
        export_df.loc[meta_mask, "Condition"] = (
            "Meta-analysis (n="
            + pd.to_numeric(export_df.loc[meta_mask, "n_studies"], errors="coerce")
            .fillna(0)
            .astype(int)
            .astype(str)
            + ")"
        )

    export_df["Status"] = export_df["model_status"].map(STATUS_LABELS).fillna(
        export_df["model_status"]
    )
    export_df["Odds ratio (95% CI)"] = format_estimate_ci_column(
        export_df,
        "odds_ratio",
        "or_ci_lower",
        "or_ci_upper",
        decimals=2,
    )
    export_df["P value"] = format_p_column(export_df["p_value"])
    export_df["Bonferroni p value"] = format_p_column(export_df["bonferroni_p_value"])

    for col in [
        "n",
        "n_procedure",
        "n_no_procedure",
    ]:
        export_df[col] = format_count_column(export_df[col])

    export_df = export_df.rename(
        columns={
            "Condition": "Disease",
            "subset": "Subset",
            "n": "N",
            "n_procedure": "Procedure n",
            "n_no_procedure": "No-procedure n",
            "procedure_proxies": "Procedure proxies",
        }
    )
    ordered_cols = [
        "Disease",
        "Subset",
        "Status",
        "N",
        "Procedure n",
        "No-procedure n",
        "Procedure proxies",
        "Odds ratio (95% CI)",
        "P value",
        "Bonferroni p value",
    ]
    return export_df[[col for col in ordered_cols if col in export_df.columns]]


def main() -> None:
    results_df = run_analysis()
    format_results_table(results_df).to_csv(OUTPUT_CSV, index=False)
    if OBSOLETE_COUNTS_CSV.exists():
        OBSOLETE_COUNTS_CSV.unlink()
    plot_forest(results_df, OUTPUT_PLOT)
    n_fit = int((results_df["model_status"] == "fit").sum())
    n_meta = int((results_df["model_status"] == "meta_analysis").sum())
    print(f"Wrote association results to {OUTPUT_CSV}")
    print(f"Wrote forest plot to {OUTPUT_PLOT}")
    print(f"Fit {n_fit} disease-specific models and {n_meta} meta-analysis models.")


if __name__ == "__main__":
    main()
