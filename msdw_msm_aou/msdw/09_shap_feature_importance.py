"""Exact out-of-fold TreeSHAP feature importance for the 12 MSDW expressivity models."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import spearmanr

from config import ML_INPUT_PATH, TARGET_DISEASES
from utils import (
    condition_sort_key,
    display_condition_name,
    get_features,
    get_fold,
    load_prediction_cohorts,
    models_dir_for_disease,
    report_table_path,
)

INPUT_FILE = _REPO_ROOT / ML_INPUT_PATH
OUTPUT_CSV = report_table_path("09_shap_feature_importance.csv")

FEATURE_LABELS = {
    "age": "Age",
    "gender": "Sex",
    "albumin": "Albumin",
    "alp": "ALP",
    "alt": "ALT",
    "ast": "AST",
    "baso_abs": "Basophils",
    "bili_total": "Total bilirubin",
    "bmi": "BMI",
    "bp_diastolic": "DBP",
    "bp_systolic": "SBP",
    "bun": "BUN",
    "calcium": "Calcium",
    "chloride": "Chloride",
    "chol_total": "Total cholesterol",
    "co2_total": "Total CO2",
    "creatinine": "Creatinine",
    "eos_abs": "Eosinophils",
    "glucose": "Glucose",
    "hba1c": "HbA1c",
    "hdl_chol": "HDL cholesterol",
    "height": "Height",
    "hematocrit": "Hematocrit",
    "hemoglobin": "Hemoglobin",
    "ldl_chol": "LDL cholesterol",
    "lymph_abs": "Lymphocytes",
    "mch": "MCH",
    "mchc": "MCHC",
    "mcv": "MCV",
    "mono_abs": "Monocytes",
    "neut_abs": "Neutrophils",
    "platelet_count": "Platelets",
    "potassium": "Potassium",
    "protein_total": "Total protein",
    "pulse_rate": "Heart rate",
    "rdw": "RDW",
    "sodium": "Sodium",
    "spo2": "SpO2",
    "triglycerides": "Triglycerides",
    "wbc_count": "WBC",
    "weight": "Weight",
}

MAX_SHAP_SAMPLES_PER_DISEASE = 3000
SEED = 42


def _feature_category(name: str) -> str:
    if name in {"age", "gender"}:
        return "Demographics"
    if name.startswith("V") and name[1:].isdigit():
        return "ICD-10 embeddings"
    return "Vitals & labs"


def _feature_display(name: str) -> str:
    if name.startswith("V") and name[1:].isdigit():
        return f"ICD emb {name}"
    return FEATURE_LABELS.get(name, name)


def compute_oof_shap_for_disease(disease: str) -> tuple[pd.DataFrame, dict]:
    """Compute out-of-fold TreeSHAP contributions on matched MSDW cases & controls."""
    _, matched_df = load_prediction_cohorts(input_path=str(INPUT_FILE), disease_name=disease)
    X, _, groups, feature_names = get_features(matched_df)
    groups_fixed = groups.copy().fillna(matched_df["PERSON_ID"])
    folds = groups_fixed.apply(get_fold).to_numpy()

    # Subsample matched cohort if very large (e.g., FH/HCM) while keeping all cases up to cap
    if len(matched_df) > MAX_SHAP_SAMPLES_PER_DISEASE:
        rng = np.random.default_rng(SEED)
        idx = np.sort(rng.choice(len(matched_df), size=MAX_SHAP_SAMPLES_PER_DISEASE, replace=False))
        X = X.iloc[idx].reset_index(drop=True)
        folds = folds[idx]

    models_dir = models_dir_for_disease(disease)
    n_samples, n_features = X.shape
    shap_values = np.zeros((n_samples, n_features), dtype=float)

    for fold in range(5):
        te = np.where(folds == fold)[0]
        if len(te) == 0:
            continue
        X_te = X.iloc[te]
        fold_files = sorted(models_dir.glob(f"model_outer{fold + 1}_inner*.json"))
        if not fold_files:
            continue
        fold_shap = np.zeros((len(te), n_features), dtype=float)
        for mf in fold_files:
            booster = xgb.Booster()
            booster.load_model(str(mf))
            expected = booster.feature_names
            X_eval = X_te[list(expected)] if expected is not None else X_te
            dmat = xgb.DMatrix(X_eval, enable_categorical=True)
            contribs = booster.predict(dmat, pred_contribs=True)[:, :-1]
            # Realign columns to feature_names if needed
            if expected is not None and list(expected) != list(feature_names):
                col_idx = [list(expected).index(f) for f in feature_names]
                contribs = contribs[:, col_idx]
            fold_shap += contribs
        shap_values[te] = fold_shap / len(fold_files)

    mean_abs = np.mean(np.abs(shap_values), axis=0)
    total_abs = float(np.sum(mean_abs)) or 1.0

    rows = []
    for i, feat in enumerate(feature_names):
        cat = _feature_category(feat)
        vals = pd.to_numeric(X[feat], errors="coerce")
        valid = vals.notna()
        if valid.sum() >= 20 and vals.loc[valid].nunique() > 1 and np.std(shap_values[valid, i]) > 0:
            rho, _ = spearmanr(vals.loc[valid], shap_values[valid, i])
        else:
            rho = np.nan
        rows.append({
            "Condition": disease,
            "Feature": feat,
            "Feature_display": _feature_display(feat),
            "Category": cat,
            "Mean_abs_SHAP": float(mean_abs[i]),
            "Share_pct": float(mean_abs[i] / total_abs * 100.0),
            "Direction_rho": float(rho) if pd.notna(rho) else np.nan,
        })

    feat_df = pd.DataFrame(rows).sort_values("Mean_abs_SHAP", ascending=False).reset_index(drop=True)
    feat_df["Rank"] = np.arange(1, len(feat_df) + 1)

    cat_shares = feat_df.groupby("Category")["Share_pct"].sum().to_dict()
    top_labs = feat_df[feat_df["Category"] == "Vitals & labs"].head(3)
    top_all = feat_df.head(3)
    summary = {
        "Condition": disease,
        "Vitals_labs_pct": cat_shares.get("Vitals & labs", 0.0),
        "ICD_emb_pct": cat_shares.get("ICD-10 embeddings", 0.0),
        "Demographics_pct": cat_shares.get("Demographics", 0.0),
        "Top3_all": "; ".join(
            f"{r['Feature_display']} ({r['Share_pct']:.1f}%)" for _, r in top_all.iterrows()
        ),
        "Top3_labs": "; ".join(
            f"{r['Feature_display']} ({'+' if (pd.notna(r['Direction_rho']) and r['Direction_rho'] > 0) else '-' if pd.notna(r['Direction_rho']) else ''}{r['Share_pct']:.1f}%)"
            for _, r in top_labs.iterrows()
        ),
    }
    return feat_df, summary


def main() -> None:
    all_feat_frames = []
    summaries = []
    for disease in sorted(TARGET_DISEASES, key=condition_sort_key):
        print(f"Computing out-of-fold TreeSHAP for {disease}...")
        feat_df, summary = compute_oof_shap_for_disease(disease)
        all_feat_frames.append(feat_df)
        summaries.append(summary)
        print(
            f"  Vitals/labs={summary['Vitals_labs_pct']:.1f}%, "
            f"ICD emb={summary['ICD_emb_pct']:.1f}%, "
            f"Top labs: {summary['Top3_labs']}"
        )

    feat_all = pd.concat(all_feat_frames, ignore_index=True)
    summary_df = pd.DataFrame(summaries)

    # Export clean top-10 features per disease + category shares
    export_rows = []
    for cond in sorted(TARGET_DISEASES, key=condition_sort_key):
        srow = summary_df[summary_df["Condition"] == cond].iloc[0]
        sub = feat_all[feat_all["Condition"] == cond].head(10)
        for _, r in sub.iterrows():
            direction = (
                "Positive" if (pd.notna(r["Direction_rho"]) and r["Direction_rho"] >= 0)
                else "Negative" if pd.notna(r["Direction_rho"])
                else ""
            )
            export_rows.append({
                "Disease": display_condition_name(cond),
                "Rank": int(r["Rank"]),
                "Feature": r["Feature_display"],
                "Category": r["Category"],
                "Mean |SHAP|": round(r["Mean_abs_SHAP"], 5),
                "SHAP share (%)": round(r["Share_pct"], 2),
                "Direction (Spearman rho)": round(r["Direction_rho"], 3) if pd.notna(r["Direction_rho"]) else np.nan,
                "Direction": direction,
                "Disease vitals/labs share (%)": round(srow["Vitals_labs_pct"], 1),
                "Disease ICD embedding share (%)": round(srow["ICD_emb_pct"], 1),
            })

    export_df = pd.DataFrame(export_rows)
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    export_df.to_csv(OUTPUT_CSV, index=False)
    print(f"Saved SHAP table to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
