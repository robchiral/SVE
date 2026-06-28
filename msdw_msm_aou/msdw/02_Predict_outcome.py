import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import GroupKFold

from config import ML_INPUT_PATH, ML_RESULTS_DIR, TARGET_DISEASES
from utils import (
    get_features,
    get_fold,
    load_prediction_cohorts,
    models_dir_for_disease,
    prediction_path,
)

BASE_DIR = _REPO_ROOT
INPUT_FILE = BASE_DIR / ML_INPUT_PATH
RESULTS_DIR = BASE_DIR / ML_RESULTS_DIR
OBJECTIVE = "reg:logistic"


def _prepare_feature_matrix(df, feature_names):
    X = df[feature_names].copy()
    if "gender" in X.columns and X["gender"].dtype == "object":
        X["gender"] = X["gender"].astype("category")
    return X


def run_nested_cv(X, y, groups, ids, disease_name, status):
    print(f"\nStarting Nested CV for objective: {OBJECTIVE}, Weights: True")

    models_dir = models_dir_for_disease(disease_name)
    models_dir.mkdir(parents=True, exist_ok=True)

    n_cases = int((status == 1).sum())
    n_controls = int((status == 0).sum())
    ratio = n_controls / n_cases if n_cases > 0 else 1.0
    print(f"  Class Balance: {n_controls} controls, {n_cases} cases. Ratio: {ratio:.2f}")

    weights = pd.Series(np.ones(len(X)), index=X.index, dtype=float)
    weights.loc[status == 1] = ratio

    groups_fixed = groups.copy().fillna(ids)
    folds = groups_fixed.apply(get_fold)

    holdout_predictions = pd.Series(index=X.index, dtype=float)
    models_by_outer_fold = {}

    for fold in range(5):
        train_idx = np.where(folds.values != fold)[0]
        test_idx = np.where(folds.values == fold)[0]

        if len(test_idx) == 0:
            print(f"  Warning: Fold {fold + 1} is empty. Skipping.")
            continue

        print(f"  Outer Fold {fold + 1}/5")

        X_outer_train, X_outer_test = X.iloc[train_idx], X.iloc[test_idx]
        y_outer_train = y.iloc[train_idx]
        groups_outer_train = groups_fixed.iloc[train_idx]
        w_outer_train = weights.iloc[train_idx]

        inner_gkf = GroupKFold(n_splits=5)
        inner_preds_accum = np.zeros(len(X_outer_test))
        trained_models = []

        inner_fold = 1
        for inner_train_idx, inner_val_idx in inner_gkf.split(X_outer_train, y_outer_train, groups_outer_train):
            X_inner_train = X_outer_train.iloc[inner_train_idx]
            X_inner_val = X_outer_train.iloc[inner_val_idx]
            y_inner_train = y_outer_train.iloc[inner_train_idx]
            y_inner_val = y_outer_train.iloc[inner_val_idx]

            w_inner_train = w_outer_train.iloc[inner_train_idx]
            w_inner_val = w_outer_train.iloc[inner_val_idx]

            model = xgb.XGBRegressor(
                objective=OBJECTIVE,
                n_estimators=10000,
                enable_categorical=True,
                n_jobs=-1,
                random_state=42,
                early_stopping_rounds=15,
            )

            model.fit(
                X_inner_train,
                y_inner_train,
                sample_weight=w_inner_train,
                eval_set=[(X_inner_val, y_inner_val)],
                sample_weight_eval_set=[w_inner_val],
                verbose=False,
            )

            model_path = models_dir / f"model_outer{fold + 1}_inner{inner_fold}.json"
            model.save_model(str(model_path))

            inner_preds_accum += model.predict(X_outer_test)
            trained_models.append(model)
            inner_fold += 1

        holdout_predictions.iloc[test_idx] = inner_preds_accum / len(trained_models)
        models_by_outer_fold[fold + 1] = trained_models

    return holdout_predictions, models_by_outer_fold


def process_disease(disease, input_file, results_dir):
    print(f"\nProcessing {disease}...")
    full_df, matched_df = load_prediction_cohorts(input_path=input_file, disease_name=disease)

    X_matched, y_matched, groups_matched, feature_names = get_features(matched_df)
    print(f"Features developed: {len(feature_names)}")
    print(f"Matched training cohort: {len(matched_df)}")
    print(f"Full prediction cohort: {len(full_df)}")

    holdout_predictions, models_by_outer_fold = run_nested_cv(
        X_matched,
        y_matched,
        groups_matched,
        matched_df["PERSON_ID"],
        disease,
        status=matched_df["status"],
    )

    holdout_df = matched_df[["PERSON_ID"]].copy()
    holdout_df["Predicted"] = holdout_predictions.to_numpy()

    output_df = full_df[
        ["PERSON_ID", "match_group", "status", "in_matched_cohort", "overall_pct"]
    ].copy()
    output_df = output_df.rename(columns={"overall_pct": "Actual"})
    output_df = output_df.merge(holdout_df, on="PERSON_ID", how="left")

    all_models = [model for fold_models in models_by_outer_fold.values() for model in fold_models]
    predict_mask = output_df["Predicted"].isna()
    if predict_mask.any():
        X_full = _prepare_feature_matrix(full_df, feature_names)
        predict_idx = output_df.index[predict_mask]
        preds_accum = np.zeros(len(predict_idx))
        for model in all_models:
            preds_accum += model.predict(X_full.loc[predict_idx])
        output_df.loc[predict_idx, "Predicted"] = preds_accum / len(all_models)

    save_path = prediction_path(
        disease,
        results_dir=results_dir,
        objective=OBJECTIVE.replace(":", "_"),
        weighted=True,
    )
    output_df.to_csv(save_path, index=False)
    print(f"Predictions saved to {save_path}")


def main():
    models_dir_for_disease(TARGET_DISEASES[0]).parent.mkdir(parents=True, exist_ok=True)
    prediction_path(TARGET_DISEASES[0], results_dir=str(RESULTS_DIR)).parent.mkdir(parents=True, exist_ok=True)

    print("Running for all TARGET_DISEASES...")
    print(f"Running for {len(TARGET_DISEASES)} target diseases: {TARGET_DISEASES}")

    for disease in TARGET_DISEASES:
        process_disease(disease, str(INPUT_FILE), str(RESULTS_DIR))


if __name__ == "__main__":
    main()
