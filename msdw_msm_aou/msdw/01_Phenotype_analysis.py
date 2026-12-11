import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from config import MSDW_ESSENTIAL_COHORT_PATH, TARGET_DISEASES
from utils import (
    add_fdr_columns,
    apply_display_names,
    condition_sort_key,
    format_count_column,
    format_number_column,
    format_p_column,
    load_analysis_data,
    load_case_control_outcomes,
    load_prediction_cohorts,
    rename_publication_columns,
    report_table_path,
)

LAB_UNITS = {
    'ldl_chol': 'mg/dL', 'apob': 'mg/dL', 'lp_a': 'mg/dL', 'triglycerides': 'mg/dL',
    'egfr': 'mL/min/1.73m²', 'creatinine': 'mg/dL', 'microalb_urine': 'mg/24h',
    'microalb_creat_ratio': 'mg/g', 'uacr': 'mg/g',
    'ferritin': 'ng/mL', 'transferrin_sat': '%', 'alt': 'U/L', 'ast': 'U/L',
    'hemoglobin': 'g/dL', 'transferrin': 'mg/dL', 'bili_total': 'mg/dL', 'ldh': 'U/L',
    'bnp': 'pg/mL', 'ntprobnp': 'pg/mL', 'trop_i': 'ng/mL', 'trop_i_hs': 'ng/L',
    'crp': 'mg/L', 'crp_hs': 'mg/L', 'ejection_fraction': '%', 'qtc_interval': 'ms',
    'vwf_ag': 'IU/dL', 'vwf_rcof': 'IU/dL', 'factor8_activity_chromo': '%',
    'factor8_activity_coag': '%', 'aptt': 'sec',
    'hba1c': '%', 'alp': 'U/L', 'plp': 'µg/L', 'pyridoxine': 'µg/L',
    'pbg_urine': 'mg/24h', 'pbg_urine_24h': 'mg/24h', 'ala_urine': 'mg/24h',
    'bili_direct': 'mg/dL',
}


def calculate_cohens_d(group1, group2):
    n1, n2 = len(group1), len(group2)
    var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
    s_pooled = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    if s_pooled == 0:
        return 0
    return (np.mean(group1) - np.mean(group2)) / s_pooled


def get_corr_p(df, method='spearman', min_periods=30):
    df = df._get_numeric_data()
    cols = df.columns
    n_cols = len(cols)
    mat_corr = np.zeros((n_cols, n_cols))
    mat_p = np.zeros((n_cols, n_cols))
    mat_n = np.zeros((n_cols, n_cols))

    for i, col1 in enumerate(cols):
        mat_corr[i, i] = 1.0
        mat_p[i, i] = 0.0
        mat_n[i, i] = df[col1].notna().sum()
        for j in range(i + 1, n_cols):
            valid = df[[col1, cols[j]]].dropna()
            n_valid = len(valid)

            if n_valid < min_periods:
                corr, p = np.nan, np.nan
            elif method == 'spearman':
                corr, p = stats.spearmanr(valid.iloc[:, 0], valid.iloc[:, 1])
            else:
                corr, p = stats.pearsonr(valid.iloc[:, 0], valid.iloc[:, 1])

            mat_corr[i, j] = mat_corr[j, i] = corr
            mat_p[i, j] = mat_p[j, i] = p
            mat_n[i, j] = mat_n[j, i] = n_valid

    return (
        pd.DataFrame(mat_corr, index=cols, columns=cols),
        pd.DataFrame(mat_p, index=cols, columns=cols),
        pd.DataFrame(mat_n, index=cols, columns=cols),
    )


def _sort_and_export(df, sort_cols, ascending, display_map, output_path):
    """Sort by disease order, apply display names, rename columns, and save."""
    df['_disease_order'] = df['Disease'].map(condition_sort_key)
    df = df.sort_values(
        ['_disease_order'] + sort_cols, ascending=[True] + ascending, kind='stable',
    ).drop(columns=['_disease_order'])
    df = apply_display_names(df, display_map)
    df = rename_publication_columns(df)
    df.to_csv(output_path, index=False)
    print(f"Saved to {output_path}")
    return df


def analyze_severity_correlations(phenotypes, labs, disease_lab):
    print("\n--- Severity Metric Correlations ---")

    labs_by_condition = {cond: grp for cond, grp in labs.groupby('Condition')}
    core_metrics = ['total_hpo_pct', 'total_util_pct', 'overall_pct']
    summary_rows = []

    for disease in phenotypes['Condition'].unique():
        disease_df = phenotypes[phenotypes['Condition'] == disease].copy()
        relevant_labs = disease_lab[disease_lab['disease'] == disease]
        cond_labs = labs_by_condition.get(disease, pd.DataFrame())

        if not cond_labs.empty:
            for _, row in relevant_labs.iterrows():
                lab_abbr = row['lab']
                spec_lab_data = cond_labs[
                    (cond_labs['abbreviation'] == lab_abbr)
                    & (cond_labs['aggregation'] == row['aggregation'])
                ]
                if not spec_lab_data.empty:
                    spec_lab_data = (
                        spec_lab_data[['PERSON_ID', 'value']]
                        .rename(columns={'value': lab_abbr})
                    )
                    disease_df = disease_df.merge(spec_lab_data, on='PERSON_ID', how='left')

        allowed_cols = set(core_metrics) | set(relevant_labs['lab'])
        numeric_cols = [
            c for c in disease_df.columns
            if c in allowed_cols and pd.api.types.is_numeric_dtype(disease_df[c])
        ]
        if len(numeric_cols) <= 1:
            continue

        corr_df, pval_df, n_df = get_corr_p(disease_df[numeric_cols], min_periods=30)

        lower_i, lower_j = np.tril_indices_from(pval_df, k=-1)
        lower_pvals = pval_df.values[lower_i, lower_j]
        valid_mask = ~np.isnan(lower_pvals)

        if valid_mask.any():
            _, qvals, _, _ = multipletests(lower_pvals[valid_mask], alpha=0.05, method='bonferroni')
            valid_i, valid_j = lower_i[valid_mask], lower_j[valid_mask]
            for idx, qval in enumerate(qvals):
                ri, ci = valid_i[idx], valid_j[idx]
                summary_rows.append({
                    'Disease': disease,
                    'Feature_1': corr_df.index[ri],
                    'Feature_2': corr_df.columns[ci],
                    'Paired_n': int(n_df.iat[ri, ci]),
                    'Spearman_rho': corr_df.iat[ri, ci],
                    'P_Value': pval_df.iat[ri, ci],
                    'q_value': qval,
                })

    if summary_rows:
        corr_df = pd.DataFrame(summary_rows)
        corr_df['Spearman_rho'] = format_number_column(corr_df['Spearman_rho'], decimals=3)
        corr_df['P_Value'] = format_p_column(corr_df['P_Value'])
        corr_df['q_value'] = format_p_column(corr_df['q_value'])
        corr_df['Paired_n'] = format_count_column(corr_df['Paired_n'])
        _sort_and_export(
            corr_df,
            sort_cols=['Feature_1', 'Feature_2'],
            ascending=[True, True],
            display_map={'Disease': 'condition', 'Feature_1': 'feature', 'Feature_2': 'feature'},
            output_path=report_table_path("01_phenotype_correlation_results.csv"),
        )


def analyze_case_control_labs(labs, disease_lab):
    print("\n--- Case vs Control Lab Analysis ---")

    labs_by_condition = {cond: grp for cond, grp in labs.groupby('Condition')}
    results = []

    for disease in disease_lab['disease'].unique():
        relevant_labs = disease_lab[disease_lab['disease'] == disease]
        cond_labs = labs_by_condition.get(disease, pd.DataFrame())
        if cond_labs.empty:
            continue

        for _, row in relevant_labs.iterrows():
            lab_data = cond_labs[cond_labs['abbreviation'] == row['lab']]
            if lab_data.empty:
                continue

            cases = lab_data[lab_data['status'] == 1]['value'].dropna()
            controls = lab_data[lab_data['status'] == 0]['value'].dropna()

            if len(cases) >= 30 and len(controls) >= 30:
                _, pval = stats.ttest_ind(cases, controls, equal_var=False)
                results.append({
                    'Disease': disease, 'Lab': row['lab'], 'Aggregation': row['aggregation'],
                    'N_Cases': len(cases), 'N_Controls': len(controls),
                    'Cohens_d': calculate_cohens_d(cases, controls),
                    'P_value': pval,
                    'Mean_Case': cases.mean(), 'Mean_Control': controls.mean(),
                })

    if not results:
        print("No labs met criteria.")
        return

    results_df = pd.DataFrame(results).dropna(subset=['P_value'])
    results_df = add_fdr_columns(results_df, p_col='P_value', q_col='FDR')

    export_df = results_df.copy()
    for col in ['N_Cases', 'N_Controls']:
        export_df[col] = format_count_column(export_df[col])
    export_df['Cohens_d'] = format_number_column(export_df['Cohens_d'], decimals=2)
    export_df['Mean_Case'] = format_number_column(export_df['Mean_Case'], decimals=2)
    export_df['Mean_Control'] = format_number_column(export_df['Mean_Control'], decimals=2)
    export_df['P_value'] = format_p_column(export_df['P_value'])
    export_df['FDR'] = format_p_column(export_df['FDR'])
    _sort_and_export(
        export_df,
        sort_cols=['Lab'],
        ascending=[True],
        display_map={'Disease': 'condition', 'Lab': 'lab'},
        output_path=report_table_path("01_case_control_lab_results.csv"),
    )


def analyze_lab_distributions(labs, disease_lab):
    print("\n--- Lab Distribution Analysis ---")

    labs_by_condition = {cond: grp for cond, grp in labs.groupby('Condition')}
    results = []

    for disease in disease_lab['disease'].unique():
        relevant_labs = disease_lab[disease_lab['disease'] == disease]
        cond_labs = labs_by_condition.get(disease, pd.DataFrame())
        if cond_labs.empty:
            continue

        for _, row in relevant_labs.iterrows():
            lab_data = cond_labs[cond_labs['abbreviation'] == row['lab']]
            if lab_data.empty:
                continue

            cases = lab_data[lab_data['status'] == 1]['value'].dropna()
            controls = lab_data[lab_data['status'] == 0]['value'].dropna()

            p_value = np.nan
            if len(cases) >= 5 and len(controls) >= 5:
                _, p_value = stats.mannwhitneyu(cases, controls, alternative='two-sided')

            def _fmt_med_iqr(values):
                if len(values) == 0:
                    return ""
                return (
                    f"{values.median():.2f} "
                    f"({values.quantile(0.25):.2f}\u2013{values.quantile(0.75):.2f})"
                )

            results.append({
                'Disease': disease, 'Lab': row['lab'],
                'Unit': LAB_UNITS.get(row['lab'], ''),
                'Case_N': len(cases),
                'Case_Median (IQR)': _fmt_med_iqr(cases),
                'Control_N': len(controls),
                'Control_Median (IQR)': _fmt_med_iqr(controls),
                'P_value': p_value,
            })

    if not results:
        print("No labs found.")
        return

    summary_df = add_fdr_columns(pd.DataFrame(results), p_col='P_value', q_col='FDR')
    summary_df['Case_N'] = format_count_column(summary_df['Case_N'])
    summary_df['Control_N'] = format_count_column(summary_df['Control_N'])
    summary_df['P_value'] = format_p_column(summary_df['P_value'])
    summary_df['FDR'] = format_p_column(summary_df['FDR'])
    _sort_and_export(
        summary_df,
        sort_cols=['Lab'],
        ascending=[True],
        display_map={'Disease': 'condition', 'Lab': 'lab'},
        output_path=report_table_path("01_lab_distribution_summary.csv"),
    )


def generate_descriptive_table(phenotypes):
    print("\n--- Descriptive Statistics Table ---")

    demog = pd.read_parquet(
        MSDW_ESSENTIAL_COHORT_PATH,
        columns=["PERSON_ID", "age", "gender", "years_followed"],
    ).drop_duplicates(subset=["PERSON_ID"])
    demog["is_female"] = (
        demog["gender"].astype(str).str.strip().str.upper().isin({"F", "FEMALE"})
    )

    def _fmt_median_iqr(values, decimals=2):
        if len(values) == 0:
            return ''
        fmt = f".{decimals}f"
        return f"{values.median():{fmt}} ({values.quantile(0.25):{fmt}}\u2013{values.quantile(0.75):{fmt}})"

    def _phenotype_summary(subset_df):
        return {
            'HPO phenotype burden': _fmt_median_iqr(subset_df['total_hpo_pct'].dropna(), decimals=2),
            'Healthcare utilization burden': _fmt_median_iqr(subset_df['total_util_pct'].dropna(), decimals=2),
            'Composite burden': _fmt_median_iqr(subset_df['overall_pct'].dropna(), decimals=2),
        }

    POOLED_LABEL = 'All diseases (pooled)'

    def _pooled_row(subset_label, ids):
        """Summarize unique participants without disease-specific burden columns.

        Burden metrics are percentile-scaled within disease, so they are not
        poolable across diseases and are left blank.
        """
        sub_demog = demog[demog['PERSON_ID'].isin(pd.Index(ids).unique())]
        return {
            'Disease': POOLED_LABEL,
            'Subset': subset_label,
            'n': len(sub_demog),
            'Age': _fmt_median_iqr(sub_demog['age'].dropna(), decimals=1),
            'Female (%)': f"{sub_demog['is_female'].mean() * 100:.1f}" if len(sub_demog) else '',
            'Years followed': _fmt_median_iqr(sub_demog['years_followed'].dropna(), decimals=1),
            'HPO phenotype burden': '',
            'Healthcare utilization burden': '',
            'Composite burden': '',
        }

    ml_eligible_ids = []

    rows = []
    for disease in sorted(TARGET_DISEASES, key=condition_sort_key):
        disease_cases = phenotypes[phenotypes['Condition'] == disease]
        case_demog = disease_cases[['PERSON_ID']].merge(demog, on='PERSON_ID', how='inner')

        row = {
            'Disease': disease,
            'Subset': 'Diagnosis code',
            'n': len(disease_cases),
            'Age': _fmt_median_iqr(case_demog['age'].dropna(), decimals=1),
            'Female (%)': f"{case_demog['is_female'].mean() * 100:.1f}" if len(case_demog) else '',
            'Years followed': _fmt_median_iqr(case_demog['years_followed'].dropna(), decimals=1),
        }
        row.update(_phenotype_summary(disease_cases))
        rows.append(row)

        try:
            _, matched_df = load_prediction_cohorts(disease_name=disease)
            ml_cases = matched_df[matched_df['status'] == 1]
            ml_case_n = len(ml_cases)
            ml_eligible_ids.append(ml_cases['PERSON_ID'])
            ml_demog = ml_cases[['PERSON_ID']].merge(demog, on='PERSON_ID', how='inner')
            ml_phenotypes = ml_cases[['PERSON_ID']].merge(
                disease_cases[
                    ['PERSON_ID', 'total_hpo_pct', 'total_util_pct', 'overall_pct']
                ],
                on='PERSON_ID',
                how='inner',
            )
        except (ValueError, FileNotFoundError):
            ml_case_n = np.nan
            ml_demog = pd.DataFrame(columns=['age', 'is_female', 'years_followed'])
            ml_phenotypes = pd.DataFrame(columns=['total_hpo_pct', 'total_util_pct', 'overall_pct'])

        row = {
            'Disease': disease,
            'Subset': 'ML-eligible diagnosis code',
            'n': ml_case_n,
            'Age': _fmt_median_iqr(ml_demog['age'].dropna(), decimals=1) if len(ml_demog) else '',
            'Female (%)': f"{ml_demog['is_female'].mean() * 100:.1f}" if len(ml_demog) else '',
            'Years followed': _fmt_median_iqr(ml_demog['years_followed'].dropna(), decimals=1) if len(ml_demog) else '',
        }
        row.update(_phenotype_summary(ml_phenotypes))
        rows.append(row)

    target_cases = phenotypes[phenotypes['Condition'].isin(TARGET_DISEASES)]
    pooled_rows = [
        _pooled_row('Full analysis cohort', demog['PERSON_ID']),
        _pooled_row('Diagnosis code, any disease', target_cases['PERSON_ID']),
        _pooled_row(
            'ML-eligible diagnosis code, any disease',
            pd.concat(ml_eligible_ids) if ml_eligible_ids else pd.Series(dtype=object),
        ),
    ]

    result_df = pd.DataFrame(rows)
    result_df = apply_display_names(result_df, {'Disease': 'condition'})
    result_df = pd.concat(
        [pd.DataFrame(pooled_rows), result_df], ignore_index=True
    )[result_df.columns]

    output_table = report_table_path("01_descriptive_statistics.csv")
    result_df.to_csv(output_table, index=False)
    print(f"Descriptive statistics saved to {output_table}")


def analyze_case_control_phenotypes(phenotypes):
    print("\n--- Case vs Control Phenotype Analysis ---")
    results = []
    distribution_rows = []
    
    def _fmt_median_iqr(values, decimals=2):
        if len(values) == 0:
            return ""
        fmt = f".{decimals}f"
        return f"{values.median():{fmt}} ({values.quantile(0.25):{fmt}}\u2013{values.quantile(0.75):{fmt}})"
    
    for disease in sorted(TARGET_DISEASES, key=condition_sort_key):
        merged = load_case_control_outcomes(disease)
        if merged.empty:
            continue
            
        cases = merged[merged['status'] == 1]
        controls = merged[merged['status'] == 0]
        
        metrics = [
            ('overall_pct', 'Composite burden'),
            ('total_hpo_pct', 'HPO phenotype burden'),
            ('total_util_pct', 'Healthcare utilization burden'),
        ]
        
        for col, label in metrics:
            cases_vals = cases[col].dropna()
            controls_vals = controls[col].dropna()
            
            p_val = np.nan
            if len(cases_vals) >= 5 and len(controls_vals) >= 5:
                res = stats.mannwhitneyu(cases_vals, controls_vals, alternative='two-sided')
                p_val = res.pvalue
                
            results.append({
                'Disease': disease,
                'Statistic': label,
                'Case_N': len(cases_vals),
                'Case_Median': _fmt_median_iqr(cases_vals),
                'Control_N': len(controls_vals),
                'Control_Median': _fmt_median_iqr(controls_vals),
                'P_value': p_val,
            })

            if col == 'overall_pct':
                for group_label, vals in [
                    ('Cases', cases_vals),
                    ('Controls', controls_vals),
                ]:
                    if len(vals) == 0:
                        continue
                    distribution_rows.append({
                        'Disease': disease,
                        'Group': group_label,
                        'n': len(vals),
                        'median': vals.median(),
                        'iqr_lower': vals.quantile(0.25),
                        'iqr_upper': vals.quantile(0.75),
                        'values': vals.to_numpy(dtype=float),
                    })
            
    if not results:
        print("No phenotype case-control comparisons found.")
        return
        
    df_res = pd.DataFrame(results)
    df_res = add_fdr_columns(df_res, p_col='P_value', q_col='FDR')
    df_res['Case_N'] = format_count_column(df_res['Case_N'])
    df_res['Control_N'] = format_count_column(df_res['Control_N'])
    df_res['P_value'] = format_p_column(df_res['P_value'])
    df_res['FDR'] = format_p_column(df_res['FDR'])
    df_res = df_res.rename(columns={
        'Case_Median': 'Case_Median (IQR)',
        'Control_Median': 'Control_Median (IQR)',
    })

    output_path = report_table_path("01_case_control_phenotypes.csv")
    df_res = apply_display_names(df_res, {'Disease': 'condition'})
    df_res = rename_publication_columns(df_res)
    df_res.to_csv(output_path, index=False)
    print(f"Case vs Control Phenotypes saved to {output_path}")


def main():
    phenotypes, labs, disease_lab = load_analysis_data()

    generate_descriptive_table(phenotypes)
    analyze_severity_correlations(phenotypes, labs, disease_lab)
    analyze_case_control_labs(labs, disease_lab)
    analyze_case_control_phenotypes(phenotypes)
    analyze_lab_distributions(labs, disease_lab)

if __name__ == "__main__":
    main()
