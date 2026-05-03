"""
coci.py
-------
Computes the Bice-Boxerman Continuity of Care Index (COCI) for each patient.

Formula
-------
COCI = (sum(n_i^2) - N) / (N * (N - 1))

Where:
  N   = total number of visits for the patient
  n_i = number of visits to care site i

Patients with only one visit receive a missing value (undefined denominator).
Visits missing a care_site_id are excluded from the calculation.
Patients with care_site_id present on fewer than 75% of their visits are
excluded entirely to avoid unreliable concentration estimates.
"""

import numpy as np
import pandas as pd


def compute_coci(visit_occurrence_df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes the Bice-Boxerman COCI score per patient.

    Parameters
    ----------
    visit_occurrence_df : pd.DataFrame
        Output of visit_stats.get_visit_occurrences(). Must contain
        person_id, visit_occurrence_id, and care_site_id columns.

    Returns
    -------
    pd.DataFrame with columns: person_id, COCI.
    """
    visits_for_coci = visit_occurrence_df.dropna(subset=['care_site_id']).copy()

    # Eligibility filter: patients must have care_site_id present on >= 75% of visits
    total_visits_all = (
        visit_occurrence_df
        .groupby('person_id')['visit_occurrence_id']
        .nunique()
        .reset_index()
    )
    total_visits_all.columns = ['person_id', 'N_total']

    total_visits_with_site = (
        visits_for_coci
        .groupby('person_id')['visit_occurrence_id']
        .nunique()
        .reset_index()
    )
    total_visits_with_site.columns = ['person_id', 'N_with_site']

    site_coverage = total_visits_all.merge(total_visits_with_site, on='person_id', how='left')
    site_coverage['N_with_site'] = site_coverage['N_with_site'].fillna(0)
    site_coverage['pct_site_present'] = site_coverage['N_with_site'] / site_coverage['N_total']

    eligible_patients = site_coverage.loc[
        site_coverage['pct_site_present'] >= 0.75, 'person_id'
    ]
    visits_for_coci = visits_for_coci[visits_for_coci['person_id'].isin(eligible_patients)]

    # n_i: unique visits per care site per patient
    site_counts = (
        visits_for_coci
        .groupby(['person_id', 'care_site_id'])['visit_occurrence_id']
        .nunique()
        .reset_index()
    )
    site_counts.columns = ['person_id', 'care_site_id', 'n_i']

    # N: total unique visits per patient
    total_visits = (
        visits_for_coci
        .groupby('person_id')['visit_occurrence_id']
        .nunique()
        .reset_index()
    )
    total_visits.columns = ['person_id', 'N']

    # sum(n_i^2) per patient
    coci_components = (
        site_counts
        .groupby('person_id')
        .agg({'n_i': lambda x: np.sum(x ** 2)})
        .reset_index()
    )
    coci_components.columns = ['person_id', 'sum_n_i_sq']
    coci_components = coci_components.merge(total_visits, on='person_id')

    # Final COCI calculation
    coci_components['COCI'] = np.where(
        coci_components['N'] > 1,
        (coci_components['sum_n_i_sq'] - coci_components['N']) /
        (coci_components['N'] * (coci_components['N'] - 1)),
        np.nan
    )

    return coci_components[['person_id', 'COCI']]
