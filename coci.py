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
