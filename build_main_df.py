"""
build_main_df.py
----------------
Merges all computed metrics (visit stats, CTFI, COCI) with patient
demographics into a single analysis-ready DataFrame (main_df).

Also computes:
  - Patient Mean Age (average of age at first and last appointment)
  - Race label from race_concept_id
"""

import numpy as np
import pandas as pd


RACE_LABEL_MAP = {
    8516: "Black",
    8527: "White",
    8552: "Unknown",
    8515: "Asian",
    8522: "Other",
    9178: "Non-White",
    0: "NA",
    8557: "Native Hawaiian or Pacific Islander",
    8657: "American Indian or Alaskan Native",
    38003572: "American Indian",
    38003614: "European",
}


def build_main_df(
    visit_stats: pd.DataFrame,
    continuity_summary: pd.DataFrame,
    duration_summary: pd.DataFrame,
    coci_df: pd.DataFrame,
    patients_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Merges all metric DataFrames with patient demographics.

    Parameters
    ----------
    visit_stats : pd.DataFrame
        Output of visit_stats.compute_visit_stats().
    continuity_summary : pd.DataFrame
        Per-patient CTFI Score from ctfi.compute_ctfi().
    duration_summary : pd.DataFrame
        Per-patient CTFI episode durations from ctfi.compute_ctfi().
    coci_df : pd.DataFrame
        Per-patient COCI scores from coci.compute_coci().
    patients_df : pd.DataFrame
        Cohort demographics from cohort.get_patient_cohort().

    Returns
    -------
    pd.DataFrame with one row per patient and all analysis columns.
    """
    main_df = (
        visit_stats
        .merge(continuity_summary, on='person_id', how='left')
        .merge(duration_summary, on='person_id', how='left')
        .merge(coci_df, on='person_id', how='left')
        .merge(
            patients_df[['person_id', 'Fixed Birthdate', 'gender_concept_id',
                          'race_concept_id', 'ethnicity_concept_id']],
            on='person_id', how='left'
        )
    )

    # Patient Mean Age: average of age at first and last appointment
    age_at_first = (
        (main_df['Patient First Appointment Date'] - main_df['Fixed Birthdate'])
        .dt.days / 365.25
    )
    age_at_last = (
        (main_df['Patient Last Appointment Date'] - main_df['Fixed Birthdate'])
        .dt.days / 365.25
    )
    main_df['Patient Mean Age'] = (
        ((age_at_first + age_at_last) / 2)
        .round(1)
        .astype(np.float32)
    )

    # Map race concept IDs to readable labels
    main_df['race_concept_id'] = main_df['race_concept_id'].replace(RACE_LABEL_MAP)

    return main_df
