"""
visit_stats.py
--------------
Computes visit-level summary statistics for each patient from the
OMOP CDM Visit_Occurrence table, including:
  - First and last appointment dates
  - Total number of unique encounters
  - Patient years in the system
  - Inter-visit gap statistics (mean, min, median, max)
"""

import numpy as np
import pandas as pd


def get_visit_occurrences(conn, database: str, patient_ids: tuple) -> pd.DataFrame:
    """
    Queries the Visit_Occurrence table for a given set of patient IDs.

    Parameters
    ----------
    conn : SQLAlchemy engine
    database : str
    patient_ids : tuple of int

    Returns
    -------
    pd.DataFrame sorted by person_id and visit_start_date.
    """
    visit_occurrence_df = pd.read_sql_query(f"""
        SELECT
            person_id,
            visit_occurrence_id,
            visit_start_date,
            visit_end_date,
            care_site_id
        FROM {database}.Visit_occurrence
        WHERE person_id IN {patient_ids}
    """, conn)

    visit_occurrence_df['visit_start_date'] = pd.to_datetime(visit_occurrence_df['visit_start_date'])
    visit_occurrence_df['visit_end_date'] = pd.to_datetime(visit_occurrence_df['visit_end_date'])

    visit_occurrence_df = visit_occurrence_df.sort_values(['person_id', 'visit_start_date'])

    return visit_occurrence_df


def compute_visit_stats(visit_occurrence_df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes per-patient visit summary statistics.

    Parameters
    ----------
    visit_occurrence_df : pd.DataFrame
        Output of get_visit_occurrences().

    Returns
    -------
    pd.DataFrame with one row per patient containing visit summary columns.
    """
    # Total unique encounters
    total_encounters = (
        visit_occurrence_df.groupby('person_id')['visit_occurrence_id']
        .nunique()
        .reset_index(name='Total Number of Encounters')
    )

    # Patient years in system (first visit start to last visit end)
    patient_years = (
        visit_occurrence_df.groupby('person_id')
        .agg({'visit_start_date': 'min', 'visit_end_date': 'max'})
        .reset_index()
    )
    patient_years['Patient Years in System'] = (
        (patient_years['visit_end_date'] - patient_years['visit_start_date'])
        .dt.days / 365.25
    )

    # Inter-visit gap statistics
    visit_occurrence_df = visit_occurrence_df.copy()
    visit_occurrence_df['days_since_prev'] = (
        visit_occurrence_df.groupby('person_id')['visit_start_date']
        .diff()
        .dt.days
    )

    gap_stats = (
        visit_occurrence_df.groupby('person_id')
        .agg({'days_since_prev': ['mean', 'min', 'median', 'max']})
    )
    gap_stats.columns = ['Mean Appt Gap', 'Min Appt Gap', 'Median Appt Gap', 'Max Appt Gap']
    gap_stats = gap_stats.reset_index()

    # First and last appointment dates
    date_stats = (
        visit_occurrence_df.groupby('person_id')
        .agg({'visit_start_date': ['min', 'max']})
    )
    date_stats.columns = ['Patient First Appointment Date', 'Patient Last Appointment Date']
    date_stats = date_stats.reset_index()

    # Merge all visit stats together
    visit_stats = (
        date_stats
        .merge(gap_stats, on='person_id', how='left')
        .merge(patient_years[['person_id', 'Patient Years in System']], on='person_id', how='left')
        .merge(total_encounters, on='person_id', how='left')
    )

    return visit_stats
