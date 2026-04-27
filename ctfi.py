"""
ctfi.py
-------
Computes the Care Trajectory Follow-Up Index (CTFI) for each patient.

Methodology
-----------
1. Curated lists of ICD-9-CM and ICD-10-CM wound care codes are each mapped
   to standard SNOMED CT concept IDs via the OMOP concept_relationship table
   (relationship: 'Maps to'). The two SNOMED sets are unioned together.

2. A visit is classified as clinically qualifying if at least one condition
   recorded at that visit has a condition_concept_id belonging to the
   combined SNOMED-mapped wound code set.

3. Qualifying visits are collapsed to the visit level. Consecutive qualifying
   visit pairs are classified as CTFI-positive if separated by <= 28 days.

4. CTFI Score = (# CTFI-positive pairs) / (# qualifying visits - 1).
   Patients with fewer than 2 qualifying visits receive a missing value
   rather than zero, to avoid conflating data sparsity with discontinuity.

5. Continuous CTFI care episodes are identified and their durations computed.
"""

import numpy as np
import pandas as pd


# ICD-9-CM wound care code list
ICD9_CODES = [
    '250.70', '250.71',
    '440.23', '440.24',
    '453.2',
    '454.0', '454.2',
    '459.10', '459.11', '459.12', '459.13', '459.19',
    '707.00', '707.01', '707.02', '707.03', '707.04', '707.05', '707.06', '707.07', '707.09',
    '707.10', '707.11', '707.12', '707.13', '707.14', '707.15', '707.19',
    '707.8', '707.9',
    '730.17',
    '785.4',
    '885.0', '886.0', '887.0',
    '895.0', '896.0',
    '897.0', '897.2', '897.4',
    '905.9',
    '997.60', '997.61', '997.62', '997.69',
]

# ICD-10-CM wound care code list
ICD10_CODES = [
    'E10.51', 'E10.52', 'E10.59', 'E11.51', 'E11.52', 'E11.59', 'E13.51', 'E13.52', 'E13.59',
    'I70.231', 'I70.232', 'I70.233', 'I70.234', 'I70.235', 'I70.238', 'I70.239', 'I70.242',
    'I70.243', 'I70.244', 'I70.245', 'I70.248', 'I70.249', 'I70.25', 'I70.261', 'I70.262',
    'I70.263', 'I70.268', 'I70.269', 'I70.334', 'I70.342', 'I70.345', 'I70.435', 'I73.01',
    'I82.220', 'I82.221', 'I83.001', 'I83.002', 'I83.003', 'I83.008', 'L89.000', 'L89.004',
    'L89.010', 'L89.012', 'L89.013', 'L89.014', 'L89.019', 'L89.020', 'L89.021', 'L89.022',
    'L89.023', 'L89.024', 'L89.029', 'L89.10', 'L89.100', 'L89.101', 'L89.102', 'L89.104',
    'L89.109', 'L89.112', 'L89.113', 'L89.119', 'L89.121', 'L89.122', 'L89.124', 'L89.129',
    'L89.130', 'L89.133', 'L89.139', 'L89.141', 'L89.142', 'L89.143', 'L89.150', 'L89.151',
    'L89.152', 'L89.153', 'L89.154', 'L89.159', 'L89.200', 'L89.202', 'L89.203', 'L89.204',
    'L89.209', 'L89.210', 'L89.211', 'L89.212', 'L89.213',
]


def _map_to_snomed(conn, database: str, source_codes: list, vocabulary_id: str) -> pd.Series:
    """
    Maps a list of source diagnosis codes (ICD-9-CM or ICD-10-CM) to standard
    SNOMED CT concept IDs via the OMOP concept_relationship table.

    Parameters
    ----------
    conn : SQLAlchemy engine
    database : str
    source_codes : list of str
    vocabulary_id : str
        'ICD9CM' or 'ICD10CM'

    Returns
    -------
    pd.Series of SNOMED concept IDs.
    """
    concept_match = pd.read_sql_query(f"""
        SELECT concept_id, concept_code
        FROM {database}.concept
        WHERE vocabulary_id = '{vocabulary_id}'
    """, conn)

    concept_match = concept_match.loc[
        concept_match['concept_code'].isin(source_codes)
    ]

    omop_ids = tuple(concept_match['concept_id'].tolist())

    snomed_mapping = pd.read_sql_query(f"""
        SELECT c2.concept_id AS snomed_concept_id
        FROM {database}.concept_relationship cr
        JOIN {database}.concept c1 ON cr.concept_id_1 = c1.concept_id
        JOIN {database}.concept c2 ON cr.concept_id_2 = c2.concept_id
        WHERE cr.concept_id_1 IN {omop_ids}
        AND cr.relationship_id = 'Maps to'
        AND c2.standard_concept = 'S'
    """, conn)

    return snomed_mapping['snomed_concept_id']


def get_snomed_concept_ids(conn, database: str) -> tuple:
    """
    Maps both the ICD-9-CM and ICD-10-CM wound code lists to standard
    SNOMED CT concept IDs via the OMOP concept_relationship table,
    then returns the union of both sets.

    Returns
    -------
    tuple of int : valid SNOMED concept IDs for visit qualification.
    """
    snomed_icd9 = _map_to_snomed(conn, database, ICD9_CODES, 'ICD9CM')
    snomed_icd10 = _map_to_snomed(conn, database, ICD10_CODES, 'ICD10CM')

    combined = pd.concat([snomed_icd9, snomed_icd10]).unique().tolist()
    return tuple(combined)


def get_qualifying_visits(conn, database: str, patient_ids: tuple, valid_snomed_concept_ids: tuple) -> pd.DataFrame:
    """
    Returns all conditions at qualifying visits (visits where at least one
    condition maps to the wound SNOMED set).

    Parameters
    ----------
    conn : SQLAlchemy engine
    database : str
    patient_ids : tuple of int
    valid_snomed_concept_ids : tuple of int

    Returns
    -------
    pd.DataFrame with columns: person_id, visit_occurrence_id,
        visit_start_date, care_site_id, condition_concept_id.
    """
    temp_df = pd.read_sql_query(f"""
        WITH patient_visits AS (
            SELECT
                person_id,
                visit_occurrence_id,
                visit_start_date,
                care_site_id,
                visit_concept_id,
                visit_type_concept_id
            FROM {database}.Visit_occurrence
            WHERE person_id IN {patient_ids}
        ),

        all_conditions AS (
            SELECT DISTINCT
                v.person_id,
                v.visit_occurrence_id,
                v.visit_start_date,
                v.care_site_id,
                v.visit_concept_id,
                v.visit_type_concept_id,
                co.condition_concept_id
            FROM patient_visits v
            JOIN {database}.Condition_occurrence co
                ON v.visit_occurrence_id = co.visit_occurrence_id
        ),

        -- A visit qualifies if at least one condition is in the SNOMED wound set
        qualifying_visits AS (
            SELECT DISTINCT visit_occurrence_id
            FROM all_conditions
            WHERE condition_concept_id IN {valid_snomed_concept_ids}
        )

        SELECT
            ac.person_id,
            ac.visit_occurrence_id,
            ac.visit_start_date,
            ac.care_site_id,
            ac.visit_concept_id,
            ac.visit_type_concept_id,
            ac.condition_concept_id
        FROM all_conditions ac
        WHERE ac.visit_occurrence_id IN (SELECT visit_occurrence_id FROM qualifying_visits)
    """, conn)

    temp_df['visit_start_date'] = pd.to_datetime(temp_df['visit_start_date'])
    return temp_df


def compute_ctfi(temp_df: pd.DataFrame) -> tuple:
    """
    Computes CTFI scores and episode-level care durations from qualifying visits.

    Parameters
    ----------
    temp_df : pd.DataFrame
        Output of get_qualifying_visits().

    Returns
    -------
    (continuity_summary, duration_summary, daily_visits) : tuple of DataFrames
        - continuity_summary: per-patient CTFI Score
        - duration_summary: per-patient Mean and Max Length of CTFI Care (days)
        - daily_visits: visit-level DataFrame with CTFI flags and episode IDs
    """
    # Collapse to visit level
    daily_visits = (
        temp_df.groupby(['person_id', 'visit_occurrence_id', 'visit_start_date'])
        .agg({
            'condition_concept_id': lambda x: set(x.dropna()),
            'care_site_id': lambda x: x.mode().iloc[0] if not x.mode().empty else np.nan,
            'visit_concept_id': 'first',
            'visit_type_concept_id': 'first'
        })
        .reset_index()
        .sort_values(['person_id', 'visit_start_date'])
    )

    # Time difference between consecutive qualifying visits per patient
    daily_visits['days_since_prev'] = (
        daily_visits.groupby('person_id')['visit_start_date']
        .diff()
        .dt.days
    )

    # CTFI rule: follow-up within 28 days of previous qualifying visit
    daily_visits['Patient CTFI'] = np.where(
        daily_visits['days_since_prev'] <= 28,
        'CTFI Positive',
        'Not CTFI Positive'
    )
    daily_visits['ctfi_flag'] = (daily_visits['Patient CTFI'] == 'CTFI Positive')

    # Episode identification: consecutive runs of CTFI-positive visits
    daily_visits['episode_id'] = (
        daily_visits.groupby('person_id')['ctfi_flag']
        .transform(lambda x: x.ne(x.shift()).cumsum())
    )

    daily_visits['prev_visit_date'] = (
        daily_visits.groupby('person_id')['visit_start_date'].shift(1)
    )

    # Care duration per CTFI episode
    continuous_only = daily_visits[daily_visits['ctfi_flag']].copy()

    care_durations = (
        continuous_only.groupby(['person_id', 'episode_id'])
        .agg({
            'visit_start_date': ['min', 'max'],
            'prev_visit_date': 'min'
        })
    )
    care_durations.columns = ['first_ctfi_visit', 'last_ctfi_visit', 'episode_start_candidate']
    care_durations = care_durations.reset_index()

    care_durations['episode_start'] = np.where(
        care_durations['episode_start_candidate'].notna(),
        care_durations['episode_start_candidate'],
        care_durations['first_ctfi_visit']
    )

    care_durations['length_of_ctfi_care'] = (
        (care_durations['last_ctfi_visit'] - care_durations['episode_start']).dt.days
    )

    duration_summary = (
        care_durations.groupby('person_id')
        .agg({'length_of_ctfi_care': ['mean', 'max']})
    )
    duration_summary.columns = ['Mean Length of CTFI Care', 'Max Length of CTFI Care']
    duration_summary = duration_summary.reset_index()

    # CTFI Score: CTFI-positive pairs / (qualifying visits - 1)
    continuity_summary = (
        daily_visits.groupby('person_id')
        .apply(lambda df: (
            df['ctfi_flag'].sum() / (len(df) - 1)
            if len(df) > 1 else np.nan
        ))
        .reset_index(name='CTFI Score')
    )

    return continuity_summary, duration_summary, daily_visits
