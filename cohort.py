"""
cohort.py
---------
Queries a random sample of patients from the OMOP CDM Person table,
applying the following inclusion criteria:
  - Complete birth date (year, month, day)
  - At least 2 visits on record
  - Visit span of at least 1 year
  - Age >= 18 at first visit
"""

import pandas as pd
from sqlalchemy import text


def get_patient_cohort(conn, database: str, seed: float = 0.42, limit: int = 30000) -> pd.DataFrame:
    """
    Returns a DataFrame of sampled patients with demographic information
    and a constructed Fixed Birthdate column.

    Parameters
    ----------
    conn : SQLAlchemy engine
    database : str
        Schema/database name used in fully qualified table references.
    seed : float
        Random seed for reproducibility (passed to PostgreSQL setseed).
    limit : int
        Maximum number of patients to return.
    """
    with conn.connect() as connection:
        connection.execute(text(f"SELECT setseed({seed});"))

        patients_df = pd.read_sql_query(f"""
            WITH visit_stats AS (
                SELECT
                    person_id,
                    MIN(visit_start_date) AS first_visit,
                    MAX(visit_start_date) AS last_visit,
                    COUNT(*) AS visit_count
                FROM {database}.Visit_Occurrence
                GROUP BY person_id
            )

            SELECT
                p.person_id,
                p.year_of_birth,
                p.month_of_birth,
                p.day_of_birth,
                p.gender_concept_id,
                p.race_concept_id,
                p.ethnicity_concept_id
            FROM {database}.Person p
            JOIN visit_stats v
                ON p.person_id = v.person_id
            WHERE
                p.year_of_birth IS NOT NULL
                AND p.month_of_birth IS NOT NULL
                AND p.day_of_birth IS NOT NULL
                AND v.visit_count >= 2
                AND (v.last_visit - v.first_visit) >= INTERVAL '1 year'
                AND EXTRACT(YEAR FROM AGE(v.first_visit,
                    MAKE_DATE(p.year_of_birth, p.month_of_birth, p.day_of_birth)
                )) >= 18
            ORDER BY RANDOM()
            LIMIT {limit}
        """, connection)

    patients_df['Fixed Birthdate'] = pd.to_datetime({
        'year': patients_df['year_of_birth'],
        'month': patients_df['month_of_birth'],
        'day': patients_df['day_of_birth']
    })

    return patients_df
