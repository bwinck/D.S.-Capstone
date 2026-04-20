"""
main.py
-------
Entry point for the Regenstrief Wound Registry analysis pipeline.

Pipeline steps:
  1. Connect to the OMOP CDM database
  2. Sample patient cohort
  3. Compute visit statistics
  4. Map ICD-9 wound codes to SNOMED and compute CTFI
  5. Compute COCI
  6. Merge into main_df with demographics
  7. Generate all visualizations

Usage
-----
    python main.py
"""

import os
import numpy as np

from src.connection import get_engine
from src.cohort import get_patient_cohort
from src.visit_stats import get_visit_occurrences, compute_visit_stats
from src.ctfi import get_snomed_concept_ids, get_qualifying_visits, compute_ctfi
from src.coci import compute_coci
from src.build_main_df import build_main_df
from src import visualizations as viz

DATABASE = "database_name"  # Replace with your schema/database name

os.makedirs("outputs", exist_ok=True)


def main():
    # Step 1: Connect
    conn = get_engine()
    print("Connected to database.")

    # Step 2: Patient cohort
    patients_df = get_patient_cohort(conn, DATABASE)
    patient_ids = tuple(patients_df['person_id'])
    print(f"Cohort size: {len(patients_df):,} patients")

    # Step 3: Visit statistics
    visit_occurrence_df = get_visit_occurrences(conn, DATABASE, patient_ids)
    visit_stats = compute_visit_stats(visit_occurrence_df)
    print("Visit statistics computed.")

    # Step 4: CTFI
    valid_snomed_concept_ids = get_snomed_concept_ids(conn, DATABASE)
    temp_df = get_qualifying_visits(conn, DATABASE, patient_ids, valid_snomed_concept_ids)
    continuity_summary, duration_summary, daily_visits = compute_ctfi(temp_df)
    print("CTFI computed.")

    # Step 5: COCI
    coci_df = compute_coci(visit_occurrence_df)
    print("COCI computed.")

    # Step 6: Build main DataFrame
    main_df = build_main_df(
        visit_stats,
        continuity_summary,
        duration_summary,
        coci_df,
        patients_df,
    )
    print("Main DataFrame assembled.")
    print(f"Shape: {main_df.shape}")

    # Step 7: Visualizations
    viz.plot_qualifying_visits(main_df, daily_visits)
    viz.plot_encounter_distribution(main_df)
    viz.plot_ctfi_care_duration(main_df)
    viz.plot_coci_distribution(main_df)
    viz.plot_ctfi_distribution(main_df)
    viz.plot_coci_by_race(main_df)
    viz.plot_coci_by_age(main_df)
    viz.plot_ctfi_coci_clustering(main_df)
    print("All plots saved to outputs/")

    print("Done.")


if __name__ == "__main__":
    main()
