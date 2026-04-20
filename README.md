# Regenstrief Wound Registry — Continuity of Care Analysis

This repository contains the analysis pipeline for computing and visualizing
continuity-of-care metrics in a wound care registry dataset standardized to
the [OMOP Common Data Model](https://ohdsi.github.io/CommonDataModel/).

The pipeline computes two continuity metrics:

- **CTFI** (Care Trajectory Follow-Up Index): a novel metric quantifying the
  proportion of wound care visit pairs in which follow-up occurred within 28 days.
- **COCI** (Bice-Boxerman Continuity of Care Index): a provider-concentration
  metric measuring how consistently patients return to the same care site.

---

## Repository Structure

```
wound_registry_repo/
├── main.py                  # Pipeline entry point
├── requirements.txt
├── .gitignore
├── outputs/                 # Generated plots (git-ignored)
└── src/
    ├── connection.py        # Database connection
    ├── cohort.py            # Patient cohort sampling
    ├── visit_stats.py       # Visit-level summary statistics
    ├── ctfi.py              # CTFI computation
    ├── coci.py              # COCI computation
    ├── build_main_df.py     # Final merge and demographics
    └── visualizations.py   # All plots
```

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure database credentials

Edit `src/connection.py` and fill in your host, port, database name,
username, and password.

Also update the `DATABASE` constant at the top of `main.py` with your
schema name.

### 3. Run the pipeline

```bash
python main.py
```

Plots will be saved to the `outputs/` directory.

---

## Metrics

### CTFI (Care Trajectory Follow-Up Index)

CTFI measures follow-up adherence within wound-related visit sequences.

**Visit qualification:** A visit is clinically qualifying if at least one
recorded condition maps to the wound care SNOMED CT concept set, derived
from a curated ICD-9-CM code list via the OMOP `concept_relationship` table
(`Maps to` relationship). Using `condition_concept_id` rather than
`condition_source_concept_id` ensures patients coded in both ICD-9 and ICD-10
are captured.

**Scoring:**
```
CTFI = (# consecutive qualifying visit pairs with gap <= 28 days)
       / (total qualifying visits - 1)
```

Patients with fewer than 2 qualifying visits are assigned a missing value
rather than zero to avoid conflating data sparsity with measured discontinuity.

### COCI (Bice-Boxerman Continuity of Care Index)

```
COCI = (sum(n_i^2) - N) / (N * (N - 1))
```

Where `N` is total visits and `n_i` is visits to care site `i`.
Visits missing a `care_site_id` are excluded.

---

## Cohort Inclusion Criteria

Patients were eligible for inclusion if they:
- Had a complete birth date (year, month, day) on record
- Had 2 or more visits
- Had a visit span of at least 1 year
- Were at least 18 years old at their first visit

A random sample of up to 30,000 patients was drawn using a fixed seed
(`setseed(0.42)`) for reproducibility.

---

## Output Plots

| File | Description |
|---|---|
| `distribution_qualifying_visits_histogram.png` | Qualifying visit count per patient |
| `distribution_qualifying_visits_pie.png` | Patients with vs without qualifying visits |
| `distribution_patient_encounters.png` | Total encounter distribution |
| `distribution_ctfi_care_duration.png` | Mean CTFI episode length |
| `distribution_coci.png` | COCI score distribution |
| `distribution_ctfi.png` | CTFI score distribution |
| `coci_by_race.png` | Mean COCI by race |
| `coci_by_age_group.png` | Mean COCI by age group |
| `ctfi_vs_coci_kde_clustering.png` | KDE cluster plot of CTFI vs COCI |
