"""
visualizations.py
-----------------
Generates and saves all analysis plots for the wound registry project.

Plots produced:
  1. Distribution of qualifying wound care visits (histogram)
  2. Patients with vs without qualifying visits (pie chart)
  3. Distribution of patient encounters
  4. Distribution of average CTFI care episode length
  5. Distribution of COCI scores
  6. Distribution of CTFI scores
  7. Mean COCI by race
  8. Mean COCI by age group
  9. CTFI vs COCI KDE clustering plot
"""

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


def save_fig(filename: str):
    plt.savefig(
        f"outputs/{filename}.png",
        dpi=300,
        bbox_inches='tight',
        transparent=True,
        format='png',
        pad_inches=0.1,
    )
    plt.close()


def plot_qualifying_visits(main_df: pd.DataFrame, daily_visits: pd.DataFrame):
    qualifying_visit_counts = daily_visits.groupby('person_id').size().reset_index(name='Qualifying Visits')
    plot_df = main_df[['person_id', 'Total Number of Encounters']].merge(
        qualifying_visit_counts, on='person_id', how='left'
    )
    plot_df['Qualifying Visits'] = plot_df['Qualifying Visits'].fillna(0).astype(int)

    patients_with = (plot_df['Qualifying Visits'] > 0).sum()
    patients_without = (plot_df['Qualifying Visits'] == 0).sum()
    total_enc = plot_df['Total Number of Encounters'].sum()
    total_qual = plot_df['Qualifying Visits'].sum()

    print("=" * 45)
    print(f"Total Patients:                    {len(plot_df):>8,}")
    print(f"Patients with qualifying visits:   {patients_with:>8,}")
    print(f"Patients without qualifying visits:{patients_without:>8,}")
    print(f"Total encounters (all):            {total_enc:>8,}")
    print(f"Total qualifying visits:           {total_qual:>8,}")
    print(f"% of encounters that are qualifying:{total_qual/total_enc*100:>7.1f}%")
    print("=" * 45)

    # Histogram
    fig, ax = plt.subplots(figsize=(10, 6))
    qualifying_only = plot_df[plot_df['Qualifying Visits'] <= 25]['Qualifying Visits']
    ax.hist(qualifying_only, bins=25, color='coral', alpha=0.85, edgecolor='white')
    ax.set_title('Distribution of Qualifying Wound Care Visits\n(patients with at least 1)', fontsize=14)
    ax.set_xlabel('Qualifying Visits per Patient', fontsize=12)
    ax.set_ylabel('Number of Patients', fontsize=12)
    ax.set_xlim(0, 25)
    plt.tight_layout()
    save_fig('distribution_qualifying_visits_histogram')

    # Pie chart
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.pie(
        [patients_with, patients_without],
        labels=['Has Qualifying Visits', 'No Qualifying Visits'],
        colors=['coral', 'steelblue'],
        autopct='%1.1f%%',
        startangle=90,
        textprops={'fontsize': 13},
    )
    ax.set_title('Patients With vs Without\nQualifying Wound Care Visits', fontsize=14)
    plt.tight_layout()
    save_fig('distribution_qualifying_visits_pie')


def plot_encounter_distribution(main_df: pd.DataFrame):
    temp_df = main_df[main_df['Total Number of Encounters'] <= 500]
    plt.hist(temp_df['Total Number of Encounters'], bins=20, edgecolor='black')
    plt.xlabel('Number of Encounters')
    plt.ylabel('Number of Patients')
    plt.grid(True, alpha=0.3)
    plt.title('Distribution of Patient Encounters (Encounters <= 500)')
    save_fig('distribution_patient_encounters')


def plot_ctfi_care_duration(main_df: pd.DataFrame):
    temp_df = main_df[main_df['Mean Length of CTFI Care'] <= 200]
    plt.hist(temp_df['Mean Length of CTFI Care'], bins=25, edgecolor='black')
    plt.xlabel('Mean Length of CTFI Care (Days)')
    plt.ylabel('Number of Patients')
    plt.grid(True, alpha=0.3)
    plt.title('Distribution of Average Length of CTFI Care Episodes')
    save_fig('distribution_ctfi_care_duration')


def plot_coci_distribution(main_df: pd.DataFrame):
    plt.hist(main_df['COCI'], bins=20, edgecolor='black')
    plt.xlabel('Bice-Boxerman Continuity of Care Index (COCI)')
    plt.ylabel('Number of Patients')
    plt.grid(True, alpha=0.3)
    plt.title('Distribution of COCI Scores')
    plt.axvline(np.mean(main_df['COCI']), color='red', linestyle='--')
    save_fig('distribution_coci')


def plot_ctfi_distribution(main_df: pd.DataFrame):
    plt.hist(main_df['CTFI Score'], bins=20, edgecolor='black')
    plt.xlabel('Care Trajectory Follow-Up Index (CTFI)')
    plt.ylabel('Number of Patients')
    plt.grid(True, alpha=0.3)
    plt.title('Distribution of CTFI Scores')
    plt.axvline(np.mean(main_df['CTFI Score']), color='red', linestyle='--')
    save_fig('distribution_ctfi')


def plot_coci_by_race(main_df: pd.DataFrame):
    race_df = (
        main_df[['race_concept_id', 'COCI']]
        .groupby('race_concept_id', as_index=False)
        .mean()
    )
    race_counts = main_df['race_concept_id'].value_counts()

    plt.figure(figsize=(12, 6))
    bars = plt.bar(race_df['race_concept_id'], race_df['COCI'], edgecolor='black')
    plt.xlabel('Race')
    plt.ylabel('Bice-Boxerman Continuity of Care Index (COCI)')
    plt.title('COCI Scores vs Race')
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45, ha='right')
    plt.ylim(0, 1.0)

    for x, y in zip(race_df['race_concept_id'], race_df['COCI']):
        n = race_counts[x]
        plt.text(x, y + 0.01, f"n={n}", ha='center', va='bottom', fontsize=9)

    plt.gcf().patch.set_alpha(0.0)
    plt.tight_layout()
    save_fig('coci_by_race')


def plot_coci_by_age(main_df: pd.DataFrame):
    temp_df = main_df.loc[main_df['Patient Mean Age'] >= 20].copy()
    bins = list(range(0, int(temp_df['Patient Mean Age'].max()) + 10, 10))
    labels = [f"{i}-{i+10}" for i in bins[:-1]]

    temp_df['age_group'] = pd.cut(temp_df['Patient Mean Age'], bins=bins, labels=labels, right=False)
    age_df = temp_df.groupby('age_group', as_index=False)['COCI'].mean()
    age_df['age_group'] = pd.Categorical(age_df['age_group'], categories=labels, ordered=True)
    age_df = age_df.sort_values('age_group')
    age_counts = temp_df['age_group'].value_counts()

    plt.figure(figsize=(12, 6))
    bars = plt.bar(age_df['age_group'], age_df['COCI'], edgecolor='black')
    plt.title('Mean COCI by Age Group')
    plt.xlabel('Age Group')
    plt.ylabel('Mean Bice-Boxerman Continuity of Care Index (COCI)')
    plt.ylim(0, 1.0)
    plt.grid(axis='y', alpha=0.3)
    plt.xticks(rotation=45, ha='right')

    for x, y in zip(age_df['age_group'], age_df['COCI']):
        n = age_counts[x]
        plt.text(x, y + 0.01, f"n={n}", ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    save_fig('coci_by_age_group')


def plot_ctfi_coci_clustering(main_df: pd.DataFrame):
    main_df_2 = main_df.dropna(subset=['CTFI Score', 'COCI']).reset_index(drop=True)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(main_df_2[['CTFI Score', 'COCI']].values)
    kmeans = KMeans(n_clusters=4, random_state=42)
    main_df_2['cluster'] = kmeans.fit_predict(X_scaled)

    colors = ['#2A9D8F', '#E07B39', '#4A7BA7', '#FA8072']
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)

    for cluster_id in sorted(main_df_2['cluster'].unique()):
        cluster_data = main_df_2[main_df_2['cluster'] == cluster_id]
        sns.kdeplot(
            x=cluster_data['COCI'],
            y=cluster_data['CTFI Score'],
            color=colors[cluster_id],
            fill=True,
            alpha=0.45,
            thresh=0.05,
            levels=20,
            bw_adjust=0.8,
            ax=ax,
        )

    legend_handles = [
        mpatches.Patch(color=colors[i], alpha=0.7, label=f'Cluster {i}')
        for i in range(4)
    ]
    ax.legend(handles=legend_handles, loc='upper left')
    ax.set_xlabel('COCI Score')
    ax.set_ylabel('CTFI Score')
    ax.set_title('CTFI vs COCI Score Correlation')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    save_fig('ctfi_vs_coci_kde_clustering')

    cluster_summary = main_df_2.groupby('cluster').agg(
        COCI_mean=('COCI', 'mean'),
        CTFI_mean=('CTFI Score', 'mean'),
        count=('COCI', 'size'),
    )
    cluster_summary['Percent of the Registry'] = (
        cluster_summary['count'] / cluster_summary['count'].sum() * 100
    )
    print(cluster_summary)
