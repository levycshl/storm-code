"""Format and load STORM input data."""

from __future__ import annotations

from functools import cached_property
from pathlib import Path

import pandas as pd

from storm.io import load_project_data, load_msl_adjustments


def build_counter_dataframe(sample_counters, sample_names):
    """
    Convert nested list of counters into a tidy DataFrame.

    Parses sample_names like 'B01_blood' into patient + sample_type.

    Returns
    -------
    pd.DataFrame
        MultiIndexed by (patient, sample_type, locus), column 'counts' contains Counter objects;
        patients are ordered as in sample_names.
    """
    records = []
    for sample_name, counters in zip(sample_names, sample_counters):
        try:
            patient, sample_type = sample_name.rsplit('_', 1)
        except ValueError:
            raise ValueError(f"Sample name '{sample_name}' is not in expected format 'patient_sampletype'")

        for locus_idx, counter in enumerate(counters):
            records.append({
                "patient": patient,
                "sample_type": sample_type,
                "locus": locus_idx,
                "counts": counter
            })

    df = pd.DataFrame(records)
    df['patient'] = pd.Categorical(df['patient'], categories=pd.unique(df['patient']))
    df['sample_type'] = df['sample_type'].astype('category')
    df = df.set_index(['patient', 'sample_type', 'locus'])
    return df.sort_index()


def align_patient_table(patient_data: pd.DataFrame, patient_names: list[str]) -> pd.DataFrame:
    """
    Index the cohort annotation by biopsy, in the order of the project's patient names.

    Parameters
    ----------
    patient_data : pd.DataFrame
        cohort_annotation.tsv (one row per biopsy).
    patient_names : list[str]
        Biopsy codes in the order of the blood count columns.

    Returns
    -------
    pd.DataFrame
        The annotation indexed by biopsy, with a missing ``loss`` written as "nd".
    """
    patient_data = patient_data.set_index('biopsy', drop=False).loc[patient_names].copy()
    patient_data['loss'] = patient_data['loss'].fillna("nd")
    return patient_data


class StormLoader:
    """
    Central data loader for the STORM pipeline.

    Wraps loaded project data and provides convenient access via
    cached properties for downstream analysis stages.
    """

    def __init__(self, data_dir: Path, dataset: str):
        self.data_dir = data_dir
        self.dataset = dataset
        self.data = load_project_data(dataset, data_dir)

        self.sample_names = self.data['sample_names']
        self.patient_names = self.data['patient_names']
        self.panel_info = self.data['panel_info']
        self.patient_data = self.data['patient_data']
        self.sample_counters = self.data['sample_counters']
        self.corrected_counters = self.data['corrected_counters']
        self.ldist_df = build_counter_dataframe(self.corrected_counters, self.sample_names)
        self.raw_counts_df = build_counter_dataframe(self.sample_counters, self.sample_names)
        self.patient_data = align_patient_table(self.patient_data, self.patient_names)

    @cached_property
    def msl_adjustments(self):
        return load_msl_adjustments(self.dataset, self.data_dir)
