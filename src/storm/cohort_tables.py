"""Cohort summary and per-biopsy tables."""

from __future__ import annotations

import pandas as pd


# ==============================================================================
# Constants
# ==============================================================================

#: data level -> (full name, printed code)
PATHOLOGY_NAMES_AND_CODES = {
    'endometrioid_adenocarcinoma': ('Endometrioid adenocarcinoma', 'EAC'),
    'serous_carcinoma': ('Serous carcinoma', 'SC'),
    'clear_cell_carcinoma': ('Clear cell carcinoma', 'CCC'),
    'benign': ('Benign', 'Benign'),
    'carcinosarcoma': ('Carcinosarcoma', 'CS'),
    'adenosarcoma': ('Adenosarcoma', 'AS'),
    'mixed_serous_and_endometrioid_carcinoma': ('Mixed serous and endometrioid carcinoma', 'MSEC'),
    'dedifferentiated_endometrial_carcinoma': ('Dedifferentiated endometrial carcinoma', 'DDEC'),
    'low_grade_endometrial_stromal_sarcoma': ('Low-grade endometrial stromal sarcoma', 'LGESS'),
    'high_grade_endometrial_carcinoma_with_clear_cell_features': ('High-grade endometrial carcinoma with clear cell features',
                                                                  'HGEC-CC'),
    'high_grade_endometrial_carcinoma': ('High-grade endometrial carcinoma', 'HGEC'),
    'mucinous_carcinoma': ('Mucinous carcinoma', 'MC'),
    'metastatic_high_grade_serous_carcinoma': ('Metastatic high-grade serous carcinoma', 'mHGSC'),
    'mucinous_cystadenoma': ('Mucinous cystadenoma', 'MCA'),
    'other': ('Other', 'Other')}
TISSUE_CODES = {'endometrial': 'E', 'ovarian': 'O'}
#: annotation variables summarized in Table S1, in order.
COHORT_SUMMARY_VARIABLES = ["tissue_type", "molecular_group", "pathology", "benign", "figo_stage", "figo_stage_group",
                            "ihc_status", "ihc_status_initial", "ihc_loss", "rereviewed", "pole_variant", "msh6_loss"]


# ==============================================================================
# Table S1: cohort summary
# ==============================================================================

def _figo_stage_group(stage: object) -> str:
    """FIGO stage collapsed to I-IV (``nd`` kept, anything else ``other``)."""
    stage = str(stage).strip()
    if stage == "nd":
        return "nd"
    for group in ("IV", "III", "II", "I"):
        if stage.startswith(group):
            return group
    return "other"


def cohort_summary_table(annotation: pd.DataFrame) -> pd.DataFrame:
    """Biopsy counts per level of every annotation variable, overall, by tissue type and by molecular group.

    Parameters
    ----------
    annotation : pd.DataFrame
        base/biopsy_annotation read with ``keep_default_na=False``.

    Returns
    -------
    pd.DataFrame
        figures/table_s1_cohort_summary.
    """
    annotation = annotation.copy()
    annotation.loc[annotation.benign, "pathology"] = "benign"
    annotation["ihc_loss"] = annotation.ihc_loss.str.strip()
    annotation["figo_stage_group"] = annotation.figo_stage.map(_figo_stage_group)
    rows = []
    for variable in COHORT_SUMMARY_VARIABLES:
        for level, biopsies in annotation.groupby(annotation[variable].astype(str), sort=True):
            rows.append({"variable": variable, "level": level, "n_total": len(biopsies),
                         "share_total": len(biopsies) / len(annotation),
                         "n_endometrial": int((biopsies.tissue_type == "endometrial").sum()),
                         "n_ovarian": int((biopsies.tissue_type == "ovarian").sum()),
                         "n_msi_h": int((biopsies.molecular_group == "MSI-H").sum()),
                         "n_mss": int((biopsies.molecular_group == "MSS").sum())})
    return pd.DataFrame(rows)


# ==============================================================================
# Table S2: per-biopsy details
# ==============================================================================

def patient_details_table(annotation: pd.DataFrame, eligible_pairs: pd.DataFrame, shift_rates: pd.DataFrame,
                          model_fit: pd.DataFrame, tumor_fraction: pd.DataFrame) -> pd.DataFrame:
    """One row per biopsy: annotation, eligible loci and median depths per class, shift rates, model fit and the
    tumor-fraction estimate.

    Parameters
    ----------
    annotation : pd.DataFrame
        base/biopsy_annotation read with ``keep_default_na=False``.
    eligible_pairs : pd.DataFrame
        ``biopsy, class, n_blood, n_biopsy`` of intermediate/paired_test_calls.
    shift_rates : pd.DataFrame
        intermediate/biopsy_shift_rates.
    model_fit : pd.DataFrame
        intermediate/biopsy_model_fit.
    tumor_fraction : pd.DataFrame
        intermediate/tumor_fraction_estimates.

    Returns
    -------
    pd.DataFrame
        figures/table_s2_patient_details.
    """
    depth = eligible_pairs.groupby(["biopsy", "class"]).agg(
        n_eligible_loci=("n_blood", "size"), median_biopsy_molecules=("n_biopsy", "median"),
        median_blood_molecules=("n_blood", "median")).reset_index()
    shift_rates = shift_rates[["biopsy", "class", "n_fixed", "n_shifted_R_fixed", "rate_R_fixed", "rate_R2_fixed",
                               "rate_R_all", "rate_R2_all"]]
    by_class = depth.merge(shift_rates, on=["biopsy", "class"], how="outer")
    wide = None
    for repeat_class, suffix in (("C", "c"), ("AC", "ac")):
        class_columns = by_class[by_class["class"] == repeat_class].drop(columns="class").set_index("biopsy") \
            .add_suffix("_" + suffix)
        wide = class_columns if wide is None else wide.join(class_columns)
    wide = wide.reset_index()
    model_fit = model_fit[["biopsy", "tumor_fraction_f", "ploidy_p", "n_loci_contributing"]].rename(
        columns={"tumor_fraction_f": "model_tumor_fraction", "ploidy_p": "model_ploidy",
                 "n_loci_contributing": "model_n_loci"})
    tumor_fraction = tumor_fraction[["biopsy", "tf_estimate", "n_supporting_loci", "has_estimate"]].rename(
        columns={"tf_estimate": "tumor_fraction_estimate", "n_supporting_loci": "tumor_fraction_n_loci",
                 "has_estimate": "tumor_fraction_has_estimate"})
    table = annotation.merge(wide, on="biopsy", how="left", validate="1:1") \
        .merge(model_fit, on="biopsy", how="left", validate="1:1") \
        .merge(tumor_fraction, on="biopsy", how="left", validate="1:1")
    return table.sort_values("biopsy").reset_index(drop=True)
