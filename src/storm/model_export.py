"""Export fitted locus-model results."""

from __future__ import annotations

import numpy as np
import pandas as pd

from storm.paper_constants import FIRST_AC_LOCUS


# ==============================================================================
# Constants
# ==============================================================================

PATIENT_LOCUS_KEY = ["patient_id", "locus_id"]
#: locus_model_results column -> locus_model_fit column, in output order.
MERGED_COLUMN_NAMES = {
    "p": "ploidy_p", "f": "tumor_fraction_f",
    "blood_total": "blood_total", "tumor_total": "biopsy_total",
    "obs_blood_A": "obs_blood_A", "obs_blood_B": "obs_blood_B", "obs_blood_R": "obs_blood_R",
    "obs_tumor_A": "obs_biopsy_A", "obs_tumor_B": "obs_biopsy_B", "obs_tumor_R": "obs_biopsy_R",
    "allele_a": "allele_a_bp", "allele_b": "allele_b_bp",
    "tumor_A": "state_A", "tumor_B": "state_B", "tumor_R": "state_R",
    "eps_mean": "eps_blood", "eps_map": "eps_blood_map", "blood_llr": "blood_llr", "is_hom": "is_hom",
    "nll": "nll", "post_new": "post_new", "post_cn": "post_cn",
    "R_t1": "r_t1_bp", "R_t2": "r_t2_bp",
    "num_changes": "num_changes", "ambiguous": "ambiguous",
    "from_1": "from_1_bp", "from_2": "from_2_bp", "to_1": "to_1_bp", "to_2": "to_2_bp",
}
LLR_COLUMNS = ["map_call", "eps_local", "eps_shrunk", "llr_local", "llr_shrunk", "llr_min", "llr_max"]
#: columns written empty where the locus has no blood epsilon posterior.
MODEL_STATE_COLUMNS = ["state_A", "state_B", "state_R", "nll", "post_new", "post_cn", "num_changes", "ambiguous",
                       "from_1_bp", "from_2_bp", "to_1_bp", "to_2_bp"]
FLOAT_COLUMNS = ["blood_total", "biopsy_total", "obs_blood_A", "obs_blood_B", "obs_blood_R", "obs_biopsy_A",
                 "obs_biopsy_B", "obs_biopsy_R", "state_A", "state_B", "state_R", "num_changes"]


# ==============================================================================
# Export
# ==============================================================================

def export_locus_model_fit(merged: pd.DataFrame, locus_llr: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Convert the locus_model_results and locus_llr tables to the locus_model_fit table.

    Parameters
    ----------
    merged : pd.DataFrame
        locus_model_results table (scripts/4_decorate.py).
    locus_llr : pd.DataFrame
        locus_llr table (scripts/5_filter.py).

    Returns
    -------
    (pd.DataFrame, int)
        The table and the number of rows without a blood epsilon posterior.
    """
    assert not merged.duplicated(PATIENT_LOCUS_KEY).any() and not locus_llr.duplicated(PATIENT_LOCUS_KEY).any()
    table = merged.merge(locus_llr[PATIENT_LOCUS_KEY + LLR_COLUMNS], on=PATIENT_LOCUS_KEY, how="left",
                         validate="one_to_one")
    table["has_llr"] = table.llr_min.notna()
    table["biopsy"] = table.patient_id
    table["locus_number"] = table.locus_id + 1
    table["class"] = np.where(table.locus_id < FIRST_AC_LOCUS, "C", "AC")
    table = table.rename(columns=MERGED_COLUMN_NAMES)
    table["blood_llr"] = table.blood_llr.fillna(0.0)
    for column in FLOAT_COLUMNS:
        table[column] = table[column].astype(float)
    table["ambiguous"] = table.ambiguous.astype(object)
    no_posterior = table.eps_blood.isna()
    table.loc[no_posterior, MODEL_STATE_COLUMNS] = np.nan
    columns = ["biopsy", "locus_id", "locus_number", "class"] + list(MERGED_COLUMN_NAMES.values()) + LLR_COLUMNS \
        + ["has_llr"]
    table = table.sort_values(PATIENT_LOCUS_KEY).reset_index(drop=True)
    return table[columns], int(no_posterior.sum())
