"""Classify biopsies from native-depth shift measurements."""

from __future__ import annotations

import numpy as np
import pandas as pd

from storm.paper_constants import BAND_ALL_MIN_DRAWS, Q_REFERENCE, RATE_TEST_MIN_CALLS, Z_GATE
from storm.tumor_fraction import MEMBERSHIP_STATUS


# ==============================================================================
# Constants
# ==============================================================================

FRACTION_FIELDS = ["tf_estimate", "has_estimate", "no_estimate_reason", "fraction_definition", "membership_status"]
CLASSIFICATION_COLUMNS = ["biopsy", "molecular_group", "pole_variant", "class_group", "n_loci", "c_shift_rate",
                          "rate_r", "rate_r2", "sum_r_excess", "sum_r2_excess", "null_variance", "z", "q", "detected",
                          "z_q", "se_q", "classification", "classification_error", "sum_detected", "rate_detected",
                          "detected_or", "rate_only", "classification_or", "k_count", "rate_denominator",
                          "sum_unclassified", "or_unclassified"] + FRACTION_FIELDS
Q_POINT_COLUMNS = ["biopsy", "group", "grid_member", "has_estimate", "membership_status", "no_estimate_reason",
                   "tf_estimate", "q", "z", "detected", "plotted", "sum_detected", "rate_detected", "detected_or",
                   "rate_only", "classification_or"]


# ==============================================================================
# Native detection and classification
# ==============================================================================

def zq_variance_term(r2_share, near_share):
    """Per-locus variance term of the R2 excess minus Q_REFERENCE times the R excess.

    Parameters
    ----------
    r2_share : array
        Pooled share of far (R2) molecules.
    near_share : array
        Pooled share of near non-germline molecules (R minus R2).

    Returns
    -------
    array
        Variance of one molecule's contribution to the z_Q numerator.
    """
    weighted_mean = (1 - Q_REFERENCE) * r2_share - Q_REFERENCE * near_share
    return (1 - Q_REFERENCE) ** 2 * r2_share + Q_REFERENCE ** 2 * near_share - weighted_mean ** 2


def native_summed_excess_detection(calls: pd.DataFrame) -> pd.DataFrame:
    """Per-biopsy detection and classification at native depth over all eligible C pairs.

    Summed R / R2 excess, null variance, z, Q, z_Q, sum / rate / OR detection and the sum-gated classification.

    Parameters
    ----------
    calls : pd.DataFrame
        intermediate/paired_test_calls.

    Returns
    -------
    pd.DataFrame
        Indexed by biopsy.
    """
    pairs = calls[calls["class"] == "C"].copy()
    pairs["r_excess"] = pairs.biopsy_r_frac - pairs.blood_r_frac
    pairs["r2_excess"] = pairs.biopsy_r2_frac - pairs.blood_r2_frac
    n_total = pairs.n_blood + pairs.n_biopsy
    pooled_r = (pairs.x_blood + pairs.x_biopsy) / n_total
    inverse_counts = 1 / pairs.n_blood + 1 / pairs.n_biopsy
    pairs["null_variance_term"] = pooled_r * (1 - pooled_r) * inverse_counts
    pooled_r2 = (pairs.x2_blood + pairs.x2_biopsy) / n_total
    pooled_near = ((pairs.x_blood - pairs.x2_blood) + (pairs.x_biopsy - pairs.x2_biopsy)) / n_total
    pairs["q_variance_term"] = zq_variance_term(pooled_r2, pooled_near) * inverse_counts
    detection = pairs.groupby("biopsy").agg(n_loci=("r_excess", "size"), sum_r_excess=("r_excess", "sum"),
                                            sum_r2_excess=("r2_excess", "sum"), null_variance=("null_variance_term", "sum"),
                                            rate_r=("shifted_R", "mean"), rate_r2=("shifted_R2", "mean"),
                                            var_q=("q_variance_term", "sum"))
    detection["z"] = detection.sum_r_excess / np.sqrt(detection.null_variance)
    positive_excess = detection.sum_r_excess > 0
    detection["q"] = np.where(positive_excess,
                              detection.sum_r2_excess / detection.sum_r_excess.where(positive_excess), np.nan)
    detection["z_q"] = (detection.sum_r2_excess - Q_REFERENCE * detection.sum_r_excess) / np.sqrt(detection.var_q)
    detection["se_q"] = np.where(positive_excess,
                                 np.sqrt(detection.var_q) / detection.sum_r_excess.where(positive_excess), np.nan)
    sum_detected = detection.z > Z_GATE
    detection["classification"] = np.where(
        ~sum_detected, "undetected",
        np.where(detection.z_q > Z_GATE, "MSI-H", np.where(detection.z_q < -Z_GATE, "MSS", "unclassified")))
    detection["sum_detected"] = sum_detected
    detection["k_count"] = pairs.groupby("biopsy").shifted_R.sum().astype(int)
    detection["rate_denominator"] = detection.n_loci
    detection["rate_detected"] = detection.k_count >= RATE_TEST_MIN_CALLS
    detection["detected_or"] = sum_detected | detection.rate_detected
    detection["rate_only"] = detection.rate_detected & ~sum_detected
    detection["classification_or"] = np.where(detection.rate_only, "unclassified", detection.classification)
    detection["sum_unclassified"] = detection.classification.eq("unclassified")
    detection["or_unclassified"] = detection.classification_or.eq("unclassified")
    return detection


# ==============================================================================
# Undiluted classification
# ==============================================================================

def undiluted_classification(native_detection: pd.DataFrame, annotation: pd.DataFrame, shift_rates: pd.DataFrame,
                             estimates: pd.DataFrame) -> pd.DataFrame:
    """Native-depth detection and classification per biopsy, with the classification error and fraction fields.

    Parameters
    ----------
    native_detection : pd.DataFrame
        :func:`native_summed_excess_detection`, indexed by biopsy.
    annotation : pd.DataFrame
        base/biopsy_annotation.
    shift_rates : pd.DataFrame
        intermediate/biopsy_shift_rates.
    estimates : pd.DataFrame
        intermediate/tumor_fraction_estimates.

    Returns
    -------
    pd.DataFrame
        intermediate/undiluted_classification.
    """
    annotation_by_biopsy = annotation.set_index("biopsy")
    estimates = estimates.set_index("biopsy")
    table = native_detection.sort_index().copy()
    table.index.name = "biopsy"
    table["molecular_group"] = annotation_by_biopsy.molecular_group.reindex(table.index)
    table["pole_variant"] = annotation_by_biopsy.pole_variant.reindex(table.index).astype(bool)
    table["class_group"] = np.where(table.pole_variant, "POLE", table.molecular_group)
    table["c_shift_rate"] = shift_rates[shift_rates["class"] == "C"].set_index("biopsy").rate_R_fixed \
        .reindex(table.index)
    table["detected"] = table.sum_detected
    table["classification_error"] = np.where(
        (table.class_group != "MSI-H") & (table.classification == "MSI-H"), "false MSI-H",
        np.where((table.class_group == "MSI-H") & (table.classification == "MSS"), "false MSS", ""))
    for field in FRACTION_FIELDS:
        table[field] = estimates[field].reindex(table.index)
    return table.reset_index()[CLASSIFICATION_COLUMNS]


# ==============================================================================
# Figure S6 Q tables
# ==============================================================================

def q_figure_tables(classification: pd.DataFrame, estimates: pd.DataFrame,
                    q_thresholds: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Undiluted biopsy points and the band across all simulated draws with defined Q.

    Parameters
    ----------
    classification : pd.DataFrame
        intermediate/undiluted_classification.
    estimates : pd.DataFrame
        intermediate/tumor_fraction_estimates.
    q_thresholds : pd.DataFrame
        intermediate/q_threshold_derivation.csv (pooled per-draw Q quantiles from the dilution engine).

    Returns
    -------
    (pd.DataFrame, pd.DataFrame)
        figures/fig4d_q_undiluted and figures/fig4d_q_band_all.
    """
    points = classification.copy()
    estimates = estimates.set_index("biopsy")
    points["group"] = points.molecular_group
    for field in ("has_estimate", "no_estimate_reason", "tf_estimate"):
        points[field] = points.biopsy.map(estimates[field])
    points["grid_member"] = points.has_estimate.astype(bool)
    points["membership_status"] = np.where(points.grid_member, MEMBERSHIP_STATUS, "not_selected")
    points["detected"] = points.z > Z_GATE
    points["plotted"] = points.has_estimate.astype(bool) & points.q.notna()
    points = points[Q_POINT_COLUMNS].sort_values(["group", "biopsy"]).reset_index(drop=True)
    band_all = q_thresholds[["molecular_group", "tumor_fraction", "n_draws_q_defined", "q_p10", "q_p50",
                             "q_p90"]].rename(columns={"molecular_group": "group", "n_draws_q_defined": "n_q_defined"})
    band_all["drawn"] = band_all.n_q_defined >= BAND_ALL_MIN_DRAWS
    return points, band_all
