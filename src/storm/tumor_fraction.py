"""Estimate native tumor fractions and dilution-panel membership."""

from __future__ import annotations

import numpy as np
import pandas as pd

from storm.paper_constants import DIPLOID_COPIES


# ==============================================================================
# Constants
# ==============================================================================

PAIR_KEY = ["biopsy", "locus_id"]
MEMBERSHIP_STATUS = "native_or_supported"
FRACTION_DEFINITION = "tumor fraction, diploid scale"
PREMEMBERSHIP_NO_ESTIMATE_REASON = "no_valid_joint_shift_C_locus_with_pooled_non_germline_copies"
HETEROZYGOUS_EPSILON_FACTOR = 1.5
EXCLUSION_REASONS = ["nonfinite_delta", "nonpositive_non_germline_copies", "nonpositive_alpha",
                     "nonpositive_denominator", "nonfinite_fraction"]


# ==============================================================================
# Per-locus fractions
# ==============================================================================

def per_locus_tumor_fractions(joint: pd.DataFrame, model: pd.DataFrame,
                              channels: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-locus tumor fraction by pooled-support inversion at every joint-shift C locus.

    Parameters
    ----------
    joint : pd.DataFrame
        intermediate/joint_pair_calls.
    model : pd.DataFrame
        intermediate/locus_model_fit (copy states).
    channels : pd.DataFrame
        base/abr_channels (corrected blood and biopsy channels).

    Returns
    -------
    (pd.DataFrame, pd.DataFrame)
        Every joint-shift C locus with its fraction and exclusion reason, and the admitted loci
        (intermediate/tumor_fraction_per_locus).
    """
    loci = joint[(joint["class"] == "C") & joint.joint_state.eq("joint_shift")].merge(
        model[PAIR_KEY + ["state_A", "state_B", "state_R", "is_hom", "blood_llr", "eps_blood", "eps_blood_map",
                          "ploidy_p", "tumor_fraction_f"]], on=PAIR_KEY, validate="one_to_one", suffixes=("", "_model"))
    loci = loci.merge(channels[PAIR_KEY + ["blood_A", "blood_B", "blood_R", "biopsy_A", "biopsy_B", "biopsy_R"]],
                      on=PAIR_KEY, validate="one_to_one")
    blood = loci[["blood_A", "blood_B", "blood_R"]].to_numpy(float)
    biopsy = loci[["biopsy_A", "biopsy_B", "biopsy_R"]].to_numpy(float)
    is_hom = loci.is_hom.astype(bool).to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        blood_share = np.where(is_hom, blood[:, 1] + blood[:, 2], blood[:, 2]) / blood.sum(1)
        biopsy_share = np.where(is_hom, biopsy[:, 1] + biopsy[:, 2], biopsy[:, 2]) / biopsy.sum(1)
    delta = biopsy_share - blood_share
    copies_a = loci.state_A.to_numpy(float)
    copies_b = loci.state_B.to_numpy(float)
    copies_r = loci.state_R.to_numpy(float)
    copy_total = copies_a + copies_b + copies_r
    non_germline_copies = np.where(is_hom, copies_b + copies_r, copies_r)
    epsilon = np.where(is_hom, blood_share, HETEROZYGOUS_EPSILON_FACTOR * blood_share)
    alpha = 1 - 4 * epsilon / 3
    denominator = alpha * non_germline_copies + (DIPLOID_COPIES - copy_total) * delta
    with np.errstate(divide="ignore", invalid="ignore"):
        fraction = 2 * delta / denominator
    admitted = np.isfinite(delta) & (non_germline_copies > 0) & np.isfinite(denominator) & (denominator > 0) \
        & np.isfinite(fraction) & np.isfinite(alpha) & (alpha > 0)
    loci["copy_total"] = copy_total
    loci["k_non_germline"] = non_germline_copies
    loci["blood_non_germline_frac"] = blood_share
    loci["biopsy_non_germline_frac"] = biopsy_share
    loci["delta_r"] = delta
    loci["epsilon_empirical"] = epsilon
    loci["alpha"] = alpha
    loci["inverse_denominator"] = denominator
    loci["tf_locus"] = fraction
    loci["admitted"] = admitted
    loci["out_of_range"] = (fraction < 0) | (fraction > 1)
    loci["exclusion_reason"] = np.select(
        [~np.isfinite(delta), non_germline_copies <= 0, ~np.isfinite(alpha) | (alpha <= 0),
         ~np.isfinite(denominator) | (denominator <= 0), ~np.isfinite(fraction)], EXCLUSION_REASONS, default="")
    loci.loc[admitted, "exclusion_reason"] = ""
    assert not loci.duplicated(PAIR_KEY).any()
    admitted_loci = loci[loci.admitted].copy().rename(columns={"inverse_denominator": "inverse_denominator_full"})
    admitted_loci["exclusion_reason"] = np.nan
    for source, alias in (("state_A", "copy_a"), ("state_B", "copy_b"), ("state_R", "copy_r")):
        admitted_loci[alias] = admitted_loci[source]
    return loci, admitted_loci.sort_values(PAIR_KEY).reset_index(drop=True)


def dilution_panel_loci(joint: pd.DataFrame, biopsies: set[str]) -> pd.DataFrame:
    """Joint-called (shift or no shift) C loci of the given biopsies: the loci the dilution simulation draws from.

    Parameters
    ----------
    joint : pd.DataFrame
        intermediate/joint_pair_calls.
    biopsies : set of str
        Biopsies with a premembership estimate.

    Returns
    -------
    pd.DataFrame
        intermediate/dilution_panel_loci.
    """
    in_panel = (joint["class"] == "C") & joint.joint_state.isin(["joint_shift", "joint_no_shift"]) \
        & joint.biopsy.isin(biopsies)
    return joint[in_panel][PAIR_KEY + ["locus_number", "joint_state"]].sort_values(PAIR_KEY).reset_index(drop=True)


# ==============================================================================
# Per-biopsy estimates and grid membership
# ==============================================================================

def premembership_estimates(per_locus: pd.DataFrame, annotation: pd.DataFrame, calls: pd.DataFrame) -> pd.DataFrame:
    """Per-biopsy median per-locus fraction and median depths, before the detection requirement.

    Parameters
    ----------
    per_locus : pd.DataFrame
        intermediate/tumor_fraction_per_locus.
    annotation : pd.DataFrame
        base/biopsy_annotation.
    calls : pd.DataFrame
        intermediate/paired_test_calls (median molecules per eligible C locus).

    Returns
    -------
    pd.DataFrame
        intermediate/tumor_fraction_estimates_premembership.
    """
    median_molecules = calls[calls["class"] == "C"].groupby("biopsy").agg(
        median_molecules_per_locus=("n_biopsy", "median"), median_blood_molecules_per_locus=("n_blood", "median"))
    locus_summary = per_locus.groupby("biopsy").tf_locus.agg(["median", "size"])
    estimates = annotation[["biopsy", "molecular_group", "pole_variant"]].sort_values("biopsy").reset_index(drop=True)
    estimates = estimates.join(median_molecules.astype(float), on="biopsy")
    estimates["tf_estimate"] = estimates.biopsy.map(locus_summary["median"])
    estimates["n_supporting_loci"] = estimates.biopsy.map(locus_summary["size"]).fillna(0).astype(int)
    estimates["has_estimate"] = estimates.tf_estimate.notna()
    estimates["no_estimate_reason"] = np.where(estimates.has_estimate, "", PREMEMBERSHIP_NO_ESTIMATE_REASON)
    return estimates


def member_estimates(premembership: pd.DataFrame, native_detection: pd.DataFrame) -> pd.DataFrame:
    """Per-biopsy estimates: a biopsy keeps its estimate when it is also detected at native depth (OR rule).

    Parameters
    ----------
    premembership : pd.DataFrame
        intermediate/tumor_fraction_estimates_premembership.
    native_detection : pd.DataFrame
        :func:`storm.classification.native_summed_excess_detection` (``detected_or``), indexed by biopsy.

    Returns
    -------
    pd.DataFrame
        intermediate/tumor_fraction_estimates.
    """
    detected = native_detection.detected_or.reindex(premembership.biopsy).to_numpy(bool)
    has_estimate = premembership.has_estimate.to_numpy(bool) & detected
    estimates = premembership[["biopsy", "molecular_group", "pole_variant", "median_molecules_per_locus",
                               "median_blood_molecules_per_locus", "n_supporting_loci"]].copy()
    estimates["tf_estimate"] = np.where(has_estimate, premembership.tf_estimate, np.nan)
    estimates["has_estimate"] = has_estimate
    estimates["no_estimate_reason"] = np.where(
        has_estimate, "", np.where(premembership.has_estimate, "native_or_not_detected", "no_supporting_loci"))
    estimates["fraction_definition"] = FRACTION_DEFINITION
    estimates["membership_status"] = np.where(has_estimate, MEMBERSHIP_STATUS, estimates.no_estimate_reason)
    return estimates


def dilution_grid_members(estimates: pd.DataFrame, annotation: pd.DataFrame, panel: pd.DataFrame,
                          calls: pd.DataFrame, shift_rates: pd.DataFrame) -> pd.DataFrame:
    """The biopsies with an estimate, as members of the dilution grid, with their panel size and shift shares.

    Parameters
    ----------
    estimates : pd.DataFrame
        intermediate/tumor_fraction_estimates.
    annotation : pd.DataFrame
        base/biopsy_annotation.
    panel : pd.DataFrame
        intermediate/dilution_panel_loci.
    calls : pd.DataFrame
        intermediate/paired_test_calls (``shifted_R`` at each panel locus).
    shift_rates : pd.DataFrame
        intermediate/biopsy_shift_rates.

    Returns
    -------
    pd.DataFrame
        intermediate/dilution_grid_members.
    """
    annotation_by_biopsy = annotation.set_index("biopsy")
    panel_calls = panel[PAIR_KEY].merge(calls[PAIR_KEY + ["shifted_R"]], on=PAIR_KEY, how="left", validate="1:1")
    assert panel_calls.shifted_R.notna().all(), "panel locus lacks a native shifted-R call"
    panel_summary = panel_calls.groupby("biopsy").agg(n_restricted_loci=("locus_id", "size"),
                                                      share_shifted=("shifted_R", "mean"))
    panel_summary["c_rate"] = shift_rates[shift_rates["class"] == "C"].set_index("biopsy").rate_R_fixed
    with_estimate = estimates[estimates.has_estimate].sort_values("biopsy")
    members = pd.DataFrame({"biopsy": with_estimate.biopsy.to_numpy()})
    members["category"] = np.where(annotation_by_biopsy.pole_variant.reindex(members.biopsy).astype(bool), "POLE",
                                   annotation_by_biopsy.molecular_group.reindex(members.biopsy))
    members["grp"] = annotation_by_biopsy.molecular_group.reindex(members.biopsy).to_numpy()
    members["f0"] = with_estimate.tf_estimate.to_numpy()
    for column in ("n_restricted_loci", "share_shifted", "c_rate"):
        members[column] = panel_summary[column].reindex(members.biopsy).to_numpy()
    members["grid_member"] = True
    members["membership_status"] = MEMBERSHIP_STATUS
    return members
