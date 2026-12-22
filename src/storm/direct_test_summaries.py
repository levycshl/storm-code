"""
Tables built from the direct paired test: locus shift rates by molecular group, fixed-set length summaries, the
Figure 2 cutoff and rate tables, the Results 2.2 text tables and the WGS comparison table.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from storm.paper_constants import FISHER_BUDGET, N_LOCI, SHORT_REPEAT_BP


# ==============================================================================
# Constants
# ==============================================================================

#: Figure 2a example biopsies (anonymous codes) per molecular group.
EXAMPLE_BIOPSIES = {"MSS": "B75", "MSI-H": "B45"}
ECDF_FLOOR_LOG10_P = -8.0
LOCUS_SHIFT_COLUMNS = ["locus_id", "locus_number", "class", "reference_length_bp", "reference_length_units",
                       "molecular_group", "n_observed", "n_shifted", "proportion_shifted", "pooled_observed",
                       "pooled_shifted", "in_fixed_set"]
LENGTH_BIN_COLUMNS = ["class", "bin_label", "bin_lower_bp", "bin_upper_bp_exclusive", "bin_width_bp", "n_loci",
                      "n_loci_shifted", "n_loci_never_shifted"]


# ==============================================================================
# Locus shift rates by molecular group
# ==============================================================================

def locus_shift_by_group(calls: pd.DataFrame, annotation: pd.DataFrame, locus_panel: pd.DataFrame) -> pd.DataFrame:
    """Per locus and molecular group: biopsies observed (eligible), biopsies shifted and their proportion.

    Parameters
    ----------
    calls : pd.DataFrame
        intermediate/paired_test_calls.
    annotation : pd.DataFrame
        base/biopsy_annotation.
    locus_panel : pd.DataFrame
        base/locus_panel.

    Returns
    -------
    pd.DataFrame
        intermediate/locus_shift_by_group (two rows per locus: MSS, MSI-H).
    """
    pairs = calls[["biopsy", "locus_id", "shifted_R"]].copy()
    annotation_by_biopsy = annotation.set_index("biopsy")
    panel_by_locus = locus_panel.set_index("locus_id")
    pairs["molecular_group"] = pairs.biopsy.map(annotation_by_biopsy.molecular_group)
    full_index = pd.MultiIndex.from_product([range(N_LOCI), ["MSS", "MSI-H"]], names=["locus_id", "molecular_group"])
    table = (pairs.groupby(["locus_id", "molecular_group"])
             .agg(n_observed=("biopsy", "nunique"), n_shifted=("shifted_R", "sum"))
             .reindex(full_index, fill_value=0).astype(int).reset_index())
    table["class"] = table.locus_id.map(panel_by_locus["class"])
    table["locus_number"] = table.locus_id + 1
    table["reference_length_bp"] = table.locus_id.map(panel_by_locus.ref_length_bp)
    table["reference_length_units"] = table.locus_id.map(panel_by_locus.ref_length_units)
    table["proportion_shifted"] = np.where(table.n_observed > 0,
                                           table.n_shifted / table.n_observed.replace(0, np.nan), np.nan)
    pooled = table.groupby("locus_id")[["n_observed", "n_shifted"]].transform("sum")
    table["pooled_observed"], table["pooled_shifted"] = pooled.n_observed, pooled.n_shifted
    table["in_fixed_set"] = table.locus_id.map(panel_by_locus.in_fixed_set)
    return table[LOCUS_SHIFT_COLUMNS].sort_values(["locus_id", "molecular_group"],
                                                  ascending=[True, False]).reset_index(drop=True)


# ==============================================================================
# Fixed set by repeat length
# ==============================================================================

def _fixed_set_lengths(fixed: pd.Series, locus_panel: pd.DataFrame) -> pd.DataFrame:
    panel_by_locus = locus_panel.set_index("locus_id")
    lengths = pd.DataFrame({"class": panel_by_locus["class"], "len": panel_by_locus.ref_length_bp, "fixed": fixed})
    lengths["width"] = lengths["class"].map({"C": 1, "AC": 2})
    lengths["lower"] = (lengths.len // lengths.width * lengths.width).astype(int)
    return lengths


def fixed_set_length_bins(fixed: pd.Series, locus_panel: pd.DataFrame) -> pd.DataFrame:
    """Figure S4. Loci per reference-length bin (C 1 bp, AC 2 bp), split into fixed-set and never-shifted loci.

    Parameters
    ----------
    fixed : pd.Series
        Fixed-set flag per locus_id (:func:`storm.direct_test.informative_loci`).
    locus_panel : pd.DataFrame
        base/locus_panel.

    Returns
    -------
    pd.DataFrame
        figures/s5_locus_length_bins.
    """
    lengths = _fixed_set_lengths(fixed, locus_panel)
    bins = lengths.groupby(["class", "lower", "width"]).agg(n_loci=("fixed", "size"),
                                                           n_loci_shifted=("fixed", "sum")).reset_index()
    bins["n_loci_never_shifted"] = bins.n_loci - bins.n_loci_shifted
    bins["bin_upper_bp_exclusive"] = bins.lower + bins.width
    bins["bin_label"] = np.where(bins.width == 1, bins.lower.astype(str),
                                 bins.lower.astype(str) + "–" + (bins.lower + bins.width - 1).astype(str))
    bins = bins.rename(columns={"lower": "bin_lower_bp", "width": "bin_width_bp"})
    bins["class"] = pd.Categorical(bins["class"], ["C", "AC"])
    bins = bins.sort_values(["class", "bin_lower_bp"]).reset_index(drop=True)
    bins["class"] = bins["class"].astype(str)
    bins = bins[LENGTH_BIN_COLUMNS]
    bins["n_loci_shifted"] = bins.n_loci_shifted.astype(int)
    return bins


def fixed_set_exclusion_summary(fixed: pd.Series, calls: pd.DataFrame, locus_panel: pd.DataFrame) -> pd.DataFrame:
    """Length summary of all, excluded (never shifted) and retained loci per repeat class.

    Parameters
    ----------
    fixed : pd.Series
        Fixed-set flag per locus_id.
    calls : pd.DataFrame
        intermediate/paired_test_calls (to tell observed from never-eligible loci).
    locus_panel : pd.DataFrame
        base/locus_panel.

    Returns
    -------
    pd.DataFrame
        figures/s5_exclusion_summary.
    """
    n_observed = calls.groupby("locus_id").size().reindex(range(N_LOCI), fill_value=0)
    never_eligible = n_observed == 0
    lengths = _fixed_set_lengths(fixed, locus_panel)
    rows = []
    for repeat_class in ["C", "AC"]:
        in_class = lengths["class"] == repeat_class
        subsets = {"all_targets": in_class,
                   "excluded_all_targets": in_class & ~lengths.fixed,
                   "excluded_observed_only": in_class & ~lengths.fixed & ~never_eligible,
                   "excluded_never_eligible": in_class & ~lengths.fixed & never_eligible,
                   "retained": in_class & lengths.fixed}
        for subset, members in subsets.items():
            subset_lengths = lengths.len[members]
            rows.append({"class": repeat_class, "subset": subset, "n_loci": int(members.sum()),
                         "length_sum_bp": int(subset_lengths.sum()), "mean_length_bp": subset_lengths.mean(),
                         "n_shorter_than_14bp": int((subset_lengths < SHORT_REPEAT_BP).sum()),
                         "share_shorter_than_14bp": (subset_lengths < SHORT_REPEAT_BP).mean()})
    return pd.DataFrame(rows)


# ==============================================================================
# Figure 2 tables
# ==============================================================================

def fisher_cutoff_points_table(calls: pd.DataFrame) -> pd.DataFrame:
    """Figure 2a: Fisher cutoff, shifted share and share of p at or below 10^-8 per example biopsy and class.

    Parameters
    ----------
    calls : pd.DataFrame
        intermediate/paired_test_calls.

    Returns
    -------
    pd.DataFrame
        figures/fig2a_fisher_ecdf_points.
    """
    points = []
    for group, biopsy in EXAMPLE_BIOPSIES.items():
        for repeat_class in ["C", "AC"]:
            class_calls = calls[(calls.biopsy == biopsy) & (calls["class"] == repeat_class)]
            log10_p = class_calls.log10_p_R.to_numpy()
            n_eligible = len(class_calls)
            cutoff = FISHER_BUDGET / n_eligible
            n_shifted = int(np.count_nonzero(log10_p <= np.log10(cutoff)))
            points.append({"biopsy": biopsy, "molecular_group": group,
                           "ihc_label": "pMMR" if group == "MSS" else "dMMR", "class": repeat_class,
                           "M": n_eligible, "n_shifted": n_shifted, "cutoff": cutoff,
                           "log10_cutoff": float(np.log10(cutoff)), "fraction_shifted": n_shifted / n_eligible,
                           "fraction_at_or_below_1e-8": float(np.mean(log10_p <= ECDF_FLOOR_LOG10_P))})
    return pd.DataFrame(points)


def _plot_group(annotation_row: pd.Series) -> str:
    """Figure 2b color group of one biopsy: POLE, MSH6 loss, MSH2 loss, else its IHC status."""
    if annotation_row.pole_variant:
        return "POLE"
    if annotation_row.msh6_loss:
        return "MSH6 loss"
    if annotation_row.ihc_loss == "MSH2":
        return "MSH2 loss"
    return "dMMR" if annotation_row.ihc_status == "dMMR" else "pMMR"


def biopsy_rate_scatter_table(rates: pd.DataFrame, annotation: pd.DataFrame) -> pd.DataFrame:
    """Figure 2b: per-biopsy C and AC fixed-set shift rates with plot groups, markers and zero-gutter regions.

    Parameters
    ----------
    rates : pd.DataFrame
        intermediate/biopsy_shift_rates.
    annotation : pd.DataFrame
        base/biopsy_annotation.

    Returns
    -------
    pd.DataFrame
        figures/fig2b_biopsy_rates.
    """
    annotation_by_biopsy = annotation.set_index("biopsy")
    c_rates = rates[rates["class"] == "C"].set_index("biopsy")
    ac_rates = rates[rates["class"] == "AC"].set_index("biopsy")
    table = pd.DataFrame(index=annotation_by_biopsy.index)
    table["molecular_group"] = annotation_by_biopsy.molecular_group
    table["plot_group"] = [_plot_group(annotation_by_biopsy.loc[biopsy]) for biopsy in table.index]
    table["M_C"], table["rate_C_all"] = c_rates.M, c_rates.rate_R_all
    table["n_fixed_C"], table["n_shifted_C"], table["c_shift_rate"] = \
        c_rates.n_fixed, c_rates.n_shifted_R_fixed, c_rates.rate_R_fixed
    table["M_AC"], table["rate_AC_all"] = ac_rates.M, ac_rates.rate_R_all
    table["n_fixed_AC"], table["n_shifted_AC"], table["ac_shift_rate"] = \
        ac_rates.n_fixed, ac_rates.n_shifted_R_fixed, ac_rates.rate_R_fixed
    initial_status = annotation_by_biopsy.ihc_status_initial
    table["ihc_discordant"] = (initial_status.isin(["dMMR", "pMMR"])) & \
        ((initial_status == "dMMR") != (annotation_by_biopsy.molecular_group == "MSI-H"))
    table["marker"] = annotation_by_biopsy.tissue_type.map({"endometrial": "circle", "ovarian": "square"})
    table["unfilled_benign"] = annotation_by_biopsy.benign
    c_zero, ac_zero = table.c_shift_rate == 0, table.ac_shift_rate == 0
    table["gutter_region"] = np.select([c_zero & ac_zero, c_zero, ac_zero], ["corner", "left", "bottom"], default="main")
    return table.reset_index().rename(columns={"index": "biopsy"}).sort_values("biopsy").reset_index(drop=True)


# ==============================================================================
# Results 2.2 text tables and the WGS comparison
# ==============================================================================

def length_quartile_shift_medians(locus_shift: pd.DataFrame) -> pd.DataFrame:
    """Median shift proportion of the shortest and longest quartile of fixed-set loci, per class and group.

    Parameters
    ----------
    locus_shift : pd.DataFrame
        intermediate/locus_shift_by_group.

    Returns
    -------
    pd.DataFrame
        figures/text_2_2_length_medians.
    """
    fixed_loci = locus_shift[locus_shift.in_fixed_set]
    rows = []
    for repeat_class in ["C", "AC"]:
        lengths = fixed_loci[(fixed_loci["class"] == repeat_class) & (fixed_loci.molecular_group == "MSS")] \
            .set_index("locus_id").reference_length_bp
        lower_quartile, upper_quartile = np.percentile(lengths, 25), np.percentile(lengths, 75)
        for group in ["MSS", "MSI-H"]:
            group_loci = fixed_loci[(fixed_loci["class"] == repeat_class) & (fixed_loci.molecular_group == group)]
            shortest = group_loci[group_loci.reference_length_bp <= lower_quartile]
            longest = group_loci[group_loci.reference_length_bp >= upper_quartile]
            rows.append({"class": repeat_class, "molecular_group": group, "n_loci": len(group_loci),
                         "shortest_max_bp": lower_quartile, "longest_min_bp": upper_quartile,
                         "n_loci_shortest": len(shortest), "n_loci_longest": len(longest),
                         "median_shift_prop_shortest": shortest.proportion_shifted.median(),
                         "median_shift_prop_longest": longest.proportion_shifted.median()})
    return pd.DataFrame(rows)


def tissue_type_shift_comparison(rates: pd.DataFrame, annotation: pd.DataFrame) -> pd.DataFrame:
    """C-shift rates of MSS biopsies (without POLE and benign) by tissue type, with a Mann-Whitney test.

    Parameters
    ----------
    rates : pd.DataFrame
        intermediate/biopsy_shift_rates.
    annotation : pd.DataFrame
        base/biopsy_annotation.

    Returns
    -------
    pd.DataFrame
        figures/text_2_2_tissue_type.
    """
    annotation_by_biopsy = annotation.set_index("biopsy")
    c_rates = rates[rates["class"] == "C"].set_index("biopsy")
    selected = (annotation_by_biopsy.molecular_group == "MSS") & ~annotation_by_biopsy.pole_variant \
        & ~annotation_by_biopsy.benign
    rows = []
    for tissue_type in ["endometrial", "ovarian"]:
        tissue_rates = c_rates[selected & (annotation_by_biopsy.tissue_type == tissue_type)]
        fixed_rates = tissue_rates.rate_R_fixed
        rows.append({"selection": "MSS without POLE and benign", "tissue_type": tissue_type,
                     "n_biopsies": len(tissue_rates), "median_c_shift_rate": fixed_rates.median(),
                     "q25_c_shift_rate": fixed_rates.quantile(.25), "q75_c_shift_rate": fixed_rates.quantile(.75),
                     "median_blood_R": tissue_rates.median_blood_R_all.median()})
    table = pd.DataFrame(rows)
    table["mann_whitney_p"] = mannwhitneyu(
        c_rates[selected & (annotation_by_biopsy.tissue_type == "endometrial")].rate_R_fixed,
        c_rates[selected & (annotation_by_biopsy.tissue_type == "ovarian")].rate_R_fixed,
        alternative="two-sided").pvalue
    msi_high = annotation_by_biopsy[annotation_by_biopsy.molecular_group == "MSI-H"]
    table["n_msih_endometrial"] = int((msi_high.tissue_type == "endometrial").sum())
    table["n_msih"] = len(msi_high)
    return table


def wgs_comparison_table(wgs: pd.DataFrame, rates: pd.DataFrame, annotation: pd.DataFrame,
                         biopsy_rates: pd.DataFrame) -> pd.DataFrame:
    """WGS measures per biopsy joined to the C / AC shift rates and the Figure 2b plot groups.

    Parameters
    ----------
    wgs : pd.DataFrame
        base/wgs_per_biopsy.
    rates : pd.DataFrame
        intermediate/biopsy_shift_rates.
    annotation : pd.DataFrame
        base/biopsy_annotation.
    biopsy_rates : pd.DataFrame
        figures/fig2b_biopsy_rates.

    Returns
    -------
    pd.DataFrame
        figures/s9_wgs.
    """
    annotation_by_biopsy = annotation.set_index("biopsy")
    biopsy_rates = biopsy_rates.set_index("biopsy")
    table = wgs.copy()
    table["c_shift_rate"] = table.biopsy.map(rates[rates["class"] == "C"].set_index("biopsy").rate_R_fixed)
    table["ac_shift_rate"] = table.biopsy.map(rates[rates["class"] == "AC"].set_index("biopsy").rate_R_fixed)
    table["plot_group"] = table.biopsy.map(biopsy_rates.plot_group)
    table["tissue_type"] = table.biopsy.map(annotation_by_biopsy.tissue_type)
    table["dmmr_msi_discordant"] = table.biopsy.map(
        (annotation_by_biopsy.ihc_status == "dMMR") & (annotation_by_biopsy.molecular_group == "MSS"))
    return table
