"""Test paired blood and biopsy non-germline fractions."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import gammaln, logsumexp

from storm.paper_constants import (
    ELIGIBILITY_BLOOD_LLR_NATS,
    ELIGIBILITY_MAX_BLOOD_R,
    ELIGIBILITY_MIN_MOLECULES,
    FISHER_BUDGET,
    N_LOCI,
)


# ==============================================================================
# Constants
# ==============================================================================

LOG10 = np.log(10.0)
PAIR_KEY = ["biopsy", "locus_id"]
CALL_COLUMNS = ["biopsy", "locus_id", "locus_number", "class", "n_blood", "n_biopsy", "x_blood", "x_biopsy", "x2_blood",
                "x2_biopsy", "M", "cutoff", "blood_r_frac", "biopsy_r_frac", "blood_r2_frac", "biopsy_r2_frac",
                "log10_p_R", "p_R", "shifted_R", "log10_p_R2", "p_R2", "shifted_R2", "in_fixed_set"]
SHIFT_RATE_COLUMNS = ["biopsy", "class", "molecular_group", "M", "cutoff", "n_shifted_R_all", "rate_R_all", "n_fixed",
                      "n_shifted_R_fixed", "rate_R_fixed", "n_shifted_R2_all", "rate_R2_all", "n_shifted_R2_fixed",
                      "rate_R2_fixed", "retention_R2_all", "retention_R2_fixed", "median_blood_R_all",
                      "median_blood_R2_all", "median_blood_R_fixed", "median_blood_R2_fixed"]
ELIGIBILITY_CRITERIA = ["blood_cov", "biopsy_cov", "blood_llr", "blood_r"]
CUTOFF_RELATIVE_SLACK = 1e-12   # a p-value equal to the cutoff up to this relative slack is a call


# ==============================================================================
# Test statistic
# ==============================================================================

def _log_binomial_coefficient(n: np.ndarray | int, k: np.ndarray | int) -> np.ndarray:
    return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)


def log10_hypergeometric_upper_tail(n_blood: int, n_biopsy: int, x_blood: int, x_biopsy: int) -> float:
    """log10 of the inclusive upper tail P(X >= x_biopsy) of the hypergeometric (one-sided Fisher, biopsy greater).

    Parameters
    ----------
    n_blood, n_biopsy : int
        Molecules counted in blood and biopsy.
    x_blood, x_biopsy : int
        Non-germline molecules in blood and biopsy.

    Returns
    -------
    float
        log10 p, clipped at 0.
    """
    total_non_germline = x_blood + x_biopsy
    biopsy_counts = np.arange(x_biopsy, min(n_biopsy, total_non_germline) + 1)
    log_tail = logsumexp(_log_binomial_coefficient(n_biopsy, biopsy_counts)
                         + _log_binomial_coefficient(n_blood, total_non_germline - biopsy_counts)
                         - _log_binomial_coefficient(n_blood + n_biopsy, total_non_germline))
    return min(0.0, float(log_tail) / LOG10)


def corrected_non_germline_fraction(count_a: np.ndarray, count_b: np.ndarray, count_r: np.ndarray,
                                    is_hom: np.ndarray, fvec_a: np.ndarray, fvec_b: np.ndarray,
                                    fvec_r: np.ndarray) -> np.ndarray:
    """Corrected non-germline fraction R from raw A/B/R channel counts and their length-visibility factors.

    Parameters
    ----------
    count_a, count_b, count_r : array
        Raw molecule counts of the A, B and R channels.
    is_hom : array of bool
        Homozygous blood genotype (B counts as non-germline).
    fvec_a, fvec_b, fvec_r : array
        Length-visibility factors of the three channels.

    Returns
    -------
    array
        (B + R) / total at homozygous loci, R / total otherwise, on corrected counts; NaN where the total is 0.
    """
    count_a = count_a / fvec_a
    count_b = count_b / fvec_b
    count_r = count_r / fvec_r
    total = count_a + count_b + count_r
    non_germline = np.where(is_hom, count_b + count_r, count_r)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(total > 0, non_germline / total, np.nan)


def far_non_germline_fraction(pairs: pd.DataFrame, length_counts: pd.DataFrame, sample: str) -> np.ndarray:
    """R2 fraction of one sample: corrected share of molecules farther than one repeat unit from every germline allele.

    Parameters
    ----------
    pairs : pd.DataFrame
        Eligible pairs with alleles (``allele_a_bp``, ``allele_b_bp``), ``is_hom``, ``class`` and the sample's fvec
        columns.
    length_counts : pd.DataFrame
        Per-length molecule counts (``biopsy, sample, locus_id, length_bp, n_molecules``).
    sample : str
        ``"blood"`` or ``"biopsy"``.

    Returns
    -------
    array
        R2 fraction for every row of ``pairs`` (NaN where the corrected total is 0).
    """
    sample_counts = length_counts[length_counts["sample"] == sample]
    pair_alleles = pairs[["biopsy", "locus_id", "allele_a_bp", "allele_b_bp", "is_hom", "class"]].copy()
    pair_alleles["unit_bp"] = np.where(pair_alleles["class"] == "C", 1, 2)
    per_length = sample_counts.merge(pair_alleles, on=PAIR_KEY, how="inner")
    length = per_length.length_bp.to_numpy()
    allele_a = per_length.allele_a_bp.to_numpy(); allele_b = per_length.allele_b_bp.to_numpy()
    has_allele_b = ~np.isnan(allele_b)
    is_hom = per_length.is_hom.to_numpy().astype(bool)
    unit_bp = per_length.unit_bp.to_numpy()
    n_molecules = per_length.n_molecules.to_numpy().astype(float)
    is_allele_a = length == allele_a
    is_allele_b = has_allele_b & (length == np.where(has_allele_b, allele_b, -1))
    distance_a = np.abs(length - allele_a)
    distance_b = np.where(has_allele_b & ~is_hom, np.abs(length - np.where(has_allele_b, allele_b, 0)), np.inf)
    is_far = ~is_allele_a & ~is_allele_b & (np.minimum(distance_a, distance_b) > unit_bp)
    per_length["n_far"] = np.where(is_far, n_molecules, 0.0)
    per_length["n_A"] = np.where(is_allele_a, n_molecules, 0.0)
    per_length["n_B"] = np.where(is_allele_b, n_molecules, 0.0)
    per_length["n"] = n_molecules
    per_pair = per_length.groupby(PAIR_KEY, sort=False)[["n_far", "n_A", "n_B", "n"]].sum()
    totals = pairs[["biopsy", "locus_id", "allele_a_bp", "allele_b_bp", "is_hom", "class"]].join(per_pair, on=PAIR_KEY) \
        .fillna({"n_far": 0, "n_A": 0, "n_B": 0, "n": 0})
    fvec_a = pairs[f"fvec_{sample}_A"].to_numpy()
    fvec_b = pairs[f"fvec_{sample}_B"].to_numpy()
    fvec_r = pairs[f"fvec_{sample}_R"].to_numpy()
    n_residual = totals.n.to_numpy() - totals.n_A.to_numpy() - totals.n_B.to_numpy()
    corrected_total = totals.n_A.to_numpy() / fvec_a + totals.n_B.to_numpy() / fvec_b + n_residual / fvec_r
    pair_unit_bp = np.where(totals["class"] == "C", 1, 2)
    pair_allele_a = totals.allele_a_bp.to_numpy(); pair_allele_b = totals.allele_b_bp.to_numpy()
    far_allele_b = np.where(totals.is_hom.to_numpy().astype(bool) & ~np.isnan(pair_allele_b)
                            & (pair_allele_b != pair_allele_a) & (np.abs(pair_allele_b - pair_allele_a) > pair_unit_bp),
                            totals.n_B.to_numpy() / fvec_b, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(corrected_total > 0, (far_allele_b + totals.n_far.to_numpy() / fvec_r) / corrected_total, np.nan)


# ==============================================================================
# Eligibility
# ==============================================================================

def pair_eligibility(channels: pd.DataFrame, genotype: pd.DataFrame) -> pd.DataFrame:
    """Every biopsy x locus with its eligibility flags and first failing criterion.

    Parameters
    ----------
    channels : pd.DataFrame
        base/abr_channels (raw blood counts and fvec factors).
    genotype : pd.DataFrame
        base/blood_genotype (``llr``, ``is_hom``, ``blood_total``, ``biopsy_total``).

    Returns
    -------
    pd.DataFrame
        One row per biopsy x locus with ``pass_*`` flags, ``reason`` (first failing criterion) and ``eligible``.
    """
    blood_channels = channels[["biopsy", "locus_id", "class", "blood_obs_A", "blood_obs_B", "blood_obs_R",
                               "fvec_blood_A", "fvec_blood_B", "fvec_blood_R"]]
    genotype_columns = genotype[["biopsy", "locus_id", "llr", "is_hom", "blood_total", "biopsy_total"]]
    merged = blood_channels.merge(genotype_columns, on=PAIR_KEY, validate="one_to_one")
    is_hom = merged.is_hom.to_numpy().astype(bool)
    blood_r = corrected_non_germline_fraction(
        merged.blood_obs_A.to_numpy(float), merged.blood_obs_B.to_numpy(float), merged.blood_obs_R.to_numpy(float),
        is_hom, merged.fvec_blood_A.to_numpy(), merged.fvec_blood_B.to_numpy(), merged.fvec_blood_R.to_numpy())
    table = pd.DataFrame({"biopsy": merged.biopsy, "locus_id": merged.locus_id, "locus_number": merged.locus_id + 1,
                          "class": merged["class"], "blood_total": merged.blood_total,
                          "biopsy_total": merged.biopsy_total, "blood_llr": merged.llr, "is_hom": is_hom,
                          "blood_r_frac": blood_r})
    table["pass_blood_cov"] = table.blood_total > ELIGIBILITY_MIN_MOLECULES
    table["pass_biopsy_cov"] = table.biopsy_total > ELIGIBILITY_MIN_MOLECULES
    table["pass_blood_llr"] = table.blood_llr.abs() > ELIGIBILITY_BLOOD_LLR_NATS
    table["pass_blood_r"] = table.blood_r_frac < ELIGIBILITY_MAX_BLOOD_R
    reason = np.full(len(table), "", dtype=object)
    for criterion in reversed(ELIGIBILITY_CRITERIA):
        reason = np.where(~table[f"pass_{criterion}"], criterion, reason)
    table["reason"] = reason
    table["eligible"] = table.reason == ""
    return table.sort_values(PAIR_KEY).reset_index(drop=True)


# ==============================================================================
# Paired test
# ==============================================================================

def paired_test_calls(channels: pd.DataFrame, eligibility: pd.DataFrame, length_counts: pd.DataFrame) -> pd.DataFrame:
    """The paired R / R2 Fisher test at every eligible pair.

    Parameters
    ----------
    channels : pd.DataFrame
        base/abr_channels.
    eligibility : pd.DataFrame
        Unrounded output of :func:`pair_eligibility` for these channels and the blood genotypes.
    length_counts : pd.DataFrame
        base/length_counts (``biopsy, sample, locus_id, length_bp, n_molecules``).

    Returns
    -------
    pd.DataFrame
        intermediate/paired_test_calls (columns ``CALL_COLUMNS``), sorted by biopsy and locus.
    """
    eligible = eligibility.loc[eligibility.eligible, PAIR_KEY + ["is_hom", "blood_r_frac"]]
    calls = channels.merge(eligible, on=PAIR_KEY, how="inner", validate="one_to_one")
    is_hom = calls.is_hom.to_numpy().astype(bool)
    calls["biopsy_r_frac"] = corrected_non_germline_fraction(
        calls.biopsy_obs_A.to_numpy(float), calls.biopsy_obs_B.to_numpy(float), calls.biopsy_obs_R.to_numpy(float),
        is_hom, calls.fvec_biopsy_A.to_numpy(), calls.fvec_biopsy_B.to_numpy(), calls.fvec_biopsy_R.to_numpy())
    calls["n_blood"] = calls[["blood_obs_A", "blood_obs_B", "blood_obs_R"]].sum(axis=1).round().astype(int)
    calls["n_biopsy"] = calls[["biopsy_obs_A", "biopsy_obs_B", "biopsy_obs_R"]].sum(axis=1).round().astype(int)
    calls["x_blood"] = np.rint(np.clip(calls.blood_r_frac, 0, 1) * calls.n_blood).astype(int)
    calls["x_biopsy"] = np.rint(np.clip(calls.biopsy_r_frac, 0, 1) * calls.n_biopsy).astype(int)
    calls["log10_p_R"] = [log10_hypergeometric_upper_tail(*counts)
                          for counts in zip(calls.n_blood, calls.n_biopsy, calls.x_blood, calls.x_biopsy)]
    calls["M"] = calls.groupby(["biopsy", "class"])["locus_id"].transform("size")
    calls["cutoff"] = FISHER_BUDGET / calls.M
    log10_threshold = np.log10(calls.cutoff) + np.log10(1 + CUTOFF_RELATIVE_SLACK)
    calls["shifted_R"] = calls.log10_p_R <= log10_threshold
    calls["p_R"] = np.power(10.0, calls.log10_p_R)
    sample_counts = length_counts[["biopsy", "sample", "locus_id", "length_bp", "n_molecules"]]
    calls = calls.reset_index(drop=True)
    calls["blood_r2_frac"] = far_non_germline_fraction(calls, sample_counts, "blood")
    calls["biopsy_r2_frac"] = far_non_germline_fraction(calls, sample_counts, "biopsy")
    calls["x2_blood"] = np.rint(np.clip(calls.blood_r2_frac, 0, 1) * calls.n_blood).astype(int)
    calls["x2_biopsy"] = np.rint(np.clip(calls.biopsy_r2_frac, 0, 1) * calls.n_biopsy).astype(int)
    calls["log10_p_R2"] = [log10_hypergeometric_upper_tail(*counts)
                           for counts in zip(calls.n_blood, calls.n_biopsy, calls.x2_blood, calls.x2_biopsy)]
    calls["shifted_R2"] = calls.log10_p_R2 <= log10_threshold
    calls["p_R2"] = np.power(10.0, calls.log10_p_R2)
    calls["in_fixed_set"] = calls.locus_id.map(informative_loci(calls))
    calls["locus_number"] = calls.locus_id + 1
    return calls[CALL_COLUMNS].sort_values(PAIR_KEY).reset_index(drop=True)


def informative_loci(calls: pd.DataFrame) -> pd.Series:
    """Fixed ("informative") locus set: True where at least one biopsy has a shifted_R call.

    Parameters
    ----------
    calls : pd.DataFrame
        Paired test calls with ``locus_id`` and ``shifted_R``.

    Returns
    -------
    pd.Series
        Boolean, indexed by locus_id 0..N_LOCI-1.
    """
    return calls.groupby("locus_id").shifted_R.any().reindex(range(N_LOCI), fill_value=False).astype(bool)


# ==============================================================================
# Per-biopsy shift rates
# ==============================================================================

def biopsy_shift_rates(calls: pd.DataFrame, annotation: pd.DataFrame) -> pd.DataFrame:
    """Per biopsy x class call counts and rates, over all eligible loci and over the fixed set.

    Parameters
    ----------
    calls : pd.DataFrame
        intermediate/paired_test_calls.
    annotation : pd.DataFrame
        base/biopsy_annotation (``molecular_group``).

    Returns
    -------
    pd.DataFrame
        intermediate/biopsy_shift_rates (columns ``SHIFT_RATE_COLUMNS``).
    """
    annotation_by_biopsy = annotation.set_index("biopsy")
    rows = []
    for (biopsy, repeat_class), biopsy_calls in calls.groupby(["biopsy", "class"]):
        fixed_calls = biopsy_calls[biopsy_calls.in_fixed_set]
        n_eligible = len(biopsy_calls)
        row = {"biopsy": biopsy, "class": repeat_class,
               "molecular_group": annotation_by_biopsy.molecular_group[biopsy], "M": n_eligible,
               "cutoff": FISHER_BUDGET / n_eligible,
               "n_shifted_R_all": int(biopsy_calls.shifted_R.sum()), "rate_R_all": biopsy_calls.shifted_R.mean(),
               "n_fixed": len(fixed_calls), "n_shifted_R_fixed": int(fixed_calls.shifted_R.sum()),
               "rate_R_fixed": fixed_calls.shifted_R.mean(),
               "n_shifted_R2_all": int(biopsy_calls.shifted_R2.sum()), "rate_R2_all": biopsy_calls.shifted_R2.mean(),
               "n_shifted_R2_fixed": int(fixed_calls.shifted_R2.sum()), "rate_R2_fixed": fixed_calls.shifted_R2.mean(),
               "median_blood_R_all": biopsy_calls.blood_r_frac.median(),
               "median_blood_R2_all": biopsy_calls.blood_r2_frac.median(),
               "median_blood_R_fixed": fixed_calls.blood_r_frac.median(),
               "median_blood_R2_fixed": fixed_calls.blood_r2_frac.median()}
        row["retention_R2_all"] = row["rate_R2_all"] / row["rate_R_all"] if row["rate_R_all"] > 0 else np.nan
        row["retention_R2_fixed"] = row["rate_R2_fixed"] / row["rate_R_fixed"] if row["rate_R_fixed"] > 0 else np.nan
        rows.append(row)
    rates = pd.DataFrame(rows)
    return rates[SHIFT_RATE_COLUMNS].sort_values(["biopsy", "class"]).reset_index(drop=True)
