"""Build blood-side tables and summaries."""

from __future__ import annotations

import numpy as np
import pandas as pd

from storm.base_tables import channel_visibility_factors
from storm.paper_constants import ELIGIBILITY_MAX_BLOOD_R, FIRST_AC_LOCUS, MIN_ALLELES_PER_LENGTH, TECHNICAL_ERROR_MAX_LRRR


# ==============================================================================
# Constants
# ==============================================================================

PAIR_KEY = ["biopsy", "locus_id"]
R_BIN_EDGES = np.r_[np.arange(0, ELIGIBILITY_MAX_BLOOD_R, 0.02), ELIGIBILITY_MAX_BLOOD_R, 1.0]
#: Figure 1a / S2a worked example: one biopsy, one C and one AC locus (locus_id: (class, output file name)).
WORKED_BIOPSY = "B60"
WORKED_LOCI = {506: ("C", "fig1a_worked_locus.csv"), 647: ("AC", "s2a_worked_ac_locus.csv")}
#: AC worked locus: the plotted length window (odd lengths 21-33 bp).
WORKED_AC_PLOTTED_LENGTHS = range(21, 34, 2)
CLASS_ORDER = {"C": 0, "AC": 1}


# ==============================================================================
# Per-allele blood R
# ==============================================================================

def blood_r_histogram(eligibility: pd.DataFrame, repeat_class: str) -> tuple[np.ndarray, float]:
    """Bin blood R after both coverage checks and the genotype check, before the R cutoff."""
    covered = eligibility.pass_blood_cov & eligibility.pass_biopsy_cov & eligibility.pass_blood_llr
    r = eligibility.loc[covered & eligibility["class"].eq(repeat_class), "blood_r_frac"]
    if r.empty or not r.between(0, 1).all():
        raise ValueError(f"Missing or invalid blood R fractions for {repeat_class} loci")
    counts, _ = np.histogram(r, bins=R_BIN_EDGES)
    return counts, float(r.median())


def blood_r_per_allele(eligible_pairs: pd.DataFrame, genotype: pd.DataFrame, annotation: pd.DataFrame,
                       length_counts: pd.DataFrame, length_loss_factors: pd.DataFrame) -> pd.DataFrame:
    """Per germline allele: blood non-germline fraction R, split into R1 (within one unit) and R2 (farther).

    Loci below ``FIRST_AC_LOCUS`` use the mononucleotide length-loss factor (``mono_norm``); the remaining loci use
    the dinucleotide factor.

    Parameters
    ----------
    eligible_pairs : pd.DataFrame
        ``biopsy, locus_id, class`` of the eligible pairs (intermediate/paired_test_calls).
    genotype : pd.DataFrame
        base/blood_genotype (``is_hom``).
    annotation : pd.DataFrame
        base/biopsy_annotation (``molecular_group``).
    length_counts : pd.DataFrame
        base/length_counts.
    length_loss_factors : pd.DataFrame
        base/length_loss_factors.

    Returns
    -------
    pd.DataFrame
        intermediate/blood_r_per_allele, sorted by biopsy, locus and allele.
    """
    pairs = eligible_pairs[["biopsy", "locus_id", "class"]].merge(
        genotype[["biopsy", "locus_id", "is_hom"]], on=PAIR_KEY, validate="one_to_one") \
        .rename(columns={"class": "repeat_class"})
    molecular_group = annotation.set_index("biopsy").molecular_group
    blood_counts = length_counts[length_counts["sample"] == "blood"].sort_values(PAIR_KEY)
    blood_factors = length_loss_factors[length_loss_factors["sample"] == "blood"].set_index(["biopsy", "length_bp"])
    mononucleotide_factor, dinucleotide_factor = blood_factors.mono_norm, blood_factors.di_norm
    rows_of_pair = blood_counts.groupby(PAIR_KEY).indices
    all_lengths, all_counts, all_frequencies = (blood_counts[c].to_numpy()
                                                for c in ("length_bp", "n_molecules", "freq_weighted"))
    rows = []
    for pair in pairs.itertuples():
        row_index = rows_of_pair.get((pair.biopsy, pair.locus_id))
        if row_index is None:
            continue
        lengths, counts, frequencies = all_lengths[row_index], all_counts[row_index], all_frequencies[row_index]
        counts_by_length = {int(length): int(count) for length, count in zip(lengths, counts)}
        class_factor = mononucleotide_factor if pair.locus_id < FIRST_AC_LOCUS else dinucleotide_factor
        length_factor = {int(length): float(class_factor[(pair.biopsy, int(length))]) for length in lengths}
        by_frequency = np.argsort(-frequencies, kind="stable")
        top_lengths = [int(lengths[i]) for i in by_frequency[:2]]
        allele_a, allele_b = top_lengths[0], (top_lengths[1] if len(top_lengths) > 1 else None)
        factor_a, factor_b, factor_r = channel_visibility_factors(length_factor, counts_by_length, allele_a, allele_b)
        unit_bp = 1 if pair.locus_id < FIRST_AC_LOCUS else 2
        is_hom = bool(pair.is_hom)
        germline = [allele_a] if is_hom else ([allele_a, allele_b] if allele_b is not None else [allele_a])
        allele_factor = {allele_a: factor_a}
        if allele_b is not None:
            allele_factor[allele_b] = factor_b
        near = {allele: 0.0 for allele in germline}
        far = {allele: 0.0 for allele in germline}
        for length, count in counts_by_length.items():
            if length in germline:
                continue
            if is_hom and allele_b is not None and length == allele_b:
                (near if abs(length - allele_a) <= unit_bp else far)[allele_a] += count / allele_factor[allele_b]
                continue
            distance = {allele: abs(length - allele) for allele in germline}
            closest_distance = min(distance.values())
            closest = [allele for allele in germline if distance[allele] == closest_distance]
            for allele in closest:
                (near if closest_distance <= unit_bp else far)[allele] += count / factor_r / len(closest)
        for allele in germline:
            denominator = counts_by_length.get(allele, 0) / allele_factor[allele] + near[allele] + far[allele]
            if denominator <= 0:
                continue
            rows.append({"biopsy": pair.biopsy, "molecular_group": molecular_group[pair.biopsy],
                         "class": pair.repeat_class, "locus_id": pair.locus_id, "locus_number": pair.locus_id + 1,
                         "allele": "a1" if allele == allele_a else "a2", "is_hom": is_hom, "germline_bp": allele,
                         "germline_units": allele if unit_bp == 1 else allele // 2,
                         "R": (near[allele] + far[allele]) / denominator, "R1": near[allele] / denominator,
                         "R2": far[allele] / denominator})
    return pd.DataFrame(rows).sort_values(["biopsy", "locus_id", "allele"]).reset_index(drop=True)


def blood_r_by_length_summary(per_allele: pd.DataFrame) -> pd.DataFrame:
    """Quantiles of blood R, R1 and R2 per class and germline length, for all biopsies and per molecular group.

    Parameters
    ----------
    per_allele : pd.DataFrame
        Output of :func:`blood_r_per_allele` (full precision).

    Returns
    -------
    pd.DataFrame
        figures/s3_blood_r_by_length (groups ordered all, MSI-H, MSS).
    """
    def summarize(alleles: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
        summary_rows = []
        for key, group in alleles.groupby(keys):
            if len(group) < MIN_ALLELES_PER_LENGTH:
                continue
            row = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
            row.update(n_alleles=len(group), n_loci=group.locus_id.nunique(), n_biopsies=group.biopsy.nunique())
            for column in ("R", "R1", "R2"):
                quantiles = group[column].quantile([.05, .25, .5, .75, .95])
                prefix = column.lower()
                row.update({f"{prefix}_median": quantiles[.5], f"{prefix}_q25": quantiles[.25],
                            f"{prefix}_q75": quantiles[.75], f"{prefix}_p5": quantiles[.05],
                            f"{prefix}_p95": quantiles[.95], f"{prefix}_mean": group[column].mean()})
            summary_rows.append(row)
        return pd.DataFrame(summary_rows)

    all_biopsies = summarize(per_allele, ["class", "germline_units"])
    all_biopsies.insert(1, "group", "all")
    by_group = summarize(per_allele, ["class", "molecular_group", "germline_units"]) \
        .rename(columns={"molecular_group": "group"})
    table = pd.concat([all_biopsies, by_group], ignore_index=True)
    table["_group_order"] = table.group.map({"all": 0, "MSI-H": 1, "MSS": 2})
    table["_class_order"] = table["class"].map(CLASS_ORDER)
    return table.sort_values(["_group_order", "_class_order", "germline_units"]) \
        .drop(columns=["_group_order", "_class_order"]).reset_index(drop=True)


# ==============================================================================
# Worked loci and technical error
# ==============================================================================

def worked_locus_tables(length_counts: pd.DataFrame, channels: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Blood and biopsy length proportions at the Figure 1a (C) and S2a (AC) worked loci.

    Parameters
    ----------
    length_counts : pd.DataFrame
        base/length_counts.
    channels : pd.DataFrame
        base/abr_channels (germline alleles).

    Returns
    -------
    dict
        ``{output file name: table}`` for figures/fig1a_worked_locus.csv and figures/s2a_worked_ac_locus.csv.
    """
    tables = {}
    for locus_id, (repeat_class, file_name) in WORKED_LOCI.items():
        locus_channels = channels[(channels.biopsy == WORKED_BIOPSY) & (channels.locus_id == locus_id)]
        allele_a, allele_b = int(locus_channels.allele_a_bp.iloc[0]), int(locus_channels.allele_b_bp.iloc[0])
        locus_counts = length_counts[(length_counts.biopsy == WORKED_BIOPSY) & (length_counts.locus_id == locus_id)]
        observed_lengths = set(locus_counts.length_bp)
        plotted = set(range(min(observed_lengths), max(observed_lengths) + 1)) if repeat_class == "C" \
            else set(WORKED_AC_PLOTTED_LENGTHS)
        rows = []
        for sample in ("blood", "biopsy"):
            sample_counts = locus_counts[locus_counts["sample"] == sample].set_index("length_bp")
            weighted_total = sample_counts.n_weighted.sum()
            for length in sorted(observed_lengths | plotted):
                n_molecules = int(sample_counts.n_molecules.get(length, 0))
                n_weighted = float(sample_counts.n_weighted.get(length, 0.0))
                rows.append({"biopsy": WORKED_BIOPSY, "locus_id": locus_id, "locus_number": locus_id + 1,
                             "class": repeat_class, "sample": sample, "length_bp": length, "n_molecules": n_molecules,
                             "proportion": n_weighted / weighted_total,
                             "category": "A" if length == allele_a else "B" if length == allele_b else "R",
                             "allele_a_bp": allele_a, "allele_b_bp": allele_b, "plotted": length in plotted})
        tables[file_name] = pd.DataFrame(rows)
    return tables


def technical_error_table(technical_error: pd.DataFrame) -> pd.DataFrame:
    """Per-branch technical error by longest residual repeat run, with the retained LRRR range flagged.

    Parameters
    ----------
    technical_error : pd.DataFrame
        base/technical_error_by_lrrr.

    Returns
    -------
    pd.DataFrame
        figures/s1_technical_error.
    """
    table = technical_error.rename(columns={"n_pairs": "n_cross_pairs", "n_disagree": "n_disagree_pairs"})
    table["retained"] = table.lrrr <= TECHNICAL_ERROR_MAX_LRRR
    table = table[["class", "lrrr", "retained", "n_templates", "n_cross_pairs", "n_disagree_pairs", "pooled_rate",
                   "template_mean_rate", "branch_error"]]
    return table.sort_values(["class", "lrrr"], key=lambda s: s.map(CLASS_ORDER) if s.name == "class" else s) \
        .reset_index(drop=True)
