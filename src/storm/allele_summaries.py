"""Summarize per-allele length changes at joint-called pairs."""

from __future__ import annotations

import numpy as np
import pandas as pd

from storm.paper_constants import MIN_ALLELES_PER_LENGTH, RIGHT_BLOCK_MIN_ALLELES


# ==============================================================================
# Constants
# ==============================================================================

PAIR_KEY = ["biopsy", "locus_id"]
SHIFT_CATEGORIES = ["-3+", "-2", "-1", "+1", "+2", "+3+"]
SHIFT_CATEGORY_COLUMNS = {"-3+": "share_minus3plus", "-2": "share_minus2", "-1": "share_minus1", "+1": "share_plus1",
                          "+2": "share_plus2", "+3+": "share_plus3plus"}
LOCI_CHANGED_COLUMNS = ["loci_0_frac", "loci_1_frac", "loci_2_frac"]
NORMAL_Z_95 = 1.96   # two-sided 95% normal quantile (Wilson and mean-shift intervals)
ALLELE_RECORD_COLUMNS = ["biopsy", "locus_id", "locus_number", "class", "from_len_bp", "to_len_bp", "delta_units",
                         "category", "joint_state", "ambiguous_assignment", "dropped_single_copy_or_loh",
                         "molecular_group", "length_bin_units"]
SUMMARY_COLUMNS = ["class", "molecular_group", "column", "median", "q25", "q75", "n_biopsies", "pooled",
                   "n_biopsies_right_block", "n_changed_alleles_pooled"]


# ==============================================================================
# Allele records
# ==============================================================================

def shift_category(delta_units: float) -> str:
    """Length change in repeat units as a category: unchanged, -3+, -2, -1, +1, +2, +3+."""
    if pd.isna(delta_units) or delta_units == 0:
        return "unchanged"
    if delta_units <= -2.5:
        return "-3+"
    if delta_units <= -1.5:
        return "-2"
    if delta_units < 0:
        return "-1"
    if delta_units >= 2.5:
        return "+3+"
    if delta_units >= 1.5:
        return "+2"
    return "+1"


def assign_ambiguous_targets(pair: pd.Series) -> tuple[float, float]:
    """Target lengths for the two germline alleles of an ambiguous pair, by the closest total length change.

    Parameters
    ----------
    pair : pd.Series
        Model row with ``from_1_bp``, ``from_2_bp``, ``r_t1_bp`` and ``r_t2_bp``.

    Returns
    -------
    (float, float)
        Target length of allele 1 and allele 2 (NaN where unassigned).
    """
    from_1, from_2 = pair["from_1_bp"], pair["from_2_bp"]
    target_1, target_2 = pair["r_t1_bp"], pair["r_t2_bp"]
    if pd.isna(target_1):
        return np.nan, np.nan
    if pd.isna(target_2):
        return (target_1, np.nan) if abs(target_1 - from_1) <= abs(target_1 - from_2) else (np.nan, target_1)
    if abs(target_1 - from_1) + abs(target_2 - from_2) <= abs(target_2 - from_1) + abs(target_1 - from_2):
        return target_1, target_2
    return target_2, target_1


def allele_records(joint: pd.DataFrame, model: pd.DataFrame, annotation: pd.DataFrame) -> pd.DataFrame:
    """Two allele records (from length, to length, change category) per joint-called pair.

    Parameters
    ----------
    joint : pd.DataFrame
        intermediate/joint_pair_calls.
    model : pd.DataFrame
        intermediate/locus_model_fit.
    annotation : pd.DataFrame
        base/biopsy_annotation.

    Returns
    -------
    pd.DataFrame
        intermediate/allele_records.
    """
    joint = joint[PAIR_KEY + ["joint_state", "joint_shift_count"]]
    joint_called = joint[joint.joint_state.isin(["joint_shift", "joint_no_shift"])]
    pairs = model.merge(joint_called, on=PAIR_KEY, validate="one_to_one")
    assert len(pairs) == len(joint_called)
    molecular_group = annotation.set_index("biopsy").molecular_group
    ambiguous = pairs.ambiguous.fillna(False).astype(bool)
    ambiguous_with_copies = ambiguous & (pd.to_numeric(pairs.state_R, errors="coerce").fillna(0) > 0)
    records = []
    for allele in (1, 2):
        resolved = pairs.loc[~ambiguous, PAIR_KEY + ["class", f"from_{allele}_bp", f"to_{allele}_bp"]].copy()
        resolved.columns = PAIR_KEY + ["class", "from_len_bp", "to_len_bp"]
        resolved["delta_units"] = resolved.to_len_bp - resolved.from_len_bp
        records.append(resolved)
    ambiguous_without_copies = pairs[ambiguous & ~ambiguous_with_copies]
    for allele in (1, 2):
        unresolved = ambiguous_without_copies[PAIR_KEY + ["class"]].copy()
        unresolved["from_len_bp"] = ambiguous_without_copies[f"from_{allele}_bp"].values
        unresolved["to_len_bp"] = np.nan
        unresolved["delta_units"] = np.nan
        records.append(unresolved)
    assigned = pairs[ambiguous_with_copies].copy().reset_index(drop=True)
    if len(assigned):
        targets = assigned.apply(assign_ambiguous_targets, axis=1, result_type="expand")
        assigned["imp_1"], assigned["imp_2"] = targets[0], targets[1]
        for allele in (1, 2):
            imputed = assigned[PAIR_KEY + ["class"]].copy()
            imputed["from_len_bp"] = assigned[f"from_{allele}_bp"].values
            imputed["to_len_bp"] = assigned[f"imp_{allele}"].values
            imputed["delta_units"] = imputed.to_len_bp - imputed.from_len_bp
            records.append(imputed)
    records = pd.concat(records, ignore_index=True)
    is_dinucleotide = records["class"].eq("AC")
    records.loc[is_dinucleotide, "delta_units"] = records.loc[is_dinucleotide, "delta_units"] / 2.0
    records["category"] = records.delta_units.apply(shift_category)
    assert len(records) == 2 * len(pairs)
    ambiguous_pairs = set(zip(*[pairs.loc[ambiguous_with_copies, column] for column in PAIR_KEY]))
    changed_per_pair = records.assign(changed=records.category.ne("unchanged")).groupby(PAIR_KEY).changed.sum() \
        .rename("n_changed").reset_index().merge(joint_called, on=PAIR_KEY)
    both_changed_single_shift = changed_per_pair[(changed_per_pair.n_changed == 2)
                                                 & (changed_per_pair.joint_shift_count == 1)]
    dropped_pairs = set(pair for pair in zip(both_changed_single_shift.biopsy, both_changed_single_shift.locus_id)
                        if pair not in ambiguous_pairs)
    records = records.merge(joint_called[PAIR_KEY + ["joint_state"]], on=PAIR_KEY, how="left")
    records["ambiguous_assignment"] = [pair in ambiguous_pairs for pair in zip(records.biopsy, records.locus_id)]
    records["dropped_single_copy_or_loh"] = [pair in dropped_pairs for pair in zip(records.biopsy, records.locus_id)]
    records["molecular_group"] = records.biopsy.map(molecular_group)
    records["locus_number"] = records.locus_id + 1
    bin_length = np.where(records["class"].eq("AC"),
                          np.where(records.from_len_bp % 2 == 0, records.from_len_bp, records.from_len_bp - 1),
                          records.from_len_bp)
    records["length_bin_units"] = np.where(records["class"].eq("AC"), (bin_length + 1) / 2, bin_length)
    return records[ALLELE_RECORD_COLUMNS].sort_values(["biopsy", "locus_id", "from_len_bp", "to_len_bp"],
                                                      kind="stable").reset_index(drop=True)


# ==============================================================================
# Figure 3a: per-biopsy counts and the summary table
# ==============================================================================

def _kept_records(records: pd.DataFrame) -> pd.DataFrame:
    return records[~records.dropped_single_copy_or_loh.astype(bool)]


def biopsy_allele_counts(records: pd.DataFrame) -> pd.DataFrame:
    """Per biopsy and class: loci by number of changed alleles and the shares of each change category.

    Parameters
    ----------
    records : pd.DataFrame
        intermediate/allele_records.

    Returns
    -------
    pd.DataFrame
        intermediate/biopsy_allele_counts.
    """
    kept = _kept_records(records).copy()
    kept["changed"] = kept.category.ne("unchanged")
    rows = []
    for (biopsy, repeat_class), biopsy_records in kept.groupby(["biopsy", "class"]):
        changed_per_locus = biopsy_records.groupby("locus_id").changed.sum()
        changed_records = biopsy_records[biopsy_records.changed]
        row = {"biopsy": biopsy, "class": repeat_class, "molecular_group": biopsy_records.molecular_group.iloc[0],
               "n_loci": len(changed_per_locus), "n_alleles": len(biopsy_records),
               "n_changed_alleles": int(biopsy_records.changed.sum()), "loci_0_frac": (changed_per_locus == 0).mean(),
               "loci_1_frac": (changed_per_locus == 1).mean(), "loci_2_frac": (changed_per_locus == 2).mean()}
        for category in SHIFT_CATEGORIES:
            row[SHIFT_CATEGORY_COLUMNS[category]] = (changed_records.category == category).mean() \
                if len(changed_records) else np.nan
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["class", "biopsy"], ascending=[False, True]).reset_index(drop=True)


def allele_change_summary(counts: pd.DataFrame, records: pd.DataFrame) -> pd.DataFrame:
    """Figure 3a table: median and IQR of the per-biopsy shares per class and group.

    Change-category shares use the right block (biopsies with at least 50 changed alleles); a group without such
    biopsies is summarized by its pooled changed alleles.

    Parameters
    ----------
    counts : pd.DataFrame
        intermediate/biopsy_allele_counts.
    records : pd.DataFrame
        intermediate/allele_records.

    Returns
    -------
    pd.DataFrame
        figures/fig3a_summary.
    """
    category_of_column = {column: category for category, column in SHIFT_CATEGORY_COLUMNS.items()}
    kept = _kept_records(records)
    rows = []
    for repeat_class in ["C", "AC"]:
        for group in ["MSI-H", "MSS"]:
            group_counts = counts[(counts["class"] == repeat_class) & (counts.molecular_group == group)]
            right_block = group_counts[group_counts.n_changed_alleles >= RIGHT_BLOCK_MIN_ALLELES]
            pooled = len(right_block) == 0
            base = {"class": repeat_class, "molecular_group": group, "n_biopsies": len(group_counts)}
            for column in LOCI_CHANGED_COLUMNS:
                median, q25, q75 = np.percentile(group_counts[column], [50, 25, 75])
                n_pooled_changed = None if not pooled else int(
                    ((kept["class"] == repeat_class) & (kept.molecular_group == group)
                     & kept.category.ne("unchanged")).sum())
                rows.append({**base, "column": column, "median": median, "q25": q25, "q75": q75, "pooled": False,
                             "n_biopsies_right_block": 0 if pooled else len(right_block),
                             "n_changed_alleles_pooled": n_pooled_changed})
            changed = kept[(kept["class"] == repeat_class) & (kept.molecular_group == group)
                           & kept.category.ne("unchanged")]
            for column in SHIFT_CATEGORY_COLUMNS.values():
                if pooled:
                    median, q25, q75 = (changed.category == category_of_column[column]).mean(), None, None
                else:
                    median, q25, q75 = np.percentile(right_block[column], [50, 25, 75])
                rows.append({**base, "column": column, "median": median, "q25": q25, "q75": q75, "pooled": pooled,
                             "n_biopsies_right_block": 0 if pooled else len(right_block),
                             "n_changed_alleles_pooled": len(changed) if pooled else None})
    return pd.DataFrame(rows)[SUMMARY_COLUMNS]


# ==============================================================================
# Figure 3b, 3c: change rate and mean shift by germline length
# ==============================================================================

def wilson_interval(successes: pd.Series, trials: pd.Series,
                    z: float = NORMAL_Z_95) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Proportion and its Wilson score interval (clipped to contain the proportion and stay >= 0).

    Parameters
    ----------
    successes, trials : pd.Series
        Counts per row.
    z : float
        Normal quantile of the interval.

    Returns
    -------
    (pd.Series, pd.Series, pd.Series)
        Proportion, lower bound, upper bound.
    """
    proportion = successes / trials
    denominator = 1 + z * z / trials
    center = (proportion + z * z / (2 * trials)) / denominator
    half_width = z * np.sqrt(proportion * (1 - proportion) / trials + z * z / (4 * trials * trials)) / denominator
    return proportion, np.maximum(np.minimum(center - half_width, proportion), 0), np.maximum(center + half_width,
                                                                                            proportion)


def _plotted_length_range(repeat_class: pd.Series, length_units: pd.Series) -> pd.Series:
    """Plotted germline length window: C 8-21 units, AC 7.5-28.5 units."""
    return (repeat_class.eq("C") & length_units.between(8, 21)) | (repeat_class.eq("AC") & length_units.between(7.5, 28.5))


def change_rate_and_mean_shift_by_length(records: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Share of germline alleles changed and mean absolute shift of changed alleles per class, group and length.

    Parameters
    ----------
    records : pd.DataFrame
        intermediate/allele_records.

    Returns
    -------
    (pd.DataFrame, pd.DataFrame)
        figures/fig3b_change_rate_by_length and figures/fig3c_mean_shift_by_length.
    """
    group_keys = ["class", "molecular_group", "length_units"]
    kept = _kept_records(records).copy()
    kept["changed"] = kept.category.ne("unchanged")
    kept["length_units"] = kept.length_bin_units
    change_rate = kept.groupby(group_keys).agg(n_alleles=("changed", "size"), n_changed=("changed", "sum")).reset_index()
    change_rate["rate"], change_rate["ci_lo"], change_rate["ci_hi"] = wilson_interval(change_rate.n_changed,
                                                                                     change_rate.n_alleles)
    change_rate["plotted"] = (change_rate.n_alleles >= MIN_ALLELES_PER_LENGTH) \
        & _plotted_length_range(change_rate["class"], change_rate.length_units)
    changed = kept[kept.changed].copy()
    changed["abs_u"] = changed.delta_units.abs()
    mean_shift = changed.groupby(group_keys).agg(n_changed=("abs_u", "size"), mean_abs_shift_units=("abs_u", "mean"),
                                                 sd_units=("abs_u", "std")).reset_index()
    mean_shift["se_units"] = mean_shift.sd_units / np.sqrt(mean_shift.n_changed)
    mean_shift["ci_lo"] = mean_shift.mean_abs_shift_units - NORMAL_Z_95 * mean_shift.se_units
    mean_shift["ci_hi"] = mean_shift.mean_abs_shift_units + NORMAL_Z_95 * mean_shift.se_units
    mean_shift["plotted"] = (mean_shift.n_changed >= MIN_ALLELES_PER_LENGTH) \
        & _plotted_length_range(mean_shift["class"], mean_shift.length_units)

    def class_then_group_order(table: pd.DataFrame) -> pd.DataFrame:
        return table.sort_values(group_keys, ascending=[False, True, True]).reset_index(drop=True)

    return class_then_group_order(change_rate), class_then_group_order(mean_shift)


# ==============================================================================
# Figure 3d: R to R2 retention
# ==============================================================================

def r_to_r2_retention(shift_rates: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-biopsy fixed-set shift rates under R and R2, and the median R2/R retention per class and group.

    Parameters
    ----------
    shift_rates : pd.DataFrame
        intermediate/biopsy_shift_rates.

    Returns
    -------
    (pd.DataFrame, pd.DataFrame)
        figures/fig3d_r_vs_r2 and figures/text_2_3_r2_retention.
    """
    per_biopsy = pd.DataFrame({
        "biopsy": shift_rates.biopsy, "class": shift_rates["class"], "molecular_group": shift_rates.molecular_group,
        "n_loci_fixed": shift_rates.n_fixed, "n_shifted_R": shift_rates.n_shifted_R_fixed,
        "n_shifted_R2": shift_rates.n_shifted_R2_fixed, "rate_R": shift_rates.n_shifted_R_fixed / shift_rates.n_fixed,
        "rate_R2": shift_rates.n_shifted_R2_fixed / shift_rates.n_fixed})
    per_biopsy["retention"] = np.where(per_biopsy.rate_R > 0,
                                       per_biopsy.rate_R2 / per_biopsy.rate_R.where(per_biopsy.rate_R > 0), np.nan)
    per_biopsy["zero_R"] = per_biopsy.rate_R.eq(0)
    per_biopsy["zero_R2"] = per_biopsy.rate_R2.eq(0)
    per_biopsy = per_biopsy.sort_values(["class", "biopsy"], ascending=[False, True]).reset_index(drop=True)
    rows = []
    for repeat_class in ["C", "AC"]:
        for group in ["MSI-H", "MSS"]:
            group_rows = per_biopsy[(per_biopsy["class"] == repeat_class) & (per_biopsy.molecular_group == group)]
            retention = group_rows.retention.dropna()
            q25, median, q75 = np.percentile(retention, [25, 50, 75])
            rows.append({"class": repeat_class, "molecular_group": group, "n_biopsies": len(group_rows),
                         "n_rate_R_positive": len(retention), "median_retention": median, "q25": q25, "q75": q75,
                         "min": retention.min(), "max": retention.max()})
    return per_biopsy, pd.DataFrame(rows)
