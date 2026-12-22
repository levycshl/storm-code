"""
Base tables of a run directory: biopsy annotation, length-loss factors, per-length counts, A/B/R channels, blood
genotype calls and the locus panel.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from storm.direct_test import informative_loci
from storm.io import CHANNELS_FILE, call_fon_blood_genotypes, count_files
from storm.paper_constants import (EPSILON_MASK_MAX_MINOR_SHARE, EPSILON_MASK_MAX_RESIDUAL_SHARE,
                                  FIRST_AC_LOCUS, GENOTYPE_LLR_THRESHOLD, HETEROZYGOUS_ALLELE_SHARE)
from storm.stats import effective_number


# ==============================================================================
# Constants
# ==============================================================================

IHC_STATUS_BY_MS_STATUS = {"msi_h": "dMMR", "mss": "pMMR"}
GENOTYPE_MAX_R = 0.5
#: |blood LLR| gate of the germline Hill diversity in base/locus_panel.csv.
HILL_DIVERSITY_LLR_NATS = 10.0
HILL_DIVERSITY_MIN_MOLECULES = 20


# ==============================================================================
# Biopsy annotation
# ==============================================================================

def biopsy_annotation(cohort_annotation: pd.DataFrame) -> pd.DataFrame:
    """Per-biopsy annotation: tissue, pathology, FIGO stage, IHC status and re-review, molecular group, POLE, MSH6.

    Parameters
    ----------
    cohort_annotation : pd.DataFrame
        data/cohort_annotation.tsv read as strings (one row per biopsy).

    Returns
    -------
    pd.DataFrame
        base/biopsy_annotation, sorted by biopsy.
    """
    flags = ["benign", "pole_variant", "msh6_loss"]
    required = [*flags, "ihc_status_initial", "rereview_outcome"]
    missing = set(required) - set(cohort_annotation.columns)
    if missing:
        raise ValueError(f"Missing study annotation columns: {sorted(missing)}")
    for flag in flags:
        if not cohort_annotation[flag].isin(["True", "False"]).all():
            raise ValueError(f"{flag} must contain True or False")

    rows = []
    for record in cohort_annotation.fillna("").sort_values("biopsy").itertuples(index=False):
        biopsy = record.biopsy
        ihc_status = IHC_STATUS_BY_MS_STATUS.get(str(record.ms_status).strip(), "ND")
        rows.append({"biopsy": biopsy, "tissue_type": record.tumor_location, "pathology": record.pathology,
                     "benign": record.benign == "True",
                     "figo_stage": record.figo_stage,
                     "ihc_status": ihc_status,
                     "ihc_loss": record.loss,
                     "ihc_status_initial": record.ihc_status_initial,
                     "rereviewed": bool(record.rereview_outcome),
                     "rereview_outcome": record.rereview_outcome, "molecular_group": record.group,
                     "pole_variant": record.pole_variant == "True", "msh6_loss": record.msh6_loss == "True"})
    return pd.DataFrame(rows)


# ==============================================================================
# Length-loss factors and per-length counts
# ==============================================================================

def length_loss_factors(adjustments: pd.DataFrame) -> pd.DataFrame:
    """Per-sample length-loss normalization factors (mononucleotide and dinucleotide) in the base/length_loss_factors schema.

    Parameters
    ----------
    adjustments : pd.DataFrame
        The dataset's length_loss_factors.tsv table.

    Returns
    -------
    pd.DataFrame
        base/length_loss_factors.
    """
    factors = pd.DataFrame({"biopsy": adjustments.patient_id,
                            "sample": adjustments.sample_type.map({"blood": "blood", "tumor": "biopsy"}),
                            "length_bp": adjustments.MSL, "mono_norm": adjustments.mono_norm,
                            "di_norm": adjustments.di_norm})
    return factors.sort_values(["biopsy", "sample", "length_bp"]).reset_index(drop=True)


def _parse_length_cell(cell: str) -> list[tuple[str, str]]:
    """``"len,count;len,count"`` cell of the dataset count tables as (length, value) string pairs."""
    if cell in ("", "None"):
        return []
    return [tuple(entry.split(",")) for entry in cell.split(";")]


def read_length_counts(data_dir: Path, adjustments: pd.DataFrame) -> pd.DataFrame:
    """Unpack the per-length count and corrected-frequency tables of the dataset into one long table.

    Parameters
    ----------
    data_dir : Path
        Directory with the dataset count tables.
    adjustments : pd.DataFrame
        The dataset's length_loss_factors.tsv table (the length-loss factors).

    Returns
    -------
    pd.DataFrame
        base/length_counts.
    """
    factors_by_sample = {}
    for (biopsy, sample_type), sample_factors in adjustments.groupby(["patient_id", "sample_type"]):
        sample_factors = sample_factors.sort_values("MSL")
        factors_by_sample[(biopsy, sample_type)] = (sample_factors.mono_norm.to_numpy(),
                                                    sample_factors.di_norm.to_numpy())
    rows = []
    files = count_files()
    with open(data_dir / files.counts) as counts_file, \
            open(data_dir / files.corrected) as corrected_file:
        counts_header = counts_file.readline().rstrip("\n").split("\t")
        corrected_file.readline()
        libraries = [column.rsplit("_", 1) for column in counts_header[1:]]
        for counts_line, corrected_line in zip(counts_file, corrected_file):
            counts_cells = counts_line.rstrip("\n").split("\t")
            corrected_cells = corrected_line.rstrip("\n").split("\t")
            locus_id = int(counts_cells[0])
            for column, (biopsy, sample_type) in enumerate(libraries):
                raw = _parse_length_cell(counts_cells[column + 1])
                if not raw:
                    continue
                lengths = np.array([int(length) for length, _ in raw])
                counts = np.array([int(count) for _, count in raw])
                mononucleotide, dinucleotide = factors_by_sample[(biopsy, sample_type)]
                normalization = (mononucleotide if locus_id < FIRST_AC_LOCUS else dinucleotide)[lengths]
                weights = np.divide(1.0, normalization, out=np.zeros_like(normalization), where=normalization != 0)
                corrected_frequency = [float(value) for _, value in _parse_length_cell(corrected_cells[column + 1])]
                for source_order, (length, count, weight, frequency) in enumerate(
                        zip(lengths, counts, weights, corrected_frequency)):
                    rows.append((biopsy, "blood" if sample_type == "blood" else "biopsy", locus_id, int(length),
                                 int(count), float(weight), float(frequency) * counts.sum(), float(frequency),
                                 source_order))
    table = pd.DataFrame(rows, columns=["biopsy", "sample", "locus_id", "length_bp", "n_molecules", "loss_factor",
                                        "n_weighted", "freq_weighted", "source_order"])
    table = table.sort_values(["biopsy", "sample", "locus_id", "length_bp"]).reset_index(drop=True)
    return table[["biopsy", "sample", "locus_id", "length_bp", "n_molecules", "n_weighted", "loss_factor",
                  "freq_weighted", "source_order"]]


# ==============================================================================
# A/B/R channels
# ==============================================================================

def channel_visibility_factors(length_factor: dict, counts_by_length: dict, allele_a: int | None = None,
                               allele_b: int | None = None) -> tuple[float, float, float]:
    """Length-visibility factors (fvec) of allele A, allele B and the residual channel.

    The residual factor is the count-weighted mean over the non-allele lengths; a missing or zero B or R factor is
    replaced by the mean of the other two.

    Parameters
    ----------
    length_factor : dict
        Visibility factor per length (bp).
    counts_by_length : dict
        Molecules per observed length (bp).
    allele_a, allele_b : int or None
        Germline allele lengths (bp).

    Returns
    -------
    (float, float, float)
        Factors of the A, B and R channels (NaN where undefined).
    """
    nan = np.nan
    factor_a = length_factor.get(allele_a, nan)
    factor_b = length_factor.get(allele_b, nan)
    residual_lengths = [length for length in counts_by_length if length != allele_a and length != allele_b]
    if residual_lengths:
        factor_r = np.average(np.array([length_factor.get(length, nan) for length in residual_lengths], float),
                              weights=np.array([counts_by_length[length] for length in residual_lengths], float))
    else:
        factor_r = np.nanmean([factor_a, factor_b]) if not (np.isnan(factor_a) and np.isnan(factor_b)) else nan
    if factor_b == 0 or np.isnan(factor_b):
        factor_b = np.nanmean([factor_a, factor_r]) if not (np.isnan(factor_a) and np.isnan(factor_r)) else nan
    if factor_r == 0 or np.isnan(factor_r):
        factor_r = np.nanmean([factor_a, factor_b]) if not (np.isnan(factor_a) and np.isnan(factor_b)) else nan
    return factor_a, factor_b, factor_r


def _expected_counts_long(path: Path, name: str) -> pd.Series:
    """Wide GC-corrected expected-count table (patient x locus) as a Series indexed by (biopsy, locus_id)."""
    wide = pd.read_csv(path).set_index("patient")
    long = wide.stack()
    long.index = pd.MultiIndex.from_arrays([long.index.get_level_values(0),
                                            long.index.get_level_values(1).astype(int)],
                                           names=["biopsy", "locus_id"])
    return long.rename(name)


def channels_from_fon_table(inputs_dir: Path) -> pd.DataFrame:
    """The FON table of scripts/1_prepare_inputs.py in the base/abr_channels schema, with the GC-corrected expected
    totals.

    Parameters
    ----------
    inputs_dir : Path
        Directory with blood_tumor_channels.csv and expected_counts_gc_corrected_{blood,tumor}.csv.

    Returns
    -------
    pd.DataFrame
        One row per biopsy x locus in the base/abr_channels schema.
    """
    fon = pd.read_csv(inputs_dir / CHANNELS_FILE)
    channels = pd.DataFrame({"biopsy": fon.patient, "locus_id": fon.locus})
    channels["class"] = np.where(channels.locus_id < FIRST_AC_LOCUS, "C", "AC")
    channels["allele_a_bp"] = fon.a1.astype("Int64")
    channels["allele_b_bp"] = fon.a2.astype("Int64")
    sample_names = (("blood", "blood"), ("biopsy", "tumor"))
    channel_names = (("A", "a1"), ("B", "a2"), ("R", "r"))
    for sample, fon_sample in sample_names:
        for channel, fon_channel in channel_names:
            channels[f"{sample}_{channel}"] = fon[f"{fon_sample}_obs_{fon_channel}"].to_numpy(float) \
                / fon[f"fvec_{fon_sample}_{fon_channel}"].to_numpy(float)
    for sample, fon_sample in sample_names:
        for channel, fon_channel in channel_names:
            channels[f"{sample}_obs_{channel}"] = fon[f"{fon_sample}_obs_{fon_channel}"].to_numpy()
    for sample, fon_sample in sample_names:
        for channel, fon_channel in channel_names:
            channels[f"fvec_{sample}_{channel}"] = fon[f"fvec_{fon_sample}_{fon_channel}"].to_numpy()
    channels["blood_neff"] = fon.blood_neff.to_numpy()
    channels["biopsy_neff"] = fon.tumor_neff.to_numpy()
    expected_blood = _expected_counts_long(inputs_dir / "expected_counts_gc_corrected_blood.csv", "expected_blood")
    expected_biopsy = _expected_counts_long(inputs_dir / "expected_counts_gc_corrected_tumor.csv", "expected_biopsy")
    channels = channels.join(expected_blood, on=["biopsy", "locus_id"]).join(expected_biopsy, on=["biopsy", "locus_id"])
    channels = channels.sort_values(["biopsy", "locus_id"]).reset_index(drop=True)
    return channels


# ==============================================================================
# Blood genotype
# ==============================================================================

def blood_genotype_calls(channels: pd.DataFrame, max_r: float = GENOTYPE_MAX_R,
                         het_allele_share: float = HETEROZYGOUS_ALLELE_SHARE) -> tuple[pd.DataFrame, float, int]:
    """HET / HOM blood genotype calls by binomial LLR against a pooled epsilon.

    Parameters
    ----------
    channels : pd.DataFrame
        base/abr_channels.
    max_r : float
        Calls require the non-germline share below this value.
    het_allele_share : float
        Binomial allele share under the heterozygous hypothesis.

    Returns
    -------
    (pd.DataFrame, float, int)
        base/blood_genotype, the pooled genotyping epsilon, and the number of sample-locus pairs it was fit on.
    """
    fon = pd.DataFrame({
        "blood_obs_a1": channels.blood_obs_A, "blood_obs_a2": channels.blood_obs_B,
        "blood_obs_r": channels.blood_obs_R, "fvec_blood_a1": channels.fvec_blood_A,
        "fvec_blood_a2": channels.fvec_blood_B, "fvec_blood_r": channels.fvec_blood_R})
    genotype, epsilon_stats = call_fon_blood_genotypes(
        fon, max_r=max_r, p_het=het_allele_share, llr_threshold=GENOTYPE_LLR_THRESHOLD,
        eps_max_r_hom=EPSILON_MASK_MAX_RESIDUAL_SHARE, eps_maf_max=EPSILON_MASK_MAX_MINOR_SHARE)
    is_hom = genotype.call.eq("HOM") | (genotype.call.eq("UNKNOWN") & genotype.llr.lt(0))
    calls = pd.DataFrame({
        "biopsy": channels.biopsy.values, "locus_id": channels.locus_id.values, "call": genotype.call,
        "llr": genotype.llr,
        "is_hom": is_hom,
        "blood_total": channels[["blood_obs_A", "blood_obs_B", "blood_obs_R"]].sum(axis=1).astype(int).values,
        "biopsy_total": channels[["biopsy_obs_A", "biopsy_obs_B", "biopsy_obs_R"]].sum(axis=1).astype(int).values,
        "call_detail": genotype.call_detail, "blood_A_scaled": genotype.A1, "blood_B_scaled": genotype.A2,
        "blood_R_scaled": genotype.R, "maf": genotype.maf, "r_frac": genotype.r_frac,
        "r_frac_hom": genotype.r_frac_hom})
    return calls, float(epsilon_stats["eps_mean"]), int(epsilon_stats["n_sites"])


# ==============================================================================
# Locus panel
# ==============================================================================

def germline_hill_diversity(channels: pd.DataFrame, genotype: pd.DataFrame,
                            llr_gate: float = HILL_DIVERSITY_LLR_NATS) -> pd.Series:
    """Hill diversity (exp Shannon entropy) of the germline alleles per locus.

    Alleles (a, a at homozygous, a, b at heterozygous loci) over pairs with >= 20 blood and biopsy molecules and
    |blood LLR| >= ``llr_gate``, rounded to 4 decimals.

    Parameters
    ----------
    channels : pd.DataFrame
        base/abr_channels.
    genotype : pd.DataFrame
        base/blood_genotype.
    llr_gate : float
        Inclusive |blood LLR| gate.

    Returns
    -------
    pd.Series
        Hill diversity indexed by locus_id.
    """
    pairs = channels[["biopsy", "locus_id", "allele_a_bp", "allele_b_bp"]].merge(
        genotype[["biopsy", "locus_id", "llr", "is_hom", "blood_total", "biopsy_total"]],
        on=["biopsy", "locus_id"], validate="1:1")
    pairs = pairs[(pairs.blood_total >= HILL_DIVERSITY_MIN_MOLECULES) & (pairs.biopsy_total >= HILL_DIVERSITY_MIN_MOLECULES)
                  & (pairs.llr.abs() >= llr_gate)]
    second_allele = np.where(pairs.is_hom.astype(bool), pairs.allele_a_bp.astype(float), pairs.allele_b_bp.astype(float))
    alleles = pd.DataFrame({"locus_id": np.r_[pairs.locus_id, pairs.locus_id],
                            "L": np.r_[pairs.allele_a_bp.astype(float), second_allele]}).dropna()
    return alleles.groupby("locus_id").L.apply(lambda lengths: effective_number(lengths.value_counts())) \
        .round(4)


def locus_panel_table(panel_list: pd.DataFrame, calls: pd.DataFrame, hill_diversity: pd.Series) -> pd.DataFrame:
    """The locus panel with computed fixed set, observed / shifted biopsy counts and germline Hill diversity.

    Parameters
    ----------
    panel_list : pd.DataFrame
        data/locus_panel.tsv (index 0..1259).
    calls : pd.DataFrame
        Paired test calls (:func:`storm.direct_test.paired_test_calls`).
    hill_diversity : pd.Series
        Hill diversity indexed by locus_id.

    Returns
    -------
    pd.DataFrame
        base/locus_panel.
    """
    panel = pd.DataFrame({"locus_id": panel_list.index})
    panel["locus_number"] = panel.locus_id + 1
    panel["class"] = panel_list.type.values
    panel["unit_bp"] = [1 if repeat_class == "C" else 2 for repeat_class in panel["class"]]
    panel["chrom"] = panel_list.chr.values
    panel["start"] = panel_list.start_38.values
    panel["end"] = panel_list.stop_38.values
    panel["ref_length_bp"] = panel_list.ref_length.values
    panel["ref_length_units"] = panel.ref_length_bp / panel.unit_bp
    panel["hill_diversity"] = panel.locus_id.map(hill_diversity)
    panel["in_fixed_set"] = informative_loci(calls).reindex(panel.locus_id).values
    panel["strand"] = panel_list.strand.values
    panel["exon_status"] = panel_list.exon_status.values
    panel["site_id"] = panel_list["site.id"].values
    panel["observed_biopsies"] = calls.groupby("locus_id").size().reindex(panel.locus_id, fill_value=0).values
    panel["shifted_biopsies"] = calls.groupby("locus_id").shifted_R.sum() \
        .reindex(panel.locus_id, fill_value=0).astype(int).values
    return panel
