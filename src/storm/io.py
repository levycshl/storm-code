"""Load STORM input tables and compute blood genotype calls."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.stats import binom, beta as beta_dist


PANEL_FILE = "locus_panel.tsv"
CHANNELS_FILE = "blood_tumor_channels.csv"


class CountFiles(NamedTuple):
    counts: str = "molecule_counts.tsv"
    corrected: str = "corrected_fractions.tsv"
    factors: str = "length_loss_factors.tsv"


def count_files(dataset: str = "") -> CountFiles:
    """Use the supplied names by default and retain explicit --dataset prefixes."""
    if not dataset:
        return CountFiles()
    return CountFiles(f"{dataset}_counts.tsv", f"{dataset}_corrected.tsv",
                      f"{dataset}_ms_length_count_adjustments_per_sample.tsv")


def double_split(x, dtype=int):
    """
    Parse a semicolon-separated string of comma-separated pairs.

    Parameters
    ----------
    x : str
        Input string (e.g. "15,2;16,3").
    dtype : callable
        Type to cast the second element.

    Returns
    -------
    list[list]
        A list of [key, value] pairs.
    """
    return [[int(a), dtype(b)] for a, b in (pair.split(",") for pair in x.split(";"))]


def load_counters(filename, dtype=int):
    """
    Load per-sample microsatellite length histograms from a tab-separated file.

    Parameters
    ----------
    filename : str
        Path to the input file.
    dtype : callable
        Function to convert string entries (default: int).

    Returns
    -------
    tuple
        (sample_names, sample_counters) where sample_counters is a list
        of lists of Counter objects.
    """
    with open(filename, 'r') as infile:
        headings = infile.readline().strip("\n").split("\t")
        sample_names = headings[1:]
        sample_counters = [list() for _ in range(len(sample_names))]

        for line in infile:
            entry = line.strip("\n").split("\t")
            for ind, data_string in enumerate(entry[1:]):
                if data_string in ("None", ""):
                    scounter = Counter()
                else:
                    scounter = Counter(dict(double_split(data_string, dtype)))
                sample_counters[ind].append(scounter)
    return sample_names, sample_counters


def load_msl_adjustments(dataset: str, data_dir: Path) -> pd.DataFrame:
    """
    Load microsatellite length count adjustments per sample.

    Parameters
    ----------
    dataset : str
        Optional prefix for the original count table names.
    data_dir : Path
        Directory containing the data files.

    Returns
    -------
    pd.DataFrame
        Indexed by (patient, sample_type, MSL) with adjustment factor columns; patients are ordered as in the
        file.
    """
    adjustments_file = data_dir / count_files(dataset).factors
    df = pd.read_csv(adjustments_file, sep="\t")

    df.rename(columns={'patient_id': 'patient'}, inplace=True)
    df['patient'] = pd.Categorical(df['patient'], categories=pd.unique(df['patient']))
    df['sample_type'] = df['sample_type'].astype('category')

    df_indexed = df.set_index(['patient', 'sample_type', 'MSL']).sort_index()

    return df_indexed


def load_project_data(dataset: str, data_dir: Path) -> dict:
    """
    Load sample, panel and cohort annotation data from the project data directory.

    Parameters
    ----------
    dataset : str
        Optional prefix for the original count table names.
    data_dir : Path
        Directory containing the data files.

    Returns
    -------
    dict
        Keys: sample_names, sample_counters, corrected_counters,
        patient_names, panel_info and patient_data.
    """
    files = count_files(dataset)
    counts_file       = data_dir / files.counts
    corrected_file    = data_dir / files.corrected
    panel_file        = data_dir / PANEL_FILE
    patient_data_file = data_dir / "cohort_annotation.tsv"

    sample_names, sample_counters = load_counters(counts_file)
    corrected_names, corrected_counters = load_counters(corrected_file, dtype=float)
    if corrected_names != sample_names:
        raise ValueError("Counts and corrected fractions must have the same library columns in the same order")
    patient_names = [name.removesuffix("_blood") for name in sample_names if name.endswith("_blood")]
    panel_info = pd.read_csv(panel_file, sep="\t", index_col=0)
    panel_info.index.name = 'locus'
    patient_data = pd.read_csv(patient_data_file, sep="\t")
    return {
        "sample_names": sample_names,
        "sample_counters": sample_counters,
        "corrected_counters": corrected_counters,
        "patient_names": patient_names,
        "panel_info": panel_info,
        "patient_data": patient_data,
    }


# ==============================================================================
# Blood genotype calling
# ==============================================================================

def _require_fon_columns(fon_df: pd.DataFrame, columns: list[str]) -> None:
    """Validate that all required columns exist in the FON table."""
    missing = [col for col in columns if col not in fon_df.columns]
    if missing:
        raise ValueError(f"FON table missing required columns: {missing}")


def _nanmean_factor_pairs(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Pairwise ``nanmean`` with warning-free all-NaN handling."""
    values = np.stack([first, second])
    result = np.full(values.shape[1], np.nan, dtype=float)
    nonempty = ~np.isnan(values).all(axis=0)
    if np.any(nonempty):
        result[nonempty] = np.nanmean(values[:, nonempty], axis=0)
    return result


def _corrected_blood_counts_from_fon(
    fon_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract and factor-correct blood counts from the FON table.

    Replaces any missing fvec values with the mean of the remaining two.

    Returns
    -------
    a1, a2, r : np.ndarray
        Factor-corrected and rescaled blood counts.
    blood_total : np.ndarray
        Raw blood total counts.
    """
    required = [
        "blood_obs_a1", "blood_obs_a2", "blood_obs_r",
        "fvec_blood_a1", "fvec_blood_a2", "fvec_blood_r",
    ]
    _require_fon_columns(fon_df, required)

    obs_a1 = fon_df["blood_obs_a1"].to_numpy(dtype=float)
    obs_a2 = fon_df["blood_obs_a2"].to_numpy(dtype=float)
    obs_r  = fon_df["blood_obs_r"].to_numpy(dtype=float)

    # Repair local copies: pandas may return read-only arrays or views into the
    # caller's FON, neither of which should be mutated by genotype calling.
    fvec_a1 = fon_df["fvec_blood_a1"].to_numpy(dtype=float, copy=True)
    fvec_a2 = fon_df["fvec_blood_a2"].to_numpy(dtype=float, copy=True)
    fvec_r  = fon_df["fvec_blood_r"].to_numpy(dtype=float, copy=True)

    # repair fvecs: replace missing/zero with mean of the other two
    bad_a2 = (fvec_a2 == 0) | np.isnan(fvec_a2)
    fvec_a2[bad_a2] = _nanmean_factor_pairs(
        fvec_a1[bad_a2], fvec_r[bad_a2],
    )

    bad_r = (fvec_r == 0) | np.isnan(fvec_r)
    fvec_r[bad_r] = _nanmean_factor_pairs(
        fvec_a1[bad_r], fvec_a2[bad_r],
    )

    a1 = np.divide(obs_a1, fvec_a1, out=np.zeros_like(obs_a1), where=fvec_a1 > 0)
    a2 = np.divide(obs_a2, fvec_a2, out=np.zeros_like(obs_a2), where=fvec_a2 > 0)
    r  = np.divide(obs_r,  fvec_r,  out=np.zeros_like(obs_r),  where=fvec_r  > 0)

    blood_total = obs_a1 + obs_a2 + obs_r
    adjusted_total = a1 + a2 + r

    scale = np.divide(
        blood_total, adjusted_total,
        out=np.zeros_like(blood_total), where=adjusted_total > 0,
    )

    a1 = np.nan_to_num(a1 * scale, nan=0.0, posinf=0.0, neginf=0.0)
    a2 = np.nan_to_num(a2 * scale, nan=0.0, posinf=0.0, neginf=0.0)
    r  = np.nan_to_num(r  * scale, nan=0.0, posinf=0.0, neginf=0.0)

    return a1, a2, r, blood_total


def estimate_hom_error_rate_from_fon(
    fon_df: pd.DataFrame,
    *,
    min_depth: float = 0,
    max_r_hom: float = 0.2,
    maf_max: float = 0.1,
) -> dict:
    """
    Estimate the homozygous error rate (epsilon) from a blood FON table.

    Returns a dict with eps_mle, eps_mean, eps_p50, eps_p95, and summary counts.
    """
    a1, a2, r, blood_total = _corrected_blood_counts_from_fon(fon_df)
    a1b = np.maximum(a1, a2)
    a2b = np.minimum(a1, a2)
    total = a1b + a2b + r

    maf = np.divide(a2b, np.maximum(a1b + a2b, 1e-9))
    r_frac_hom = np.divide(a2b + r, np.maximum(total, 1e-9))

    mask = (
        (blood_total >= min_depth)
        & (r_frac_hom < max_r_hom)
        & (maf < maf_max)
        & (total > 0)
    )

    if not np.any(mask):
        return {
            "eps_mle": np.nan, "eps_mean": np.nan,
            "eps_p50": np.nan, "eps_p95": np.nan,
            "n_sites": 0, "k_sum": 0.0, "n_sum": 0.0,
        }

    k = (a2b + r)[mask]
    n = total[mask]
    k_sum = float(k.sum())
    n_sum = float(n.sum())

    if n_sum <= 0:
        return {
            "eps_mle": np.nan, "eps_mean": np.nan,
            "eps_p50": np.nan, "eps_p95": np.nan,
            "n_sites": int(mask.sum()), "k_sum": k_sum, "n_sum": n_sum,
        }

    eps_mle = k_sum / n_sum
    alpha = 1 + k_sum
    beta = 1 + (n_sum - k_sum)
    eps_mean = alpha / (alpha + beta)
    eps_p50 = beta_dist.ppf(0.50, alpha, beta)
    eps_p95 = beta_dist.ppf(0.95, alpha, beta)

    return {
        "eps_mle": eps_mle, "eps_mean": eps_mean,
        "eps_p50": eps_p50, "eps_p95": eps_p95,
        "n_sites": int(mask.sum()), "k_sum": k_sum, "n_sum": n_sum,
    }


def call_fon_blood_genotypes(
    fon_df: pd.DataFrame,
    *,
    min_depth: float = 0,
    max_r: float = 0.5,
    p_het: float = 0.5,
    llr_threshold: float = float(np.log(1e6)),
    eps_min_depth: float | None = None,
    eps_max_r_hom: float = 0.2,
    eps_maf_max: float = 0.1,
) -> tuple[pd.DataFrame, dict]:
    """Call blood genotypes and return the calls with epsilon statistics."""
    a1, a2, r, blood_total = _corrected_blood_counts_from_fon(fon_df)
    if eps_min_depth is None:
        eps_min_depth = min_depth
    eps_stats = estimate_hom_error_rate_from_fon(
        fon_df, min_depth=eps_min_depth, max_r_hom=eps_max_r_hom, maf_max=eps_maf_max)
    p_hom = float(eps_stats["eps_mean"])

    a1b = np.maximum(a1, a2)
    a2b = np.minimum(a1, a2)
    ab = a1b + a2b

    maf = np.divide(a2b, np.maximum(ab, 1e-9))
    total = a1b + a2b + r
    r_frac = np.divide(r, np.maximum(total, 1e-9))
    r_frac_hom = np.divide(a2b + r, np.maximum(total, 1e-9))

    pass_depth = blood_total >= min_depth
    pass_r_het = r_frac < max_r
    pass_r_hom = r_frac_hom < max_r

    valid_het = pass_depth & pass_r_het
    valid_hom = pass_depth & pass_r_hom

    n = np.round(ab).astype(int)
    k = np.round(a2b).astype(int)

    logl_het = np.full(len(n), np.nan)
    logl_hom = np.full(len(n), np.nan)

    mask_llr = valid_het & (n >= 1)
    logl_het[mask_llr] = binom.logpmf(k[mask_llr], n[mask_llr], p_het)
    logl_hom[mask_llr] = binom.logpmf(k[mask_llr], n[mask_llr], p_hom)

    llr = logl_het - logl_hom
    t_het = llr_threshold
    t_hom = -llr_threshold

    call_detail = np.full(len(n), "UNKNOWN", dtype=object)

    fail_depth = ~pass_depth
    fail_r = pass_depth & ~(pass_r_het | pass_r_hom)
    fail_both = fail_depth & ~(pass_r_het | pass_r_hom)

    call_detail[fail_depth & ~fail_r] = "FAIL_DEPTH"
    call_detail[fail_r & pass_depth] = "FAIL_R"
    call_detail[fail_both] = "FAIL_DEPTH_AND_R"

    call_detail[valid_het & (llr >= t_het)] = "HET"
    call_detail[valid_hom & (llr <= t_hom)] = "HOM"

    call = call_detail.copy()
    fail_mask = np.isin(call, ["FAIL_DEPTH", "FAIL_R", "FAIL_DEPTH_AND_R"])
    call[fail_mask] = "UNKNOWN"

    out = pd.DataFrame(
        {
            "call": call,
            "call_detail": call_detail,
            "llr": llr,
            "A1": a1,
            "A2": a2,
            "R": r,
            "blood_total": blood_total,
            "maf": maf,
            "r_frac": r_frac,
            "r_frac_hom": r_frac_hom,
        },
        index=fon_df.index,
    )

    return out, eps_stats


def save_fon_blood_genotype_calls(
    fon_df: pd.DataFrame,
    *,
    output_path: str | Path,
) -> tuple[Path, dict]:
    """Compute FON blood genotype calls and write them to CSV."""
    output_path = Path(output_path)
    calls, eps_stats = call_fon_blood_genotypes(fon_df)

    out = calls.copy()
    for col in reversed(("patient", "locus")):
        if col in fon_df.columns and col not in out.columns:
            out.insert(0, col, fon_df[col].to_numpy())

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path, index=False)

    return output_path, eps_stats
