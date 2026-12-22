"""Per-locus log-likelihood ratio of the MAP tumor copy state against no change from the germline."""

from __future__ import annotations

import numpy as np
import pandas as pd

from storm.inference import make_slippage_kernel
from storm.paper_constants import FIRST_AC_LOCUS, LLR_THRESHOLD

KAPPA = 100  # shrinkage strength (blood depth at which local/global are equal-weighted)

# Column schema of the emitted table, in order.
LLR_COLUMNS = [
    "patient_id", "locus_id", "modality", "is_hom", "map_call",
    "tumor_A", "tumor_B", "tumor_R",
    "eps_local", "eps_shrunk",
    "llr_local", "llr_shrunk", "llr_min", "llr_max",
]
CERTAINTY_LLR_COLUMNS = [
    "map_call",
    "llr_local",
    "llr_shrunk",
    "llr_min",
    "llr_max",
]


def coverage_weighted_eps_global(df: pd.DataFrame) -> dict:
    """Per-locus population epsilon, weighted by blood depth.

    Precision-weighting: patients with more blood reads contribute
    proportionally more to the population mean, preventing low-coverage
    patients (whose epsilon posteriors are biased upward) from inflating the
    shrinkage target. Uses eps_map (posterior mode) not eps_mean to avoid the
    right-tail upward bias.
    """
    df = df[df["eps_map"].notna()].copy()
    df["blood_depth"] = df["obs_blood_A"] + df["obs_blood_B"] + df["obs_blood_R"]
    df["w_eps"] = df["blood_depth"] * df["eps_map"]
    grouped = df.groupby("locus_id").agg(
        w_eps_sum=("w_eps", "sum"),
        depth_sum=("blood_depth", "sum"),
    )
    return (grouped["w_eps_sum"] / grouped["depth_sum"]).to_dict()


def expected_counts(copy_state, kernel, factors, expected_coverage, ploidy, tumor_fraction=None, blood_channels=None):
    """Expected counts for a copy state under the Poisson model."""
    channels = copy_state @ kernel
    if tumor_fraction is not None and blood_channels is not None:
        channels = (1 - tumor_fraction) * blood_channels + tumor_fraction * channels
    weighted = channels * factors
    correction = channels.sum() / (weighted.sum() + 1e-10)
    return np.clip(weighted * correction * (expected_coverage / ploidy), 1e-10, None)


def poisson_nll(observed, expected):
    return np.sum(expected - observed * np.log(expected + 1e-10))


def collapse_homozygous(channels):
    """Collapse B+R for HOM loci: [A, B+R]."""
    return np.array([channels[0], channels[1] + channels[2]])


def compute_llr_pair(obs_b, obs_t, blood_copy, tumor_copy, eps,
                     fvec_b, fvec_t, ecb, ect, f_val, p_val, is_hom):
    """LLR for one (H0=no-change, H1=MAP) pair at a given epsilon."""
    kernel = make_slippage_kernel(eps)
    blood_channels = blood_copy @ kernel

    expected_blood = expected_counts(blood_copy, kernel, fvec_b, ecb, 2.0)
    expected_tumor_null = expected_counts(
        blood_copy, kernel, fvec_t, ect, p_val, tumor_fraction=f_val, blood_channels=blood_channels)
    expected_tumor_map = expected_counts(
        tumor_copy, kernel, fvec_t, ect, p_val, tumor_fraction=f_val, blood_channels=blood_channels)

    if is_hom:
        blood_nll = poisson_nll(collapse_homozygous(obs_b), collapse_homozygous(expected_blood))
        nll_h0 = blood_nll + poisson_nll(collapse_homozygous(obs_t), collapse_homozygous(expected_tumor_null))
        nll_h1 = blood_nll + poisson_nll(collapse_homozygous(obs_t), collapse_homozygous(expected_tumor_map))
    else:
        blood_nll = poisson_nll(obs_b, expected_blood)
        nll_h0 = blood_nll + poisson_nll(obs_t, expected_tumor_null)
        nll_h1 = blood_nll + poisson_nll(obs_t, expected_tumor_map)

    return nll_h0 - nll_h1  # positive = MAP is better than null


def _process_patient(
    pid,
    df_pat,
    fon_dict,
    gc_blood,
    gc_tumor,
    global_eps,
    geno_pat,
    blood_llr_threshold,
):
    """Compute LLR for all (blood-genotype-confident) loci of one patient."""
    good_loci = set(
        geno_pat.loc[
            geno_pat["llr"].abs() >= blood_llr_threshold,
            "locus",
        ]
    )

    results = []
    for _, row in df_pat.iterrows():
        lid = int(row["locus_id"])
        if lid not in good_loci:
            continue

        fr = fon_dict.get(lid)
        if fr is None:
            continue

        try:
            ecb = gc_blood.loc[pid, str(lid)]
            ect = gc_tumor.loc[pid, str(lid)]
        except KeyError:
            continue

        eps_local = row["eps_map"]
        if pd.isna(eps_local):
            continue
        eps_glob = global_eps.get(lid, eps_local)
        bd = row["obs_blood_A"] + row["obs_blood_B"] + row["obs_blood_R"]
        if bd == 0:
            continue
        w = bd / (bd + KAPPA)
        eps_shrunk = w * eps_local + (1 - w) * eps_glob

        is_hom = pd.isna(row.get("allele_b"))
        blood_copy = np.array([2, 0, 0.]) if is_hom else np.array([1, 1, 0.])
        tumor_copy = np.array([row["tumor_A"], row["tumor_B"], row["tumor_R"]], dtype=float)

        fvec_b = np.array([fr["fvec_blood_a1"], fr["fvec_blood_a2"], fr["fvec_blood_r"]])
        fvec_t = np.array([fr["fvec_tumor_a1"], fr["fvec_tumor_a2"], fr["fvec_tumor_r"]])
        obs_b = np.array([row["obs_blood_A"], row["obs_blood_B"], row["obs_blood_R"]], dtype=float)
        obs_t = np.array([row["obs_tumor_A"], row["obs_tumor_B"], row["obs_tumor_R"]], dtype=float)
        f_val, p_val = row["f"], row["p"]

        llr_local = compute_llr_pair(obs_b, obs_t, blood_copy, tumor_copy,
                                     eps_local, fvec_b, fvec_t, ecb, ect,
                                     f_val, p_val, is_hom)
        llr_shrunk = compute_llr_pair(obs_b, obs_t, blood_copy, tumor_copy,
                                      eps_shrunk, fvec_b, fvec_t, ecb, ect,
                                      f_val, p_val, is_hom)

        if not (np.isfinite(llr_local) and np.isfinite(llr_shrunk)):
            continue

        # Change category from the MAP call
        tc = (row["tumor_A"], row["tumor_B"], row["tumor_R"])
        nc = row.get("num_changes", 0)
        nc = 0 if pd.isna(nc) else int(nc)
        if nc > 0:
            cat = "shifted"
        elif is_hom and tc == (2, 0, 0):
            cat = "unchanged"
        elif (not is_hom) and tc == (1, 1, 0):
            cat = "unchanged"
        else:
            cat = "copy_change"

        modality = "C" if lid < FIRST_AC_LOCUS else "AC"

        results.append({
            "patient_id": pid,
            "locus_id": lid,
            "modality": modality,
            "is_hom": is_hom,
            "map_call": cat,
            "tumor_A": int(tc[0]),
            "tumor_B": int(tc[1]),
            "tumor_R": int(tc[2]),
            "eps_local": eps_local,
            "eps_shrunk": eps_shrunk,
            "llr_local": llr_local,
            "llr_shrunk": llr_shrunk,
            "llr_min": min(llr_local, llr_shrunk),
            "llr_max": max(llr_local, llr_shrunk),
        })

    return results


def compute_locus_llr_table(
    merged: pd.DataFrame,
    fon: pd.DataFrame,
    geno: pd.DataFrame,
    gc_blood: pd.DataFrame,
    gc_tumor: pd.DataFrame,
    blood_llr_threshold: float = LLR_THRESHOLD,
) -> pd.DataFrame:
    """Build the per-locus LLR table from decorated model output + precursors.

    Parameters:
      - merged:   locus_model_results.csv
      - fon:      blood_tumor_channels (fvec columns, keyed by patient/locus)
      - geno:     blood_fon_genotype_calls (blood genotype confidence gate)
      - gc_blood: expected_counts_gc_corrected_blood (index=patient, cols=locus)
      - gc_tumor: expected_counts_gc_corrected_tumor
      - blood_llr_threshold: minimum absolute blood-genotype LLR (default 13.8 nats)

    The LLR is computed over the full merged table, gated only by blood
    genotype confidence.
    """
    global_eps = coverage_weighted_eps_global(merged)

    patients = sorted(merged["patient_id"].unique())

    fon_by_patient = {pid: grp.set_index("locus") for pid, grp in fon.groupby("patient")}
    geno_by_patient = {pid: grp for pid, grp in geno.groupby("patient")}

    all_results = []
    for pid in patients:
        df_pat = merged[merged["patient_id"] == pid]
        if len(df_pat) == 0:
            continue

        fon_pat = fon_by_patient.get(pid)
        if fon_pat is None:
            continue
        fon_dict = {idx: row for idx, row in fon_pat.iterrows()}

        geno_pat = geno_by_patient.get(pid, pd.DataFrame(columns=["locus", "llr"]))

        all_results.extend(
            _process_patient(
                pid,
                df_pat,
                fon_dict,
                gc_blood,
                gc_tumor,
                global_eps,
                geno_pat,
                blood_llr_threshold,
            )
        )

    return pd.DataFrame(all_results, columns=LLR_COLUMNS)


def annotate_locus_certainty(
    table: pd.DataFrame,
    locus_llr: pd.DataFrame,
    threshold: float = LLR_THRESHOLD,
) -> pd.DataFrame:
    """Attach locus LLRs and flag uncertain model-called shifts.

    Parameters
    ----------
    table : pd.DataFrame
        Locus table keyed by ``patient_id`` and ``locus_id``.
    locus_llr : pd.DataFrame
        Per-locus LLR table with the same keys.
    threshold : float
        Minimum ``llr_min`` for a shifted call.

    Returns
    -------
    pd.DataFrame
        Annotated locus table with missing and failed-certainty flags.
    """
    keys = ["patient_id", "locus_id"]
    required = set(keys + CERTAINTY_LLR_COLUMNS)
    missing_columns = sorted(required.difference(locus_llr.columns))
    if missing_columns:
        raise ValueError(f"locus LLR table is missing columns: {missing_columns}")

    if locus_llr.duplicated(keys).any():
        duplicate = locus_llr.loc[locus_llr.duplicated(keys, keep=False), keys].iloc[0]
        raise ValueError(
            "duplicate locus LLR key: "
            f"{duplicate['patient_id']}/{int(duplicate['locus_id'])}"
        )

    annotated = table.merge(
        locus_llr[keys + CERTAINTY_LLR_COLUMNS],
        on=keys,
        how="left",
        validate="one_to_one",
        indicator="_locus_llr_merge",
    )
    annotated["locus_llr_missing"] = (
        annotated["_locus_llr_merge"].ne("both")
        | annotated[CERTAINTY_LLR_COLUMNS].isna().any(axis=1)
    )
    annotated["shift_llr_fail"] = (
        annotated["map_call"].eq("shifted")
        & annotated["llr_min"].lt(threshold)
    )
    return annotated.drop(columns="_locus_llr_merge")
