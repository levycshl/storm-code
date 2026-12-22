"""Tumor copy-state posterior of one locus over the (ploidy, tumor fraction) grid, and its patient-level aggregation.

The grid search runs in the compiled Cython kernel when it is built and in the numba kernel otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numba
import numpy as np
import pandas as pd

from storm.paper_constants import LLR_THRESHOLD, N_LOCI
from storm.states import build_bt_state_space

if TYPE_CHECKING:
    from storm.slippage import EpsilonPosterior

try:
    from storm._tumor_grid_inner_cy import tumor_grid_inner_cy as _tumor_grid_inner_cy
    _USE_CYTHON = True
except ImportError:
    _USE_CYTHON = False


# ==============================================================================
# Constants
# ==============================================================================

NEFF = 2.0                  # effective number of non-germline (R) lengths in the slippage kernel
EPS_FLOOR = 1e-12           # floor inside log()
HET_BLOOD_COPY = (1, 1, 0)
HOM_BLOOD_COPY = (2, 0, 0)

BLOOD_OBS_COLS = ["blood_obs_a1", "blood_obs_a2", "blood_obs_r"]
TUMOR_OBS_COLS = ["tumor_obs_a1", "tumor_obs_a2", "tumor_obs_r"]
BLOOD_FVEC_COLS = ["fvec_blood_a1", "fvec_blood_a2", "fvec_blood_r"]
TUMOR_FVEC_COLS = ["fvec_tumor_a1", "fvec_tumor_a2", "fvec_tumor_r"]

LLR_AGG_VOTING_THRESHOLD = LLR_THRESHOLD
SOFT_CONTRIBUTION_EPS = 1.0 / N_LOCI


# ==============================================================================
# Locus inputs
# ==============================================================================

@dataclass
class LocusModelInputs:
    """Inputs of the model at one patient and locus.

    Attributes
    ----------
    patient : str
        Patient identifier.
    locus_idx : int
        Zero-based locus index.
    expected_coverage_blood : float
        GC-corrected expected total blood count.
    expected_coverage_tumor : float
        GC-corrected expected total tumor count.
    obs_blood : np.ndarray
        Observed blood counts (A1, A2, R).
    obs_tumor : np.ndarray
        Observed tumor counts (A1, A2, R).
    fvec_blood : np.ndarray
        Blood length-loss factors of the three channels.
    fvec_tumor : np.ndarray
        Tumor length-loss factors of the three channels.
    blood_llr : float
        Blood genotype log-likelihood ratio, het vs hom (negative means hom).
    """
    patient: str
    locus_idx: int
    expected_coverage_blood: float
    expected_coverage_tumor: float
    obs_blood: np.ndarray
    obs_tumor: np.ndarray
    fvec_blood: np.ndarray
    fvec_tumor: np.ndarray
    blood_llr: float


def mean_for_nan(x: np.ndarray) -> np.ndarray:
    """Replace NaNs with the mean of the other values (all ones if every value is NaN).

    Parameters
    ----------
    x : np.ndarray
        Values, possibly with NaNs.

    Returns
    -------
    np.ndarray
        ``x`` with NaNs filled.
    """
    if np.all(np.isnan(x)):
        return np.ones_like(x)
    return np.nan_to_num(x, nan=np.nanmean(x))


def make_locus_model_inputs(
    patient: str,
    locus_idx: int,
    expected_coverage_blood: pd.DataFrame,
    expected_coverage_tumor: pd.DataFrame,
    fon_table: pd.DataFrame,
    fon_geno_table: pd.DataFrame,
) -> LocusModelInputs:
    """Collect the model inputs of one patient and locus.

    Parameters
    ----------
    patient : str
        Patient identifier.
    locus_idx : int
        Zero-based locus index.
    expected_coverage_blood : pd.DataFrame
        GC-corrected expected blood counts, indexed by patient, one column per locus.
    expected_coverage_tumor : pd.DataFrame
        GC-corrected expected tumor counts, same layout.
    fon_table : pd.DataFrame
        Observed counts and length-loss factors (``blood_tumor_channels.csv``).
    fon_geno_table : pd.DataFrame
        Blood genotype calls with column ``llr`` (``blood_fon_genotype_calls.csv``).

    Returns
    -------
    LocusModelInputs
        The inputs of this patient and locus.
    """
    blood_row = expected_coverage_blood.loc[patient].to_numpy(dtype=float)
    tumor_row = expected_coverage_tumor.loc[patient].to_numpy(dtype=float)

    expected_blood = float(blood_row[locus_idx])
    expected_tumor = float(tumor_row[locus_idx])

    patient_fon = fon_table.loc[fon_table["patient"] == patient].reset_index(drop=True)
    fon_row = patient_fon.loc[locus_idx]

    obs_blood = np.nan_to_num(fon_row[BLOOD_OBS_COLS].to_numpy(dtype=float), nan=0.0)
    obs_tumor = np.nan_to_num(fon_row[TUMOR_OBS_COLS].to_numpy(dtype=float), nan=0.0)

    fvec_blood = mean_for_nan(fon_row[BLOOD_FVEC_COLS].to_numpy(dtype=float))
    fvec_tumor = mean_for_nan(fon_row[TUMOR_FVEC_COLS].to_numpy(dtype=float))

    geno_pt = fon_geno_table.loc[fon_geno_table["patient"] == patient].reset_index(drop=True)
    loc_llr = float(geno_pt.loc[locus_idx, "llr"])
    loc_llr = float(np.nan_to_num(loc_llr, nan=0.0, posinf=0.0, neginf=0.0))

    return LocusModelInputs(
        patient=patient,
        locus_idx=int(locus_idx),
        expected_coverage_blood=expected_blood,
        expected_coverage_tumor=expected_tumor,
        obs_blood=obs_blood,
        obs_tumor=obs_tumor,
        fvec_blood=fvec_blood,
        fvec_tumor=fvec_tumor,
        blood_llr=loc_llr,
    )


# ==============================================================================
# Slippage kernel and copy states
# ==============================================================================

def make_slippage_kernel(eps_grid: np.ndarray, neff: float = NEFF) -> np.ndarray:
    """3x3 slippage kernel (A1, A2, R) -> (A1, A2, R) for each slippage rate epsilon.

    A germline allele keeps 1 - eps of its reads and leaks eps / (NEFF + 1) to the other germline allele,
    the rest to R; R leaks eps / (NEFF + 1) to each germline allele.

    Parameters
    ----------
    eps_grid : np.ndarray
        Slippage rates, any shape.
    neff : float
        Effective number of non-germline lengths.

    Returns
    -------
    np.ndarray
        Kernels of shape ``eps_grid.shape + (3, 3)``; row = source channel, column = observed channel.
    """
    eps = np.asarray(eps_grid, dtype=np.float64)
    alpha = eps / (neff + 1.0)

    K = np.empty(eps.shape + (3, 3), dtype=np.float64)

    K[..., 0, 0] = 1.0 - eps
    K[..., 0, 1] = alpha
    K[..., 0, 2] = eps - alpha

    K[..., 1, 0] = alpha
    K[..., 1, 1] = 1.0 - eps
    K[..., 1, 2] = eps - alpha

    K[..., 2, 0] = alpha
    K[..., 2, 1] = alpha
    K[..., 2, 2] = 1.0 - 2.0 * alpha

    return K


def tumor_copy_states(is_hom: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Blood copy state of a locus and the tumor copy states paired with it.

    Parameters
    ----------
    is_hom : bool
        Whether the blood genotype is homozygous.

    Returns
    -------
    blood_copy : np.ndarray
        (2, 0, 0) for hom, (1, 1, 0) for het.
    tumor_states : np.ndarray
        Shape (N, 3) int tumor copy states.
    log_prior : np.ndarray
        Shape (N,) log prior of each tumor state given the blood state.
    """
    blood_copy = np.asarray(HOM_BLOOD_COPY if is_hom else HET_BLOOD_COPY, dtype=int)
    bt_space = build_bt_state_space()
    mask = (bt_space.states[:, 0, :] == blood_copy).all(axis=1)
    return blood_copy, bt_space.states[mask][:, 1, :], bt_space.log_prior[mask]


# ==============================================================================
# Grid search
# ==============================================================================

@numba.njit(cache=True)
def _tumor_grid_inner(blood_slip, tumor_slip, tumor_factors, tumor_obs,
                      log_prior, log_weights, f_grid, p_grid,
                      tumor_cov, eps_floor, is_hom):
    """Numba kernel of the (p, f) grid search of one locus.

    Float32 intermediates; the logsumexps and the outputs are float64.

    Parameters
    ----------
    blood_slip : (K, 3) float32 -- slippage-convolved blood state per epsilon
    tumor_slip : (K, N, 3) float32 -- slippage-convolved tumor states per epsilon
    tumor_factors : (3,) float32 -- tumor length-loss factors
    tumor_obs : (3,) float32 -- observed tumor counts
    log_prior : (N,) float32 -- log copy-state prior
    log_weights : (K,) float32 -- epsilon posterior log-weights
    f_grid : (F,) float32 -- tumor fraction grid
    p_grid : (P,) float32 -- ploidy grid
    tumor_cov : float32 -- expected tumor coverage
    eps_floor : float32 -- floor inside log()
    is_hom : bool -- homozygous locus (germline vs rest, two channels)

    Returns
    -------
    posterior_grid : (P, F, N) float64
    log_evidence_grid : (P, F) float64
    log_L_int_grid : (P, F, N) float64
    """
    K = blood_slip.shape[0]
    N = tumor_slip.shape[1]
    F = len(f_grid)
    P = len(p_grid)

    posterior_grid = np.empty((P, F, N), np.float64)
    log_evidence_grid = np.empty((P, F), np.float64)
    log_L_int_grid = np.empty((P, F, N), np.float64)

    if is_hom:
        obs_g = tumor_obs[0]
        obs_r = tumor_obs[1] + tumor_obs[2]
        obs_total = obs_g + obs_r
    else:
        obs_total = tumor_obs[0] + tumor_obs[1] + tumor_obs[2]

    for f_idx in range(F):
        f_val = f_grid[f_idx]

        # --- Factored NLL: precompute p-independent terms (float32) ---
        base_total = np.empty((K, N), np.float32)
        obs_log_base = np.empty((K, N), np.float32)

        for k in range(K):
            for n in range(N):
                mix0 = (1.0 - f_val) * blood_slip[k, 0] + f_val * tumor_slip[k, n, 0]
                mix1 = (1.0 - f_val) * blood_slip[k, 1] + f_val * tumor_slip[k, n, 1]
                mix2 = (1.0 - f_val) * blood_slip[k, 2] + f_val * tumor_slip[k, n, 2]

                mix_sum = mix0 + mix1 + mix2
                w0 = mix0 * tumor_factors[0]
                w1 = mix1 * tumor_factors[1]
                w2 = mix2 * tumor_factors[2]
                w_sum = w0 + w1 + w2

                if w_sum > eps_floor:
                    ratio = mix_sum / w_sum * tumor_cov
                else:
                    ratio = 0.0

                lam0 = w0 * ratio
                lam1 = w1 * ratio
                lam2 = w2 * ratio

                if is_hom:
                    bg = lam0
                    br = lam1 + lam2
                    base_total[k, n] = bg + br
                    obs_log_base[k, n] = (obs_g * np.log(bg + eps_floor)
                                          + obs_r * np.log(br + eps_floor))
                else:
                    base_total[k, n] = lam0 + lam1 + lam2
                    obs_log_base[k, n] = (tumor_obs[0] * np.log(lam0 + eps_floor)
                                          + tumor_obs[1] * np.log(lam1 + eps_floor)
                                          + tumor_obs[2] * np.log(lam2 + eps_floor))

        # --- P loop: factored NLL only needs divide-by-p + log(p) term ---
        for p_idx in range(P):
            p_val = p_grid[p_idx]
            log_p = np.log(np.float32(p_val))

            log_weighted = np.empty((K, N), np.float32)
            for k in range(K):
                for n in range(N):
                    nll = (base_total[k, n] / p_val - obs_log_base[k, n]
                           + obs_total * log_p - log_prior[n])
                    log_weighted[k, n] = log_weights[k] - nll

            # Logsumexp over K (axis 0) -> float64 for precision
            for n in range(N):
                mx = np.float64(log_weighted[0, n])
                for k in range(1, K):
                    v = np.float64(log_weighted[k, n])
                    if v > mx:
                        mx = v
                s = 0.0
                for k in range(K):
                    s += np.exp(np.float64(log_weighted[k, n]) - mx)
                log_L_int_grid[p_idx, f_idx, n] = np.log(s) + mx

            # Logsumexp over N for log-evidence (float64)
            mx = log_L_int_grid[p_idx, f_idx, 0]
            for n in range(1, N):
                if log_L_int_grid[p_idx, f_idx, n] > mx:
                    mx = log_L_int_grid[p_idx, f_idx, n]
            s = 0.0
            for n in range(N):
                s += np.exp(log_L_int_grid[p_idx, f_idx, n] - mx)
            log_ev = np.log(s) + mx

            log_evidence_grid[p_idx, f_idx] = log_ev
            for n in range(N):
                posterior_grid[p_idx, f_idx, n] = np.exp(
                    log_L_int_grid[p_idx, f_idx, n] - log_ev
                )

    return posterior_grid, log_evidence_grid, log_L_int_grid


def compute_tumor_posterior_grid(
    inputs: LocusModelInputs,
    eps_posterior: EpsilonPosterior,
    f_grid: np.ndarray,
    p_grid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tumor copy-state posterior and log evidence of one locus at every (p, f) grid point.

    The Poisson likelihood of the tumor counts is integrated over the epsilon posterior; hom loci are
    scored on two channels (germline, rest).

    Parameters
    ----------
    inputs : LocusModelInputs
        Observed tumor counts, length-loss factors and expected coverage.
    eps_posterior : EpsilonPosterior
        Slippage-rate posterior from the blood counts.
    f_grid : np.ndarray
        Tumor fraction grid, shape (F,).
    p_grid : np.ndarray
        Tumor ploidy grid, shape (P,).

    Returns
    -------
    tumor_states : np.ndarray
        Shape (N, 3) int tumor copy states.
    posterior_grid : np.ndarray
        Shape (P, F, N) posterior over the tumor states.
    log_evidence_grid : np.ndarray
        Shape (P, F) log evidence.
    """
    is_hom = inputs.blood_llr < 0
    blood_copy, tumor_states, log_prior = tumor_copy_states(is_hom)

    slip_kernels = np.stack([make_slippage_kernel(e) for e in eps_posterior.eps_grid], axis=0)
    blood_slip = np.einsum("j,kjl->kl", blood_copy.astype(float), slip_kernels)
    tumor_slip = np.einsum("ij,kjl->kil", tumor_states.astype(float), slip_kernels)

    kernel = _tumor_grid_inner_cy if _USE_CYTHON else _tumor_grid_inner
    posterior_grid, log_evidence_grid, _ = kernel(
        blood_slip.astype(np.float32),
        tumor_slip.astype(np.float32),
        inputs.fvec_tumor.astype(np.float32),
        inputs.obs_tumor.astype(np.float32),
        log_prior.astype(np.float32),
        eps_posterior.log_weights.astype(np.float32),
        f_grid.astype(np.float32),
        p_grid.astype(np.float32),
        np.float32(inputs.expected_coverage_tumor),
        np.float32(EPS_FLOOR),
        is_hom,
    )
    return tumor_states, posterior_grid, log_evidence_grid


# ==============================================================================
# Patient-level (p, f): voting gate + soft contribution cap
# ==============================================================================

def aggregate_log_evidence(
    log_evidence_grid: np.ndarray,
    blood_llr: np.ndarray,
    llr_threshold: float = LLR_AGG_VOTING_THRESHOLD,
    eps: float = SOFT_CONTRIBUTION_EPS,
) -> tuple[np.ndarray | None, int, int]:
    """Aggregate per-locus log evidence into one patient-level (p, f) surface.

    Only loci with finite evidence and ``|blood_llr| >= llr_threshold`` vote.
    Each voting locus contributes
    ``log((1 - eps) * exp(d) + eps)``, where ``d`` is its log evidence shifted to a maximum of 0, so no
    locus can lower any grid point by more than ``-log(eps)`` nats.

    Parameters
    ----------
    log_evidence_grid : np.ndarray
        Shape (L, P, F) per-locus log evidence (NaN for failed loci).
    blood_llr : np.ndarray
        Shape (L,) blood het/hom log-likelihood ratio.
    llr_threshold : float
        Minimum ``|blood_llr|`` of a voting locus.
    eps : float
        Soft contribution floor.

    Returns
    -------
    surface : np.ndarray or None
        Shape (P, F) summed capped log evidence, with NaN at points without
        finite evidence from any voting locus. None if no locus votes.
    p_idx, f_idx : int
        Indices of the maximum into the p and f grids, or (-1, -1).
    """
    finite = np.isfinite(log_evidence_grid)
    keep = finite.any(axis=(1, 2)) & (np.abs(blood_llr) >= llr_threshold)
    if not np.any(keep):
        return None, -1, -1
    sub = log_evidence_grid[keep].astype(np.float64, copy=True)
    sub[np.isposinf(sub)] = np.nan
    e0 = np.where(np.isnan(sub), -np.inf, sub)
    m = np.max(e0, axis=(1, 2), keepdims=True)
    with np.errstate(invalid="ignore"):
        corrected = np.logaddexp(np.log1p(-eps) + (sub - m), np.log(eps))
    supported = finite[keep].any(axis=0)
    summed = np.where(supported, np.nansum(corrected, axis=0), np.nan)
    p_idx, f_idx = np.unravel_index(np.nanargmax(summed), summed.shape)
    return summed, int(p_idx), int(f_idx)
