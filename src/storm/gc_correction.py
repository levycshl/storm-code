"""Fit rank-1 coverage and LOWESS GC-bias models."""

from __future__ import annotations

from typing import TYPE_CHECKING, Tuple
import numpy as np
import pandas as pd
from statsmodels.nonparametric.smoothers_lowess import lowess

from storm.paper_constants import FIRST_AC_LOCUS

if TYPE_CHECKING:
    from storm.format import StormLoader


# ---------------------------------------------------------------------------
# Core modeling functions
# ---------------------------------------------------------------------------

def poisson_w_from_mask(
    Y: np.ndarray,
    x: np.ndarray,
    keep: np.ndarray,
    G: np.ndarray,
) -> np.ndarray:
    """
    Closed-form MLE for w under Poisson mean μ_sl = G_sl * x_s * w_l.

    Uses only (s, l) cells where keep[s, l] is True.

    Parameters
    ----------
    Y : array (S, L)
        Observed counts Y_sl.
    x : array (S,)
        Sample-level factor x_s.
    keep : bool array (S, L)
        Mask of cells to include in the fit.
    G : array (S, L)
        Observability matrix G_sl.

    Returns
    -------
    w : array (L,)
        Locus weights w_l. NaN where no data available.
    """
    S, L = Y.shape

    num = np.zeros(L, dtype=float)
    denom = np.zeros(L, dtype=float)

    for l in range(L):
        mask_l = keep[:, l]
        if not np.any(mask_l):
            continue
        num[l] = np.sum(Y[mask_l, l])
        denom[l] = np.sum(G[mask_l, l] * x[mask_l])

    with np.errstate(divide='ignore', invalid='ignore'):
        w = np.divide(num, denom, out=np.full(L, np.nan), where=(denom > 0))

    return w


def robust_initial_w(
    Y: np.ndarray,
    x: np.ndarray,
    G: np.ndarray,
    *,
    min_nonzero: int = 5,
    min_total: float = 10.0,
) -> np.ndarray:
    """
    Robust initial estimate of w_l using per-cell ratios r_sl = Y_sl / (G_sl * x_s).

    Uses per-locus median of valid ratios with filtering for sparse loci.

    Parameters
    ----------
    Y : (S, L) array
        Observed counts.
    x : (S,) array
        Sample-level factors.
    G : (S, L) array
        Observability.
    min_nonzero : int
        Minimum samples with positive Y_sl and G_sl * x_s > 0 required.
    min_total : float
        Minimum total count sum_s Y_sl required for a locus.

    Returns
    -------
    w0 : (L,) array
        Robust initial w_l (median of ratios), with NaN for weak loci.
    """
    Y = np.asarray(Y, float)
    x = np.asarray(x, float)
    G = np.asarray(G, float)

    S, L = Y.shape
    expo = G * x[:, np.newaxis]  # (S, L)
    w0 = np.full(L, np.nan, dtype=float)

    for l in range(L):
        expo_l = expo[:, l]
        Y_l = Y[:, l]
        mask = (expo_l > 0) & (Y_l > 0)
        if np.sum(mask) < min_nonzero or np.sum(Y_l) < min_total:
            continue
        ratios = Y_l[mask] / expo_l[mask]
        w0[l] = np.median(ratios)

    return w0


def estimate_phi_global(Y: np.ndarray, mu: np.ndarray) -> float:
    """
    Robust global NB dispersion estimate.

    Assumes Var(Y_sl) = μ_sl + μ_sl² / φ and uses per-locus method-of-moments:
        φ_l = Σ_s μ_sl² / (Σ_s (Y_sl - μ_sl)² - Σ_s μ_sl)

    Returns median φ_l over loci (ignoring underdispersed loci).

    Parameters
    ----------
    Y : (S, L) array
        Observed counts.
    mu : (S, L) array
        Expected means.

    Returns
    -------
    phi_hat : float
        Robust global dispersion estimate (≥ 1.0).
    """
    Y = np.asarray(Y, float)
    mu = np.maximum(np.asarray(mu, float), 1e-12)

    resid = Y - mu
    SSE = np.sum(resid**2, axis=0)
    B = np.sum(mu, axis=0)
    A = np.sum(mu**2, axis=0)

    excess = SSE - B

    phi_l = np.full_like(A, np.nan, dtype=float)
    mask = (excess > 0) & np.isfinite(excess) & (A > 0)
    phi_l[mask] = A[mask] / excess[mask]

    phi_hat = np.nanmedian(phi_l)

    if not np.isfinite(phi_hat):
        phi_hat = 1.0

    phi_hat = max(float(phi_hat), 1.0)

    return phi_hat


def censor_and_refit_quasi_poisson(
    Y: np.ndarray,
    x: np.ndarray,
    G: np.ndarray,
    *,
    t: float = 5.0,
    tau: float = 5.0,
    tau_rel: float = 0.02,
    mu_min: float = 25.0,
    max_iter: int = 20,
    eps: float = 1e-3,
    mu_floor: float = 1e-3,
) -> Tuple[np.ndarray, float, np.ndarray]:
    """
    Fit a rank-1 quasi-Poisson / negative-binomial model with iterative censoring.

    Parameters
    ----------
    Y : array (S, L)
        Observed counts.
    x : array (S,)
        Sample-level scale factors.
    G : array (S, L)
        Observability matrix.
    t : float
        Threshold on |Pearson residual| for censoring outliers.
    tau : float
        Absolute near-zero threshold.
    tau_rel : float
        Relative near-zero threshold.
    mu_min : float
        Minimum expected mean for near-zero censoring.
    max_iter : int
        Maximum censor-and-refit iterations.
    eps : float
        Convergence tolerance on relative change of w.
    mu_floor : float
        Lower bound for μ_sl.

    Returns
    -------
    w : array (L,)
        Estimated locus weights.
    phi_hat : float
        Estimated global dispersion.
    keep : bool array (S, L)
        Final censoring mask.
    """
    Y = np.asarray(Y, float)
    x = np.asarray(x, float)
    G = np.asarray(G, float)

    S, L = Y.shape
    assert x.shape[0] == S, "x must have length S"
    assert G.shape == (S, L), "G must have shape (S, L)"

    keep = np.ones_like(Y, dtype=bool)

    # 1) Robust initial estimate of w
    w0 = robust_initial_w(Y, x, G)
    w_init = w0.copy()
    missing = ~np.isfinite(w_init)
    if np.any(missing):
        w_init_full = poisson_w_from_mask(Y, x, keep, G)
        w_init[missing] = w_init_full[missing]

    # 2) initial μ and global dispersion φ
    base_mu = np.outer(x, w_init)
    mu = np.maximum(G * base_mu, mu_floor)
    phi_hat = estimate_phi_global(Y, mu)

    bad_loci = ~np.isfinite(w_init)
    if np.any(bad_loci):
        keep[:, bad_loci] = False

    # 3) Iterative censor-and-refit
    w = w_init.copy()
    eff_keep = keep.copy()

    for it in range(1, max_iter + 1):
        base_mu = np.outer(x, w)
        mu = np.maximum(G * base_mu, mu_floor)

        u = (Y - mu) / np.sqrt(mu + (mu**2) / phi_hat)

        near_zero = (Y <= np.maximum(tau, tau_rel * mu)) & (mu >= mu_min)
        large_resid = np.abs(u) > t

        bad_now = (large_resid | near_zero) & keep

        eff_keep = keep & ~bad_now

        w_new = poisson_w_from_mask(Y, x, eff_keep, G)

        replace = ~np.isfinite(w_new)
        w_new[replace] = w[replace]

        delta = np.nanmax(np.abs(w_new - w) / np.maximum(np.abs(w), 1e-6))
        w = w_new

        if not np.isfinite(delta) or delta < eps:
            break

    return w, phi_hat, eff_keep


def fit_gc_loess_per_sample(
    Y: np.ndarray,
    mu: np.ndarray,
    gc: np.ndarray,
    *,
    min_cov: float = 10.0,
    min_mu: float = 1.0,
    frac: float = 0.3,
    it: int = 3,
    min_points: int = 40,
) -> np.ndarray:
    """
    Per-sample LOWESS smoothing of log(Y_sl / μ_sl) as a function of GC content.

    Parameters
    ----------
    Y : (S, L) array
        Observed counts.
    mu : (S, L) array
        Current fitted means.
    gc : (L,) array
        GC content per locus.
    min_cov : float
        Minimum observed coverage to include a locus.
    min_mu : float
        Minimum mean to include a locus.
    frac : float
        LOWESS smoothing span.
    it : int
        Number of robustifying iterations in LOWESS.
    min_points : int
        Minimum loci required to attempt fit for a sample.

    Returns
    -------
    g_hat : (S, L) array
        LOWESS-smoothed log-ratio. Convert to multiplicative factor via exp(g_hat).
    """
    Y = np.asarray(Y, float)
    mu = np.asarray(mu, float)
    gc = np.asarray(gc, float)

    S, L = Y.shape
    g_hat = np.zeros_like(Y, dtype=float)

    for s in range(S):
        Y_s = Y[s, :]
        mu_s = mu[s, :]

        mask = (Y_s >= min_cov) & (mu_s >= min_mu) & np.isfinite(mu_s)
        if mask.sum() < min_points:
            continue

        gc_valid = gc[mask]
        ratio = Y_s[mask] / mu_s[mask]
        log_ratio = np.log(ratio)

        idx = np.argsort(gc_valid)
        x = gc_valid[idx]
        y = log_ratio[idx]

        sm = lowess(y, x, frac=frac, it=it, return_sorted=True)
        x_fit = sm[:, 0]
        y_fit = sm[:, 1]

        g_hat[s, :] = np.interp(gc, x_fit, y_fit)

    return g_hat


# ---------------------------------------------------------------------------
# Matrix construction from StormLoader
# ---------------------------------------------------------------------------

def make_counts_and_observability_matrices(
    storm_loader: "StormLoader",
    sample_type: str = "tumor",
    locus_motif_cutoff: int = FIRST_AC_LOCUS,
    g_min: float | None = None,
) -> Tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    """
    Build (Y, G) matrices for a given sample_type from a StormLoader.

    Parameters
    ----------
    storm_loader : StormLoader
        Loaded storm project.
    sample_type : {"tumor", "blood"}
        Which cohort to build matrices for.
    locus_motif_cutoff : int
        Loci < cutoff -> 'C' (mono), >= cutoff -> 'AC' (di).
    g_min : float or None
        Optional floor for observability.

    Returns
    -------
    Y_SL : (S, L) np.ndarray
        Observed total counts (filled with 1.0 where missing).
    G_SL : pd.DataFrame
        Observability matrix, indexed by patient, columns=locus.
    data_wide : pd.DataFrame
        Wide count table (same index/columns as G_SL).
    """
    sample_type = sample_type.lower()
    if sample_type not in {"tumor", "blood"}:
        raise ValueError("sample_type must be 'tumor' or 'blood'")

    counts = storm_loader.raw_counts_df.xs(sample_type, level="sample_type")["counts"]
    totals = counts.map(lambda counter: sum(counter.values()))
    data_wide = totals.unstack(level="locus").reindex(storm_loader.patient_names)
    raw_counts = counts.reset_index()
    msl_adj = (
        storm_loader.msl_adjustments
        .xs(sample_type, level="sample_type", drop_level=True)
        .reset_index()
        .copy()
    )

    raw_counts["motif"] = np.where(
        raw_counts["locus"] < locus_motif_cutoff, "C", "AC"
    )

    tmp = raw_counts.loc[
        raw_counts["counts"].notnull(),
        ["patient", "locus", "motif", "counts"],
    ].copy()
    tmp["items"] = tmp["counts"].apply(lambda d: list(d.items()))
    tmp = tmp[tmp["items"].map(len) > 0]
    tmp.drop(columns=["counts"], inplace=True)

    df_len = tmp.explode("items", ignore_index=True)
    df_len[["MSL", "n"]] = pd.DataFrame(
        df_len["items"].tolist(), index=df_len.index
    )
    df_len.drop(columns=["items"], inplace=True)

    adj = msl_adj.melt(
        id_vars=["patient", "MSL"],
        value_vars=["mono_norm", "di_norm"],
        var_name="motif",
        value_name="obs",
    )
    adj["motif"] = adj["motif"].map({"mono_norm": "C", "di_norm": "AC"})

    df = df_len.merge(adj, on=["patient", "motif", "MSL"], how="left")

    if g_min is not None:
        df["obs"] = df["obs"].clip(lower=g_min)

    grp = df.groupby(["patient", "locus"], sort=False, observed=True)

    df["n_corr"] = df["n"] / df["obs"]
    sum_n_corr = grp["n_corr"].transform("sum")

    df["pi"] = np.where(sum_n_corr > 0, df["n_corr"] / sum_n_corr, 0.0)
    df["pi_g"] = df["pi"] * df["obs"]

    O_df = grp.agg(O=("pi_g", "sum")).reset_index()

    G_SL = (
        O_df.pivot_table(
            index="patient",
            columns="locus",
            values="O",
            observed=False,
        )
        .reindex(index=data_wide.index)
        .reindex(columns=data_wide.columns)
    )

    Y_SL = data_wide.fillna(1.0).to_numpy()
    G_SL = G_SL.fillna(1.0)

    return Y_SL, G_SL, data_wide


def compute_gc_content(panel_info: pd.DataFrame) -> np.ndarray:
    """
    Compute average GC content per locus from panel flank sequences.

    Parameters
    ----------
    panel_info : pd.DataFrame
        Panel information with '3prime_flank' and '5prime_flank' columns.

    Returns
    -------
    average_gc : np.ndarray
        GC fraction averaged over left and right flanks, per locus.
    """
    def count_gc(seq: str) -> float:
        if not seq or len(seq) == 0:
            return 0.0
        gc_count = seq.count('G') + seq.count('C')
        return gc_count / len(seq)

    left_flank_gc = panel_info['3prime_flank'].apply(count_gc)
    right_flank_gc = panel_info['5prime_flank'].apply(count_gc)
    average_gc = (left_flank_gc + right_flank_gc) / 2.0

    return average_gc.values
