"""Estimate the slippage parameter from blood observations."""


from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp
from scipy.stats import beta as beta_dist

from storm.inference import LocusModelInputs, make_slippage_kernel


@dataclass
class EpsilonPosterior:
    """
    Posterior distribution over epsilon (slippage parameter).

    Attributes
    ----------
    eps_grid : np.ndarray
        Grid of epsilon values, shape (n_grid,).
    weights : np.ndarray
        Posterior weights (normalized, sum to 1), shape (n_grid,).
    log_weights : np.ndarray
        Log of posterior weights, shape (n_grid,).
    beta_alpha : float
        Alpha parameter of the Beta distribution fit to adjusted R-fraction.
    beta_beta : float
        Beta parameter of the Beta distribution fit to adjusted R-fraction.
    eps_lower : float
        Lower bound of epsilon support (from Beta quantile).
    eps_upper : float
        Upper bound of epsilon support (from Beta quantile).
    """

    eps_grid: np.ndarray
    weights: np.ndarray
    log_weights: np.ndarray
    beta_alpha: float
    beta_beta: float
    eps_lower: float
    eps_upper: float

    @property
    def map_estimate(self) -> float:
        """Maximum a posteriori estimate of epsilon."""
        return float(self.eps_grid[np.argmax(self.weights)])

    @property
    def mean_estimate(self) -> float:
        """Posterior mean of epsilon."""
        return float(np.sum(self.eps_grid * self.weights))


def compute_epsilon_posterior_from_blood(
    inputs: LocusModelInputs,
    neff: float = 2.0,
    n_grid: int = 100,
    boundary_quantile: float = 1e-3,
    eps_floor: float = 1e-12,
) -> EpsilonPosterior:
    """
    Compute the posterior distribution over epsilon from blood observations.

    Beta quantiles of the observability-corrected non-germline fraction
    set the integration bounds. For homozygotes the fraction equals epsilon.
    For heterozygotes it equals epsilon * neff / (neff + 1).
    Poisson likelihoods determine the weights within those bounds.

    Parameters
    ----------
    inputs : LocusModelInputs
        Blood counts, observability factors, expected coverage and genotype log-likelihood ratio.
    neff : float
        Effective R-state width for the slippage kernel.
    n_grid : int
        Number of epsilon grid points.
    boundary_quantile : float
        Quantile for Beta distribution bounds (e.g., 1e-3 for 99.8% interval).
    eps_floor : float
        Small value to prevent log(0).

    Returns
    -------
    EpsilonPosterior
        Posterior distribution over epsilon.
    """
    blood_obs = inputs.obs_blood
    blood_factors = inputs.fvec_blood
    blood_cov = inputs.expected_coverage_blood

    is_hom = inputs.blood_llr < 0
    if is_hom:
        blood_copy = np.asarray([2, 0, 0], dtype=int)
        gslice, rslice = slice(0, 1), slice(1, 3)
    else:
        blood_copy = np.asarray([1, 1, 0], dtype=int)
        gslice, rslice = slice(0, 2), slice(2, 3)

    # Correct observability while preserving the total blood count.
    adjusted_blood = blood_obs / blood_factors
    if blood_obs.sum() == 0:
        # With no blood reads the posterior is undefined and the locus cannot vote.
        adjusted_blood.fill(np.nan)
    else:
        adjusted_blood = adjusted_blood / adjusted_blood.sum() * blood_obs.sum()
    adj_g = adjusted_blood[gslice].sum()
    adj_r = adjusted_blood[rslice].sum()
    beta_alpha = 1.0 + adj_r
    beta_beta = 1.0 + adj_g

    fraction_lower = float(beta_dist.ppf(boundary_quantile, beta_alpha, beta_beta))
    fraction_upper = float(beta_dist.ppf(1.0 - boundary_quantile, beta_alpha, beta_beta))
    if not is_hom:
        conversion_factor = (neff + 1.0) / neff
        fraction_lower *= conversion_factor
        fraction_upper *= conversion_factor
    eps_lower = max(fraction_lower, 1e-6)
    eps_upper = min(fraction_upper, 0.5)
    if eps_lower >= eps_upper:
        # The Beta quantiles only choose the integration window. If scaling
        # pushes it past the 0.5 cap, integrate the full allowed domain instead
        # of building a reversed grid.
        eps_lower, eps_upper = 1e-6, 0.5

    eps_grid = np.linspace(eps_lower, eps_upper, n_grid)

    blood_ploidy = 2.0  # assume diploid blood
    blood_templates_per_copy = blood_cov / blood_ploidy

    # Vectorized: build all K slippage kernels at once
    slip_kernels = make_slippage_kernel(eps_grid, neff=neff)  # (K, 3, 3)

    # Apply slippage to blood copy state: blood_copy (3,) @ kernels (K, 3, 3) -> (K, 3)
    blood_slip = np.einsum("j,kjl->kl", blood_copy.astype(float), slip_kernels)

    # Apply observability factors and renormalize to copy space
    weighted_blood = blood_slip * blood_factors[None, :]  # (K, 3)
    w_sum = weighted_blood.sum(axis=1, keepdims=True)  # (K, 1)
    weighted_blood_rescaled = weighted_blood / w_sum * blood_ploidy  # (K, 3)

    # Convert to expected counts
    expected_blood = weighted_blood_rescaled * blood_templates_per_copy  # (K, 3)

    if is_hom:
        exp_g = expected_blood[:, gslice].sum(axis=1)  # (K,)
        exp_r = expected_blood[:, rslice].sum(axis=1)  # (K,)
        obs_g = blood_obs[gslice].sum()
        obs_r = blood_obs[rslice].sum()
        nlls = (exp_g - obs_g * np.log(exp_g + eps_floor) +
                exp_r - obs_r * np.log(exp_r + eps_floor))  # (K,)
    else:
        nlls = np.sum(
            expected_blood - blood_obs[None, :] * np.log(expected_blood + eps_floor),
            axis=1,
        )  # (K,)

    # Convert to log-likelihood and normalize using logsumexp
    log_L = -nlls
    log_normalizer = logsumexp(log_L)
    log_weights = log_L - log_normalizer
    weights = np.exp(log_weights)

    return EpsilonPosterior(
        eps_grid=eps_grid,
        weights=weights,
        log_weights=log_weights,
        beta_alpha=beta_alpha,
        beta_beta=beta_beta,
        eps_lower=eps_lower,
        eps_upper=eps_upper,
    )
