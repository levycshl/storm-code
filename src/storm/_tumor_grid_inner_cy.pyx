# cython: boundscheck=False, wraparound=False, cdivision=True
"""
Cython implementation of _tumor_grid_inner.

Direct translation of the numba @njit kernel in inference.py.
Float32 intermediates, float64 outputs, same as the numba version.

Parallelized over the F (tumor fraction) loop using OpenMP via prange.
"""

import numpy as np
cimport numpy as cnp
from libc.math cimport log, exp, logf
from cython.parallel cimport prange
cimport openmp

cnp.import_array()


cdef void _process_f_slice(
    int f_idx,
    float f_val,
    int K, int N, int P,
    float[:, ::1] blood_slip,
    float[:, :, ::1] tumor_slip,
    float[::1] tumor_factors,
    float[::1] tumor_obs,
    float[::1] log_prior,
    float[::1] log_weights,
    float[::1] p_grid,
    float tumor_cov,
    float eps_floor,
    bint is_hom,
    float obs_g, float obs_r, float obs_total,
    float[:, ::1] base_total,       # (N, K) thread-local
    float[:, ::1] obs_log_base,     # (N, K) thread-local
    float[:, ::1] log_weighted,     # (N, K) thread-local
    double[:, :, ::1] posterior_grid,
    double[:, ::1] log_evidence_grid,
    double[:, :, ::1] log_L_int_grid,
) noexcept nogil:
    """Process one f_idx slice. Called from prange, must be nogil."""

    cdef float p_val, log_p, inv_p, obs_log_p
    cdef float mix0, mix1, mix2, mix_sum
    cdef float w0, w1, w2, w_sum, ratio_val
    cdef float lam0, lam1, lam2, bg, br
    cdef float nll
    cdef double mx, s, v, log_ev
    cdef int p_idx, k, n

    # --- Factored NLL: precompute p-independent terms (float32) ---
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
                ratio_val = mix_sum / w_sum * tumor_cov
            else:
                ratio_val = 0.0

            lam0 = w0 * ratio_val
            lam1 = w1 * ratio_val
            lam2 = w2 * ratio_val

            if is_hom:
                bg = lam0
                br = lam1 + lam2
                base_total[n, k] = bg + br
                obs_log_base[n, k] = (obs_g * logf(bg + eps_floor)
                                      + obs_r * logf(br + eps_floor))
            else:
                base_total[n, k] = lam0 + lam1 + lam2
                obs_log_base[n, k] = (tumor_obs[0] * logf(lam0 + eps_floor)
                                      + tumor_obs[1] * logf(lam1 + eps_floor)
                                      + tumor_obs[2] * logf(lam2 + eps_floor))

    # --- P loop ---
    for p_idx in range(P):
        p_val = p_grid[p_idx]
        log_p = logf(p_val)
        inv_p = 1.0 / p_val
        obs_log_p = obs_total * log_p

        # Build log-weighted likelihoods and logsumexp over K (fused, n-outer)
        for n in range(N):
            for k in range(K):
                nll = (base_total[n, k] * inv_p - obs_log_base[n, k]
                       + obs_log_p - log_prior[n])
                log_weighted[n, k] = log_weights[k] - nll

            # Logsumexp over K for this n -- single-pass, contiguous read along k
            mx = <double>log_weighted[n, 0]
            s = 1.0
            for k in range(1, K):
                v = <double>log_weighted[n, k]
                if v > mx:
                    s = s * exp(mx - v) + 1.0
                    mx = v
                else:
                    s = s + exp(v - mx)
            log_L_int_grid[p_idx, f_idx, n] = log(s) + mx

        # Logsumexp over N for log-evidence (float64) -- single-pass
        mx = log_L_int_grid[p_idx, f_idx, 0]
        s = 1.0
        for n in range(1, N):
            v = log_L_int_grid[p_idx, f_idx, n]
            if v > mx:
                s = s * exp(mx - v) + 1.0
                mx = v
            else:
                s = s + exp(v - mx)
        log_ev = log(s) + mx

        log_evidence_grid[p_idx, f_idx] = log_ev
        for n in range(N):
            posterior_grid[p_idx, f_idx, n] = exp(
                log_L_int_grid[p_idx, f_idx, n] - log_ev
            )


def tumor_grid_inner_cy(
    float[:, ::1] blood_slip,        # (K, 3)
    float[:, :, ::1] tumor_slip,     # (K, N, 3)
    float[::1] tumor_factors,        # (3,)
    float[::1] tumor_obs,            # (3,)
    float[::1] log_prior,            # (N,)
    float[::1] log_weights,          # (K,)
    float[::1] f_grid,               # (F,)
    float[::1] p_grid,               # (P,)
    float tumor_cov,
    float eps_floor,
    bint is_hom,
):
    """Cython version of _tumor_grid_inner. Same signature and semantics."""

    cdef int K = blood_slip.shape[0]
    cdef int N = tumor_slip.shape[1]
    cdef int F = f_grid.shape[0]
    cdef int P = p_grid.shape[0]

    # Output arrays (float64)
    posterior_arr = np.empty((P, F, N), dtype=np.float64)
    log_evidence_arr = np.empty((P, F), dtype=np.float64)
    log_L_int_arr = np.empty((P, F, N), dtype=np.float64)

    cdef double[:, :, ::1] posterior_grid = posterior_arr
    cdef double[:, ::1] log_evidence_grid = log_evidence_arr
    cdef double[:, :, ::1] log_L_int_grid = log_L_int_arr

    # Per-thread temp arrays: (num_threads, N, K) so each thread gets its own slice
    cdef int num_threads = openmp.omp_get_max_threads()
    base_total_arr = np.empty((num_threads, N, K), dtype=np.float32)
    obs_log_base_arr = np.empty((num_threads, N, K), dtype=np.float32)
    log_weighted_arr = np.empty((num_threads, N, K), dtype=np.float32)

    cdef float[:, :, ::1] base_total_all = base_total_arr
    cdef float[:, :, ::1] obs_log_base_all = obs_log_base_arr
    cdef float[:, :, ::1] log_weighted_all = log_weighted_arr

    # Precompute obs sums
    cdef float obs_g, obs_r, obs_total
    if is_hom:
        obs_g = tumor_obs[0]
        obs_r = tumor_obs[1] + tumor_obs[2]
        obs_total = obs_g + obs_r
    else:
        obs_g = 0.0
        obs_r = 0.0
        obs_total = tumor_obs[0] + tumor_obs[1] + tumor_obs[2]

    cdef int f_idx, tid

    for f_idx in prange(F, nogil=True, schedule='static'):
        tid = openmp.omp_get_thread_num()
        _process_f_slice(
            f_idx, f_grid[f_idx],
            K, N, P,
            blood_slip, tumor_slip, tumor_factors, tumor_obs,
            log_prior, log_weights, p_grid,
            tumor_cov, eps_floor, is_hom,
            obs_g, obs_r, obs_total,
            base_total_all[tid], obs_log_base_all[tid], log_weighted_all[tid],
            posterior_grid, log_evidence_grid, log_L_int_grid,
        )

    return posterior_arr, log_evidence_arr, log_L_int_arr
