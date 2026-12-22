"""Derive dilution detection limits and scaling fits."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from storm.dilution.constants import MEMBERSHIP_STATUS, REFERENCE_SETTING
from storm.dilution.io import read_dense_grid
from storm.paper_constants import LOD_LEVEL, SCALING_FIT_FLOOR


# ==============================================================================
# Constants
# ==============================================================================

REFERENCE_PRODUCT = REFERENCE_SETTING[0] * REFERENCE_SETTING[1]
EXAMPLE_BIOPSIES = ("B53", "B45")          # Figure 4a and 4b example biopsies
SETTING_KEY = ["n_loci", "n_molecules"]
CELL_SETTING_KEY = ["biopsy", "n_loci", "n_molecules"]
LIMIT_RATE_COLUMNS = {"OR": "p_detected_or", "R": "p_sum_detect_R", "R2": "p_sum_detect_R2",
                      "classified_msih": "p_classified_msih", "classified_mss": "p_classified_mss"}
DENSE_MERGE_COLUMNS = ["biopsy", "n_loci", "n_molecules", "tumor_fraction", "p_detected_or", "p_sum", "p_count",
                       "p_classified_msih", "p_classified_mss"]
LOCI_DEPTH_GROUPS = ("msih", "sum", "count")
LOCI_DEPTH_ENDPOINTS = {"detection": "OR", "classification": "CL"}
SCALING_MEASURES = ["R", "R2", "OR", "classified_msih", "classified_mss"]
SHIFT_SHARE_COLUMNS = {"native_rate": "share_shifted", "c_rate": "c_rate"}
NO_LIMIT_AT_CEILING = "90% OR threshold unreached at native-fraction ceiling"
NO_LIMIT_ON_LADDER = "90% OR threshold unreached on available ladder"
NATIVE_RATE_SCALING_EXPONENT = 1.17  # Fixed R-limit exponent for the native shift share.
C_RATE_SCALING_EXPONENT = 1.22       # Fixed R-limit exponent for the C-normalized shift rate.


# ==============================================================================
# LoD90
# ==============================================================================

def interpolate_lod90(fractions, rates) -> float:
    """
    First crossing of 90% on a fraction ladder, log10-linear between positive rungs.

    Parameters
    ----------
    fractions, rates : arrays
        One rate per fraction (any order).

    Returns
    -------
    float
        The lowest fraction if it already reaches 90%, infinity if unreached,
        or NaN if interpolation would require the logarithm of zero.
    """
    f, p = np.asarray(fractions, float), np.asarray(rates, float)
    order = np.argsort(f)
    f, p = f[order], p[order]
    hit = np.flatnonzero(p >= LOD_LEVEL)
    if not len(hit):
        return np.inf
    i = hit[0]
    if i == 0:
        return f[0]
    if f[i - 1] == 0:
        return np.nan
    lo, hi = np.log10(f[i - 1]), np.log10(f[i])
    return 10 ** (lo + (LOD_LEVEL - p[i - 1]) / (p[i] - p[i - 1]) * (hi - lo))


def _lod90_of_rows(rows: pd.DataFrame, column: str) -> float:
    rows = rows[rows.tumor_fraction > 0].sort_values("tumor_fraction")
    return interpolate_lod90(rows.tumor_fraction.to_numpy(), rows[column].to_numpy())


# ==============================================================================
# Grid limits
# ==============================================================================

def compute_limits_and_group_medians(grid: pd.DataFrame):
    """
    Per-biopsy limits, group medians and per-setting misclassification / null rates.

    Parameters
    ----------
    grid : DataFrame
        dilution_grid cells.

    Returns
    -------
    (DataFrame, DataFrame, DataFrame)
        Per-biopsy limits, group medians per setting, and misclassification / null rates per setting.
    """
    rows = []
    for (b, cat, grp, n, d), df in grid.groupby(["biopsy", "category", "grp"] + SETTING_KEY):
        r = dict(biopsy=b, category=cat, grp=grp, n_loci=n, n_molecules=d)
        r.update({k: _lod90_of_rows(df, c) for k, c in LIMIT_RATE_COLUMNS.items()})
        rows.append(r)
    limits = pd.DataFrame(rows)
    for k in LIMIT_RATE_COLUMNS:
        limits[f"{k}_reached"] = np.isfinite(limits[k])
    limits = limits.sort_values(["biopsy", "n_loci", "n_molecules"]).reset_index(drop=True)
    by_group = limits.groupby(["grp"] + SETTING_KEY)
    medians = by_group[list(LIMIT_RATE_COLUMNS)].median()
    reached = by_group[list(LIMIT_RATE_COLUMNS)].agg(lambda x: int(np.isfinite(x).sum())).add_suffix("_reached")
    group_medians = medians.join(reached).reset_index()
    group_medians.insert(3, "product", group_medians.n_loci * group_medians.n_molecules)
    rows = []
    for (n, d), s in grid.groupby(SETTING_KEY):
        t = s[s.tumor_fraction > 0]
        null = s[s.tumor_fraction == 0]
        mss = t[t.grp == "MSS"]
        msih = t[t.grp == "MSI-H"]
        rows.append(dict(n_loci=n, n_molecules=d,
                         mss_classified_msih_pooled_max=mss.groupby("tumor_fraction").p_classified_msih.mean().max(),
                         mss_classified_msih_max=mss.p_classified_msih.max(),
                         pole_classified_msih_max=mss[mss.category == "POLE"].p_classified_msih.max(),
                         mss_nonpole_classified_msih_max=mss[mss.category != "POLE"].p_classified_msih.max(),
                         msih_classified_mss_pooled_max=msih.groupby("tumor_fraction").p_classified_mss.mean().max(),
                         msih_classified_mss_max=msih.p_classified_mss.max(),
                         null_OR_rate=null.p_detected_or.mean(), null_rate_only_rate=null.p_rate_only.mean(),
                         null_R_rate=null.p_sum_detect_R.mean(), null_R2_rate=null.p_sum_detect_R2.mean(),
                         null_classified_msih_rate=null.p_classified_msih.mean(),
                         null_classified_mss_rate=null.p_classified_mss.mean()))
    return limits, group_medians, pd.DataFrame(rows)


def compute_grid_limits(root) -> dict:
    """
    Grid limits, group medians, misclassification and null calibration tables.

    Parameters
    ----------
    root : path
        Reads intermediate/dilution_grid.csv.gz and dilution_grid_members.csv.

    Returns
    -------
    dict
        Relative path -> (table, float format).
    """
    root = Path(root)
    grid = pd.read_csv(root / "intermediate/dilution_grid.csv.gz")
    members = pd.read_csv(root / "intermediate/dilution_grid_members.csv")
    if set(grid.biopsy) != set(members.biopsy):
        raise ValueError("grid biopsies differ from dilution_grid_members")
    n = grid.n_draws.to_numpy(float)
    if not all(np.all(np.abs(grid[c].to_numpy(float) * n - np.rint(grid[c].to_numpy(float) * n)) < 1e-4)
               for c in LIMIT_RATE_COLUMNS.values()):
        raise ValueError("per-cell rates are not whole counts of n_draws")
    limits, group_medians, misclassification = compute_limits_and_group_medians(grid)
    f0 = members.set_index("biopsy").f0
    limits["grid_member"] = True
    limits["membership_status"] = MEMBERSHIP_STATUS
    highest = grid[grid.tumor_fraction > 0].groupby(["biopsy"] + SETTING_KEY).tumor_fraction.max()
    limits["max_simulated_fraction"] = [highest.loc[(r.biopsy, r.n_loci, r.n_molecules)]
                                        for r in limits.itertuples(index=False)]
    limits["native_ceiling_reached"] = np.isclose(limits.max_simulated_fraction, limits.biopsy.map(f0),
                                                  rtol=0, atol=1e-12)
    limits["OR_no_limit_reason"] = np.where(np.isfinite(limits.OR), "", np.where(
        limits.native_ceiling_reached, NO_LIMIT_AT_CEILING, NO_LIMIT_ON_LADDER))
    null = grid[grid.tumor_fraction.eq(0)][["biopsy", "n_loci", "n_molecules", "p_sum_detect_R", "p_count_detect_R",
                                            "p_detected_or", "p_rate_only", "n_draws"]].rename(columns={
        "n_molecules": "depth", "p_sum_detect_R": "p_sum_false", "p_count_detect_R": "p_count_false",
        "p_detected_or": "p_or_false", "p_rate_only": "p_rate_only_false", "n_draws": "n_null_samples"})
    null = null[["biopsy", "n_loci", "depth", "n_null_samples", "p_sum_false", "p_count_false", "p_or_false",
                 "p_rate_only_false"]].sort_values(["biopsy", "n_loci", "depth"]).reset_index(drop=True)
    return {"intermediate/detection_limits_grid_ladder.csv": (limits, "%.12g"),
            "figures/s8_measurement_limits.csv": (group_medians, "%.12g"),
            "intermediate/misclassification_by_panel.csv": (misclassification, "%.12g"),
            "intermediate/null_calibration_by_cell.csv": (null, "%.12g")}


# ==============================================================================
# 600 x 300 limits and display tables
# ==============================================================================

def _winner(sum_limit: float, count_limit: float) -> str:
    """Test with the lower limit: "sum", "count", "tie", or "none" when neither is reached."""
    if np.isinf(sum_limit) and np.isinf(count_limit):
        return "none"
    return "sum" if sum_limit < count_limit else "count" if count_limit < sum_limit else "tie"


def reference_limits_table(curves: pd.DataFrame, members: pd.DataFrame) -> pd.DataFrame:
    """Per-biopsy 600 x 300 limits (sum, count, OR, R2 sum, classification) from the curves."""
    c = curves[(curves.n_loci == REFERENCE_SETTING[0]) & (curves.depth == REFERENCE_SETTING[1])
               & curves.fraction_set.eq("ladder")]
    m = members.set_index("biopsy")
    rows = []
    for b, g in c.groupby("biopsy"):
        s = {k: float(_lod90_of_rows(g, col)) for k, col in (
            ("sum", "p_sum_detect"), ("count", "p_count_detect"), ("or", "p_detected_or"),
            ("sum_r2", "p_sum_detect_r2"), ("classified_msih", "p_classified_msih"),
            ("classified_mss", "p_classified_mss"))}
        best = min(s["sum"], s["count"])
        positive = g[g.tumor_fraction > 0].sort_values("tumor_fraction")
        highest = float(positive.tumor_fraction.max())
        ceiling = bool(abs(highest - float(g.f0.iloc[0])) <= 1e-12)
        rows.append(dict(
            biopsy=b, molecular_group=g.molecular_group.iloc[0], pole_variant=bool(g.pole_variant.iloc[0]),
            grid_member=bool(m.loc[b, "grid_member"]), membership_status=MEMBERSHIP_STATUS, f0=float(g.f0.iloc[0]),
            max_simulated_fraction=highest, native_ceiling_reached=ceiling,
            lower_ladder_censored_or=bool(positive.iloc[0].p_detected_or >= LOD_LEVEL),
            c_shift_rate=float(m.loc[b, "c_rate"]), sim_shift_share=float(m.loc[b, "share_shifted"]),
            n_panel_loci=int(m.loc[b, "n_restricted_loci"]),
            limit_sum=s["sum"], reached_sum=np.isfinite(s["sum"]), limit_count=s["count"],
            reached_count=np.isfinite(s["count"]), limit_best=best, reached_best=np.isfinite(best),
            winner=_winner(s["sum"], s["count"]), limit_sum_r2=s["sum_r2"], reached_sum_r2=np.isfinite(s["sum_r2"]),
            limit_classified_msih=s["classified_msih"], reached_classified_msih=np.isfinite(s["classified_msih"]),
            limit_classified_mss=s["classified_mss"], reached_classified_mss=np.isfinite(s["classified_mss"]),
            no_limit_reason="" if np.isfinite(s["or"]) else (NO_LIMIT_AT_CEILING if ceiling else NO_LIMIT_ON_LADDER),
            limit_or=s["or"], reached_or=np.isfinite(s["or"])))
    return pd.DataFrame(rows).sort_values("biopsy").reset_index(drop=True)


def example_curves_table(curves: pd.DataFrame, limits: pd.DataFrame) -> pd.DataFrame:
    """Optional check of the two Figure 4 examples using only the original fraction ladder."""
    by_biopsy = limits.set_index("biopsy")
    parts = []
    for panel, b in zip(("a", "b"), EXAMPLE_BIOPSIES):
        lim = by_biopsy.loc[b]
        g = curves[(curves.biopsy == b) & curves.tumor_fraction.gt(0) & (curves.n_loci == REFERENCE_SETTING[0])
                   & (curves.depth == REFERENCE_SETTING[1])
                   & curves.fraction_set.eq("ladder")].sort_values("tumor_fraction").copy()
        g.insert(0, "panel", panel)
        for k in ("limit_sum", "limit_count", "limit_best", "winner", "limit_or", "reached_or"):
            g[k] = lim[k]

        def label(v):
            return f"{v*100:.2f}%" if v < .01 else f"{v*100:.1f}%"
        g["key_label_sum"], g["key_label_count"] = label(lim.limit_sum), label(lim.limit_count)
        parts.append(g[["panel", "biopsy", "molecular_group", "grid_member", "membership_status", "tumor_fraction",
                        "p_sum_detect", "p_count_detect", "limit_sum", "limit_count", "limit_best", "winner",
                        "key_label_sum", "key_label_count", "p_detected_or", "p_rate_only", "limit_or", "reached_or"]])
    return pd.concat(parts, ignore_index=True)


def compute_reference_limits(root, *, include_examples: bool = False) -> dict:
    """
    600 x 300 limits before merging the additional simulated fractions.

    Parameters
    ----------
    root : path
        Reads intermediate/dilution_curves_600x300.csv and dilution_grid_members.csv.
    include_examples : bool
        Export the two ladder-only example curves for comparison with the refined curves.

    Returns
    -------
    dict
        Relative path -> (table, float format).
    """
    root = Path(root)
    curves = pd.read_csv(root / "intermediate/dilution_curves_600x300.csv")
    members = pd.read_csv(root / "intermediate/dilution_grid_members.csv")
    limits = reference_limits_table(curves, members)
    if set(limits.biopsy) != set(members.biopsy):
        raise ValueError("600 x 300 limits do not cover the grid members")
    tables = {"intermediate/detection_limits_600x300_ladder.csv": (limits, "%.12g")}
    if include_examples:
        tables["figures/fig4ab_example_curves.csv"] = (example_curves_table(curves, limits), "%.12g")
    return tables


def limits_figure_table(limits: pd.DataFrame) -> pd.DataFrame:
    """Figure 4c table: best limit, winner marker and OR limit per biopsy."""
    c = limits[["biopsy", "molecular_group", "pole_variant", "grid_member", "membership_status", "c_shift_rate",
                "limit_best", "reached_best", "winner", "limit_or", "reached_or"]].copy()
    c["plotted"] = c.reached_best
    c["marker"] = np.select([c.winner.eq("sum"), c.winner.eq("count")], ["circle", "square"], "none")
    c["emphasis"] = MEMBERSHIP_STATUS
    c["plotted_or"] = c.reached_or
    return c[["biopsy", "molecular_group", "pole_variant", "grid_member", "membership_status", "c_shift_rate",
              "limit_best", "reached_best", "winner", "plotted", "marker", "emphasis", "limit_or", "reached_or",
              "plotted_or"]]


def build_limits_figure_table(root) -> dict:
    """Figure 4c table from the dense-merged 600 x 300 limits (run after `merge_dense_limits`)."""
    limits = pd.read_csv(Path(root) / "intermediate/detection_limits_600x300.csv", float_precision="round_trip")
    return {"figures/fig4c_limits.csv": (limits_figure_table(limits), "%.12g")}


# ==============================================================================
# Dense-merged limits
# ==============================================================================

def _set_limit_metadata(table, maxima, native, reached, reason):
    """Describe the same simulated fractions used for the final OR limits."""
    table["max_simulated_fraction"] = maxima
    # The supplied dense cells store native fractions rounded down to six decimals.
    at_native = (np.isclose(maxima, native, rtol=0, atol=1e-12)
                 | np.isclose(maxima, np.floor(native * 1e6) / 1e6, rtol=0, atol=1e-12))
    table["native_ceiling_reached"] = at_native
    table[reason] = np.where(reached, "", np.where(at_native, NO_LIMIT_AT_CEILING, NO_LIMIT_ON_LADDER))


def merge_dense_limits(root) -> dict:
    """
    Limits from every simulated rate: grid cells (f > 0) plus dense cells.

    Replaces OR, sum and classification limits (and their reached flags) in the grid-only limit
    tables. The maxima, native ceiling flags and reasons for missing OR limits use the
    combined cells. R2 remains a grid-only diagnostic.

    Parameters
    ----------
    root : path
        Reads dilution_grid, the dense cells, the grid-only limit tables and members.

    Returns
    -------
    dict
        Relative path -> (table, None).
    """
    root = Path(root)
    grid_cells = pd.read_csv(root / "intermediate/dilution_grid.csv.gz")
    grid_cells = grid_cells[grid_cells.tumor_fraction > 0].rename(
        columns={"p_sum_detect_R": "p_sum", "p_count_detect_R": "p_count"})
    dense = read_dense_grid(root, low_memory=False).rename(columns={"p_sum_detect": "p_sum",
                                                                    "p_count_detect": "p_count"})
    rates = pd.concat([grid_cells[DENSE_MERGE_COLUMNS], dense[DENSE_MERGE_COLUMNS]], ignore_index=True)
    if rates.duplicated(CELL_SETTING_KEY + ["tumor_fraction"]).any():
        raise ValueError("a dense cell repeats a grid cell")
    rows = []
    for (b, n, d), s in rates.groupby(CELL_SETTING_KEY):
        f = s.tumor_fraction.to_numpy(float)
        rows.append(dict(biopsy=b, n_loci=n, n_molecules=d, **{k: interpolate_lod90(f, s[c].to_numpy(float))
                                                                 for k, c in (("OR", "p_detected_or"), ("R", "p_sum"),
                                                                              ("COUNT", "p_count"),
                                                                              ("classified_msih", "p_classified_msih"),
                                                                              ("classified_mss", "p_classified_mss"))}))
    merged = pd.DataFrame(rows).set_index(CELL_SETTING_KEY)
    grid_limits = pd.read_csv(root / "intermediate/detection_limits_grid_ladder.csv", float_precision="round_trip")
    key = list(zip(grid_limits.biopsy, grid_limits.n_loci, grid_limits.n_molecules))
    for col in ("OR", "R", "classified_msih", "classified_mss"):
        grid_limits[col] = merged.loc[key, col].to_numpy()
        grid_limits[f"{col}_reached"] = np.isfinite(grid_limits[col])
    members = pd.read_csv(root / "intermediate/dilution_grid_members.csv").set_index("biopsy")
    maxima = rates.groupby(CELL_SETTING_KEY).tumor_fraction.max()
    _set_limit_metadata(grid_limits, maxima.loc[key].to_numpy(), grid_limits.biopsy.map(members.f0),
                        grid_limits.OR_reached, "OR_no_limit_reason")
    ref = pd.read_csv(root / "intermediate/detection_limits_600x300_ladder.csv", float_precision="round_trip")
    at_ref = merged.xs(REFERENCE_SETTING, level=["n_loci", "n_molecules"]).loc[ref.biopsy]
    ref["limit_or"], ref["limit_sum"], ref["limit_count"] = at_ref.OR.to_numpy(), at_ref.R.to_numpy(), at_ref.COUNT.to_numpy()
    ref["limit_best"] = np.minimum(ref.limit_sum, ref.limit_count)
    ref["winner"] = [_winner(sum_limit, count_limit) for sum_limit, count_limit in zip(ref.limit_sum, ref.limit_count)]
    ref["limit_classified_msih"] = at_ref.classified_msih.to_numpy()
    ref["limit_classified_mss"] = at_ref.classified_mss.to_numpy()
    for lim, flag in (("limit_or", "reached_or"), ("limit_sum", "reached_sum"), ("limit_count", "reached_count"),
                      ("limit_best", "reached_best"), ("limit_classified_msih", "reached_classified_msih"),
                      ("limit_classified_mss", "reached_classified_mss")):
        ref[flag] = np.isfinite(ref[lim])
    ref_maxima = maxima.xs(REFERENCE_SETTING, level=SETTING_KEY).loc[ref.biopsy]
    _set_limit_metadata(ref, ref_maxima.to_numpy(), ref.f0, ref.reached_or, "no_limit_reason")
    group = members.grp
    all_settings = merged.reset_index()
    all_settings.insert(1, "grp", all_settings.biopsy.map(group).to_numpy())
    for col in ("OR", "R", "COUNT", "classified_msih", "classified_mss"):
        all_settings[f"{col}_reached"] = np.isfinite(all_settings[col])
    all_settings = all_settings.sort_values(CELL_SETTING_KEY, ignore_index=True)
    return {"intermediate/detection_limits_grid.csv": (grid_limits, None),
            "intermediate/detection_limits_600x300.csv": (ref, None),
            "intermediate/detection_limits_grid_all_settings.csv": (all_settings, None)}


# ==============================================================================
# Loci / depth exponents
# ==============================================================================

def loci_depth_groups(limits: pd.DataFrame, winners: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Classification limit per biopsy and the fixed MSI-H / MSS sum-led / MSS rate-led groups."""
    g = limits.copy()
    if winners.biopsy.duplicated().any() or g.duplicated(CELL_SETTING_KEY).any():
        raise ValueError("duplicate keys in loci/depth inputs")
    g["CL"] = np.where(g.grp.eq("MSI-H"), g.classified_msih, g.classified_mss)
    g["winner"] = g.biopsy.map(winners.set_index("biopsy").winner)
    if g.winner.isna().any():
        raise ValueError("all-settings biopsy missing from dense winners")
    groups = {"msih": g.grp.eq("MSI-H"), "sum": g.grp.eq("MSS") & g.winner.eq("sum"),
              "count": g.grp.eq("MSS") & g.winner.eq("count")}
    return g, groups


def loci_depth_fits(limits: pd.DataFrame, groups: dict) -> list[dict]:
    """
    Unweighted log10 OLS of the group-median limits per setting on log10 loci and log10 depth.

    Infinite biopsy limits stay in the medians; only nonfinite medians leave the fit.

    Parameters
    ----------
    limits : DataFrame
        Per-biopsy limits with the classification limit CL (:func:`loci_depth_groups`).
    groups : dict
        Row mask per group (msih, sum, count).

    Returns
    -------
    list of dict
        One row per endpoint and group: endpoint, group, b_loci, b_depth, n_finite.
    """
    rows = []
    for group in LOCI_DEPTH_GROUPS:
        for endpoint, col in LOCI_DEPTH_ENDPOINTS.items():
            m = limits[groups[group]].groupby(SETTING_KEY)[col].median()
            finite = m[np.isfinite(m)]
            if len(finite) < 3 or (finite <= 0).any():
                raise ValueError(f"{endpoint}/{group}: need at least three positive finite medians")
            X = np.column_stack([np.ones(len(finite)), np.log10(finite.index.get_level_values(0)),
                                 np.log10(finite.index.get_level_values(1))])
            if np.linalg.matrix_rank(X) != 3:
                raise ValueError(f"{endpoint}/{group}: loci/depth design is rank deficient")
            coef = np.linalg.lstsq(X, np.log10(finite.to_numpy()), rcond=None)[0]
            rows.append(dict(endpoint=endpoint, group=group, b_loci=float(coef[1]), b_depth=float(coef[2]),
                             n_finite=int(len(finite))))
    return rows


def fit_loci_depth_exponents(root) -> dict:
    """Supplementary loci/depth exponents from every simulated setting (dense 600 x 300 winners fix MSS groups)."""
    root = Path(root)
    limits = pd.read_csv(root / "intermediate/detection_limits_grid_all_settings.csv", float_precision="round_trip")
    winners = pd.read_csv(root / "intermediate/detection_limits_600x300.csv", float_precision="round_trip")
    g, groups = loci_depth_groups(limits, winners)
    return {"figures/s_loci_depth_fits.csv": (pd.DataFrame(loci_depth_fits(g, groups)), None)}


# ==============================================================================
# Scaling rules
# ==============================================================================

def _least_squares(X, y):
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    return b, y - X @ b


def _residual_factors(res):
    return float(np.exp(np.sqrt(np.mean(res ** 2)))), float(np.exp(np.quantile(np.abs(res), .9)))


def fit_group_median_scaling(group_medians: pd.DataFrame, floor: float = SCALING_FIT_FLOOR) -> pd.DataFrame:
    """Log-log fits of group-median limits on loci and depth (and on their product)."""
    rows = []
    for k in SCALING_MEASURES:
        for g, m in group_medians.groupby("grp"):
            fin = np.isfinite(m[k]) & (m[k] > floor * 1.0001)
            if fin.sum() < 3:
                continue
            X = np.c_[np.ones(fin.sum()), np.log(m.n_loci[fin]), np.log(m.n_molecules[fin])]
            y = np.log(m[k][fin])
            b, _ = _least_squares(X, y)
            pred = X @ b
            Xp = np.c_[np.ones(fin.sum()), np.log(m.n_loci[fin] * m.n_molecules[fin])]
            bp, _ = _least_squares(Xp, y)
            rows.append(dict(measure=k, group=g, cells=int(fin.sum()), exp_loci=b[1], exp_depth=b[2], exp_product=bp[1],
                             max_abs_resid_pct=float(np.max(np.abs(np.exp(y - pred) - 1)) * 100),
                             product_fit_max_resid_pct=float(np.max(np.abs(np.exp(y - Xp @ bp) - 1)) * 100)))
    return pd.DataFrame(rows)


def fit_pair_scaling(limits: pd.DataFrame, members: pd.DataFrame) -> pd.DataFrame:
    """Biopsy x setting fits of limits on loci, depth and the biopsy's shift share."""
    rows = []
    for sd, col in SHIFT_SHARE_COLUMNS.items():
        for k in SCALING_MEASURES:
            for g in ["all", "MSI-H", "MSS"]:
                x = limits[np.isfinite(limits[k]) & (limits[k] > 0)].copy()
                if g != "all":
                    x = x[x.grp == g]
                if len(x) < 8:
                    continue
                s = x.biopsy.map(members[col])
                y = np.log(x[k])
                ln, ld = np.log(x.n_loci), np.log(x.n_molecules)
                b, res = _least_squares(np.c_[np.ones(len(x)), ln, ld, np.log(s)], y)
                bp, _ = _least_squares(np.c_[np.ones(len(x)), ln + ld, np.log(s)], y)
                rms, p90 = _residual_factors(res)
                rows.append(dict(fit="pairs_free", measure=k, group=g, share_definition=sd, n=len(x), exp_loci=b[1],
                                 exp_depth=b[2], exp_product=bp[1], exp_share=b[3], exp_share_product_fit=bp[2],
                                 intercept_ln=b[0], r2=1 - res.var() / y.var(), rms_resid_factor=rms,
                                 p90_resid_factor=p90, constant=np.nan))
    for measure in ["R", "OR"]:
        exponents = [("native_rate", "share_shifted", NATIVE_RATE_SCALING_EXPONENT),
                     ("native_rate", "share_shifted", 1.0),
                     ("c_rate", "c_rate", C_RATE_SCALING_EXPONENT), ("c_rate", "c_rate", 1.0)]
        if measure == "OR":
            exponents = []
            finite = limits[np.isfinite(limits.OR) & (limits.OR > 0)]
            for sd, col in SHIFT_SHARE_COLUMNS.items():
                share = finite.biopsy.map(members[col])
                adjusted = finite.OR * np.sqrt(finite.n_loci * finite.n_molecules / REFERENCE_PRODUCT)
                exponent = -float(np.polyfit(np.log(share), np.log(adjusted), 1)[0])
                exponents.extend([(sd, col, exponent), (sd, col, 1.0)])
        for sd, col, e in exponents:
            for g in ["all", "MSI-H", "MSS"]:
                x = limits[np.isfinite(limits[measure]) & (limits[measure] > 0)].copy()
                if g != "all":
                    x = x[x.grp == g]
                share = x.biopsy.map(members[col])
                z = np.log(x[measure] * share ** e * np.sqrt(x.n_loci * x.n_molecules))
                res = z - z.mean()
                rms, p90 = _residual_factors(res)
                rows.append(dict(fit="pairs_fixed_form", measure=measure, group=g, share_definition=sd, n=len(x),
                                 exp_loci=-0.5, exp_depth=-0.5, exp_product=-0.5, exp_share=-e, exp_share_product_fit=-e,
                                 intercept_ln=np.nan, r2=1 - res.var() / np.log(x[measure]).var(),
                                 rms_resid_factor=rms, p90_resid_factor=p90, constant=float(np.exp(z.mean()))))
        for sd, col in SHIFT_SHARE_COLUMNS.items():
            x = limits[np.isfinite(limits[measure]) & (limits[measure] > 0)].copy()
            share = x.biopsy.map(members[col])
            adj = x[measure] * np.sqrt(x.n_loci * x.n_molecules / REFERENCE_PRODUCT)
            coef = np.polyfit(np.log(share), np.log(adj), 1)
            res = np.log(adj) - np.polyval(coef, np.log(share))
            rms, p90 = _residual_factors(res)
            rows.append(dict(fit="pairs_adjusted_slope", measure=measure, group="all", share_definition=sd, n=len(x),
                             exp_loci=-0.5, exp_depth=-0.5, exp_product=-0.5, exp_share=coef[0],
                             exp_share_product_fit=coef[0], intercept_ln=coef[1], r2=1 - res.var() / np.log(adj).var(),
                             rms_resid_factor=rms, p90_resid_factor=p90, constant=np.nan))
    return pd.DataFrame(rows)


def limit_vs_shift_rate_tables(limits: pd.DataFrame, members: pd.DataFrame, measure: str = "OR"):
    """Reached limits adjusted to 600 x 300 against the shift share: per pair and per biopsy."""
    x = limits[np.isfinite(limits[measure])].copy()
    x["limit_frac"] = x[measure]
    x["limit_adj_600x300_frac"] = x[measure] * np.sqrt(x.n_loci * x.n_molecules / REFERENCE_PRODUCT)
    x["measure"] = measure
    x["share_shifted"] = x.biopsy.map(members.share_shifted)
    x["c_rate"] = x.biopsy.map(members.c_rate)
    pairs = x[["biopsy", "category", "grp", "n_loci", "n_molecules", "measure", "limit_frac", "limit_adj_600x300_frac",
               "share_shifted", "c_rate"]].sort_values(["biopsy", "n_loci", "n_molecules"]).reset_index(drop=True)
    per = x.groupby(["biopsy", "grp"]).agg(c_rate=("c_rate", "first"), share_shifted=("share_shifted", "first"),
                                          adj_median_frac=("limit_adj_600x300_frac", "median"),
                                          adj_p10_frac=("limit_adj_600x300_frac", lambda v: v.quantile(.1)),
                                          adj_p90_frac=("limit_adj_600x300_frac", lambda v: v.quantile(.9)),
                                          n_panels=("limit_adj_600x300_frac", "size")).reset_index()
    per["measure"] = measure
    return pairs, per


def fit_scaling_rules(root) -> dict:
    """Results 2.5 scaling-rule fits and limit-versus-shift-rate tables."""
    root = Path(root)
    limits = pd.read_csv(root / "intermediate/detection_limits_grid_ladder.csv")
    group_medians = pd.read_csv(root / "figures/s8_measurement_limits.csv")
    members = pd.read_csv(root / "intermediate/dilution_grid_members.csv").set_index("biopsy")
    gf = fit_group_median_scaling(group_medians)
    pf = fit_pair_scaling(limits, members)
    sc = pd.concat([gf.assign(fit="group_median", share_definition="none", n=gf.cells), pf], ignore_index=True)
    sc = sc[["fit", "measure", "group", "share_definition", "n", "exp_loci", "exp_depth", "exp_product", "exp_share",
             "exp_share_product_fit", "intercept_ln", "r2", "rms_resid_factor", "p90_resid_factor", "constant",
             "max_abs_resid_pct", "product_fit_max_resid_pct"]]
    pairs, per = limit_vs_shift_rate_tables(limits, members, measure="OR")
    return {"figures/text_2_5_scaling_rule.csv": (sc, "%.12g"),
            "figures/text_2_5_limit_vs_shift_rate.csv": (pairs, "%.12g"),
            "figures/text_2_5_limit_vs_shift_rate_by_biopsy.csv": (per, "%.12g")}


# ==============================================================================
# Stages, in order
# ==============================================================================

def limit_stages(root, *, include_examples: bool = False):
    """Yield tables in dependency order. Write each stage before advancing to the next."""
    yield "grid_limits", compute_grid_limits(root)
    yield "reference_limits", compute_reference_limits(root, include_examples=include_examples)
    yield "dense_limits", merge_dense_limits(root)
    yield "limits_figure_table", build_limits_figure_table(root)
    yield "loci_depth_fits", fit_loci_depth_exponents(root)
    yield "scaling_rules", fit_scaling_rules(root)
