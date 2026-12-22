"""Assemble grid tables from simulated dilution cells."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from storm.dilution.constants import (DRAW_DTYPE, LADDER, MEMBERSHIP_STATUS, PANEL_SETTINGS, REFERENCE_SETTING,
                                      ZQ_BAND_MIN_DRAWS)
from storm.dilution.io import write_text
from storm.dilution.runner import collect_cells, draw_records_path
from storm.paper_constants import Q_REFERENCE, Z_GATE


# ==============================================================================
# Column orders
# ==============================================================================

GRID_COLUMNS = ["biopsy", "category", "grp", "grid_member", "membership_status", "tumor_fraction", "fraction_ratio",
                "retained_frac", "n_loci", "n_molecules", "p_sum_detect_R", "p_sum_detect_R2", "p_count_detect_R",
                "p_name", "q_median", "share_q_defined", "p_classified_msih", "p_classified_mss", "p_unclassified",
                "z_q_median_detected", "se_q_median_detected", "p_detected_or", "p_rate_only", "p_both_detected",
                "p_sum_only", "p_unclassified_or", "n_draws"]
CURVE_COLUMNS = ["biopsy", "molecular_group", "pole_variant", "grid_member", "membership_status", "f0",
                 "tumor_fraction", "fraction_ratio", "retained_share", "fraction_set", "n_loci", "depth", "n_draws",
                 "p_sum_detect", "p_count_detect", "z_sum_median", "p_sum_detect_r2", "q_median", "share_q_defined",
                 "p_name", "p_classified_msih", "p_classified_mss", "p_unclassified", "z_q_median_detected",
                 "se_q_median_detected", "p_detected_or", "p_rate_only", "p_both_detected", "p_sum_only",
                 "p_unclassified_or"]
DENSE_COLUMNS = ["batch", "biopsy", "category", "group", "n_loci", "n_molecules", "tumor_fraction", "n_draws", "seed",
                 "p_detected_or", "p_sum_detect", "p_count_detect", "p_rate_only", "p_both_detected", "p_sum_only",
                 "p_sum_detect_r2", "p_count_detect_r2", "p_classified_msih", "p_classified_mss", "p_unclassified",
                 "p_unclassified_or", "share_q_defined", "p_name", "p_name_float32", "q_median", "z_sum_median",
                 "z_q_median_detected", "native_cell_fraction", "reference_q_used", "elapsed_seconds", "peak_rss_kib",
                 "cell_id"]


# ==============================================================================
# Tables
# ==============================================================================

def annotate_cells(cells: pd.DataFrame, annotation: pd.DataFrame) -> pd.DataFrame:
    """Add group, category, f0 and fraction ratios to simulated cells."""
    d = cells.merge(annotation[["biopsy", "molecular_group", "pole_variant"]], on="biopsy", how="left",
                    validate="m:1")
    if d.molecular_group.isna().any():
        raise ValueError("cells lack a molecular-group annotation")
    d["pole_variant"] = d.pole_variant.astype(bool)
    d["f0"] = d.native_cell_fraction
    d["category"] = np.where(d.pole_variant, "POLE", d.molecular_group)
    d["grp"] = d.molecular_group
    d["fraction_ratio"] = d.tumor_fraction / d.f0
    d["retained_share"] = d.fraction_ratio
    if (d.retained_share > 1 + 1e-12).any():
        raise ValueError("cell above native-fraction ceiling")
    d["grid_member"] = True
    d["membership_status"] = MEMBERSHIP_STATUS
    d["fraction_set"] = "ladder"
    d["depth"] = d.n_molecules
    return d


def build_grid_table(cells: pd.DataFrame, annotation: pd.DataFrame) -> pd.DataFrame:
    """The dilution_grid table (its p_name is the float32 comparison, p_name_float32)."""
    g = annotate_cells(cells, annotation)
    g = g.rename(columns={"retained_share": "retained_frac", "p_sum_detect": "p_sum_detect_R",
                          "p_sum_detect_r2": "p_sum_detect_R2", "p_count_detect": "p_count_detect_R"})
    g["p_name"] = g.p_name_float32
    return g[GRID_COLUMNS].sort_values(["biopsy", "n_loci", "n_molecules", "tumor_fraction"]).reset_index(drop=True)


def build_curves_table(cells: pd.DataFrame, annotation: pd.DataFrame) -> pd.DataFrame:
    """The 600 x 300 dilution curves."""
    c = annotate_cells(cells, annotation)
    c = c[(c.n_loci == REFERENCE_SETTING[0]) & (c.n_molecules == REFERENCE_SETTING[1])]
    return c[CURVE_COLUMNS].sort_values(["biopsy", "tumor_fraction"]).reset_index(drop=True)


def build_dense_table(cells: pd.DataFrame, annotation: pd.DataFrame) -> pd.DataFrame:
    """The dense-cell table (batch 'dense'; cell_id left empty)."""
    d = annotate_cells(cells, annotation)
    d["batch"] = "dense"
    d["group"] = d.grp
    d["cell_id"] = ""
    return d[DENSE_COLUMNS].sort_values(["batch", "biopsy", "n_loci", "n_molecules",
                                         "tumor_fraction"]).reset_index(drop=True)


def compute_pooled_bands(cells: pd.DataFrame, annotation: pd.DataFrame, out) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Pooled Q quantiles (q_threshold_derivation) and z_Q band (zq_percentiles) at 600 x 300.

    Parameters
    ----------
    cells : DataFrame
        Simulated cells; every 600 x 300 positive-fraction cell needs draw records.
    annotation : DataFrame
        Biopsy annotation (biopsy, molecular_group, pole_variant).
    out : path
        Output root holding the draw records.

    Returns
    -------
    (DataFrame, DataFrame)
        The q_threshold_derivation and zq_percentiles tables.
    """
    c = annotate_cells(cells, annotation)
    c = c[(c.n_loci == REFERENCE_SETTING[0]) & (c.n_molecules == REFERENCE_SETTING[1]) & (c.tumor_fraction > 0)]
    qrows, zrows = [], []
    for (group, f), part in c.groupby(["molecular_group", "tumor_fraction"], sort=True):
        q_all, q_det, zq_det = [], [], []
        total = with_detected = 0
        for r in part.itertuples(index=False):
            path = draw_records_path(out, "grid", r.biopsy, r.tumor_fraction, r.n_loci, r.n_molecules)
            a = np.fromfile(path, dtype=DRAW_DTYPE)
            if len(a) != r.n_draws:
                raise ValueError(f"draw-record length differs: {path}")
            det = a["z"] > Z_GATE
            defined = np.isfinite(a["q"])
            q_all.append(a["q"][defined])
            q_det.append(a["q"][defined & det])
            zq_det.append(a["zq"][det & np.isfinite(a["zq"])])
            total += len(a)
            with_detected += bool((defined & det).any())
        v, vd, vz = np.concatenate(q_all), np.concatenate(q_det), np.concatenate(zq_det)
        q = np.quantile(v, [.1, .5, .9], method="linear")
        qd = np.quantile(vd, [.1, .5, .9], method="linear") if len(vd) else [np.nan] * 3
        qrows.append(dict(molecular_group=group, tumor_fraction=f, n_biopsies=len(part), n_draws_q_defined=len(v),
                          n_draws=total, q_p10=q[0], q_p50=q[1], q_p90=q[2], n_draws_sum_detected=len(vd),
                          n_biopsies_with_detected=with_detected, q_p10_detected=qd[0], q_p50_detected=qd[1],
                          q_p90_detected=qd[2],
                          share_detected_q_above_038=float((vd > Q_REFERENCE).mean()) if len(vd) else np.nan))
        if len(vz) >= ZQ_BAND_MIN_DRAWS:
            zq = np.quantile(vz, [.1, .5, .9], method="linear")
            zrows.append(dict(grp=group, tumor_fraction=f, n=len(vz), p10=zq[0], p50=zq[1], p90=zq[2]))
    qtab = pd.DataFrame(qrows).sort_values(["molecular_group", "tumor_fraction"]).reset_index(drop=True)
    ztab = pd.DataFrame(zrows).sort_values(["grp", "tumor_fraction"]).reset_index(drop=True)
    return qtab, ztab


def complete_band_pools(cells: pd.DataFrame, annotation: pd.DataFrame, members: pd.DataFrame,
                        log=print) -> pd.DataFrame:
    """600 x 300 positive cells of the group x fraction pools whose every member biopsy is present."""
    c = annotate_cells(cells, annotation)
    ref = c[(c.n_loci == REFERENCE_SETTING[0]) & (c.n_molecules == REFERENCE_SETTING[1]) & (c.tumor_fraction > 0)]
    f0 = members.set_index("biopsy").f0
    group_of = annotation.set_index("biopsy").molecular_group
    keep = []
    for (group, f), part in ref.groupby(["molecular_group", "tumor_fraction"]):
        need = {b for b in members.biopsy if group_of[b] == group and f <= f0[b] + 1e-12}
        if need <= set(part.biopsy):
            keep.append(part)
        else:
            log(f"  pooled band {group} f={f:g}: {len(set(part.biopsy))}/{len(need)} biopsies, skipped")
    return pd.concat(keep)[cells.columns] if keep else cells.iloc[0:0]


# ==============================================================================
# Writing a run's grid layer
# ==============================================================================

def write_grid_tables(run, out, log=print) -> dict:
    """
    Assemble finished cells of `out` into the grid-layer tables under `out`.

    Parameters
    ----------
    run : path
        Run directory (base/biopsy_annotation.csv, intermediate/dilution_grid_members.csv).
    out : path
        Output root holding work/ from the runner.

    Returns
    -------
    dict
        Relative path -> rows written.
    """
    run, out = Path(run), Path(out)
    annotation = pd.read_csv(run / "base/biopsy_annotation.csv")
    members = pd.read_csv(run / "intermediate/dilution_grid_members.csv")
    written = {}
    for layer in ("grid", "dense"):
        cells = collect_cells(out, layer)
        if cells.empty:
            log(f"{layer}: no finished cells")
            continue
        write_text(out / f"intermediate/dilution_cells_{layer}.csv.gz", cells.to_csv(index=False))
        if layer == "grid":
            grid = build_grid_table(cells, annotation)
            curves = build_curves_table(cells, annotation)
            write_text(out / "intermediate/dilution_grid.csv.gz", grid.to_csv(index=False, float_format="%.12g"))
            write_text(out / "intermediate/dilution_curves_600x300.csv",
                       curves.to_csv(index=False, float_format="%.12g"))
            written.update({"intermediate/dilution_grid.csv.gz": len(grid),
                            "intermediate/dilution_curves_600x300.csv": len(curves)})
            f0 = members.set_index("biopsy").f0
            n_full = sum(len(PANEL_SETTINGS) for b in members.biopsy for f in LADDER if f <= f0[b] + 1e-12)
            log(f"{layer}: {len(grid)} grid cells of {n_full} in a complete grid; {len(curves)} 600x300 cells")
            pools = complete_band_pools(cells, annotation, members, log)
            if len(pools):
                qtab, ztab = compute_pooled_bands(pools, annotation, out)
                write_text(out / "intermediate/q_threshold_derivation.csv",
                           qtab.to_csv(index=False, float_format="%.12g"))
                write_text(out / "figures/zq_percentiles.csv", ztab.to_csv(index=False, float_format="%.12g"))
                written.update({"intermediate/q_threshold_derivation.csv": len(qtab),
                                "figures/zq_percentiles.csv": len(ztab)})
        elif layer == "dense":
            dense = build_dense_table(cells, annotation)
            write_text(out / "intermediate/dilution_grid_dense_cells.csv.gz", dense.to_csv(index=False))
            written["intermediate/dilution_grid_dense_cells.csv.gz"] = len(dense)
    return written
