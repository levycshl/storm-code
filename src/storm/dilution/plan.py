"""Plan simulation kernels, seeds, and draw budgets."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from storm.dilution.constants import (DENSE_SETTINGS, DRAWS_DENSE, DRAWS_FULL, DRAWS_POSITIVE, LADDER,
                                      PANEL_SETTINGS, REFERENCE_SETTING)
from storm.dilution.seeds import cell_seed


# ==============================================================================
# Constants
# ==============================================================================

PLAN_COLUMNS = ["layer", "biopsy", "tumor_fraction", "n_loci", "n_molecules", "kernel", "n_draws", "seed"]


# ==============================================================================
# Plan
# ==============================================================================

def build_plan(native_fractions: dict, base_seed: int, *, dense: bool = False) -> pd.DataFrame:
    """
    Simulation plan of the dilution grid.

    Parameters
    ----------
    native_fractions : dict
        Native fraction f0 per grid-member biopsy.
    base_seed : int
        Base seed of the grid.
    dense : bool
        Add the dense layer.

    Returns
    -------
    DataFrame
        Plan table.
    """
    rows = []
    for b in sorted(native_fractions):
        f0 = native_fractions[b]
        fractions = [f for f in LADDER if f <= f0]
        for f in fractions:
            parent_seed = cell_seed(base_seed, "grid", b, f"{f:.6f}")
            for n, d in PANEL_SETTINGS:
                draws = DRAWS_FULL if (f == 0 or (n, d) == REFERENCE_SETTING) else DRAWS_POSITIVE
                rows.append(("grid", b, f, n, d, "nested", draws, parent_seed))
        if dense:
            for f in fractions + ([f0] if f0 not in fractions else []):
                for n, d in DENSE_SETTINGS:
                    if f in fractions and (n, d) in PANEL_SETTINGS:
                        continue
                    rows.append(("dense", b, f, n, d, "independent", DRAWS_DENSE,
                                 cell_seed(base_seed, "dense", b, f"{f:.6f}", n, d)))
    plan = pd.DataFrame(rows, columns=PLAN_COLUMNS)
    plan["seed"] = plan.seed.astype("uint64")
    return plan


def select_cells(plan: pd.DataFrame, spec: str | None = None) -> pd.DataFrame:
    """
    Subset a plan.

    Parameters
    ----------
    plan : DataFrame
        Plan table.
    spec : str, optional
        Filter such as 'biopsy=B01,B02;f=0.001,0.01;setting=600x300;limit=10'
        (keys: layer, biopsy, f, setting, n_loci, depth, limit).

    Returns
    -------
    DataFrame
        Selected plan rows.
    """
    m = pd.Series(True, index=plan.index)
    limit = None
    for part in filter(None, (s.strip() for s in (spec or "").split(";"))):
        k, v = part.split("=", 1)
        vals = [x.strip() for x in v.split(",") if x.strip()]
        if k in ("layer", "biopsy"):
            m &= plan[k].isin(vals)
        elif k in ("f", "fraction", "tumor_fraction"):
            fv = np.array([float(x) for x in vals])
            m &= plan.tumor_fraction.apply(lambda x: bool(np.isclose(x, fv, rtol=0, atol=1e-12).any()))
        elif k == "setting":
            st = {tuple(map(int, x.split("x"))) for x in vals}
            m &= pd.Series([(n, d) in st for n, d in zip(plan.n_loci, plan.n_molecules)], index=plan.index)
        elif k == "n_loci":
            m &= plan.n_loci.isin([int(x) for x in vals])
        elif k in ("depth", "n_molecules"):
            m &= plan.n_molecules.isin([int(x) for x in vals])
        elif k == "limit":
            limit = int(vals[0])
        else:
            raise ValueError(f"unknown cell-filter key {k}")
    out = plan[m]
    return out.head(limit) if limit else out


# ==============================================================================
# Tasks
# ==============================================================================

@dataclass
class DilutionTask:
    """
    The unit of simulation and resumption: the grid cells of one (biopsy, fraction), or the dense cells of one
    (biopsy, fraction, depth).

    `independent[(n, d)]` is (seed, draws) of an independent cell; `nested[(n, d)]` is the draws of a cell of the
    task's nested parent (seed `parent_seed`).
    """
    key: str
    layer: str
    biopsy: str
    fraction: float
    independent: dict = field(default_factory=dict)
    nested: dict = field(default_factory=dict)
    parent_seed: int | None = None

    @property
    def cells(self) -> list:
        """Every (n_loci, depth) cell of the task."""
        return list(self.independent) + list(self.nested)

    @property
    def draw_records(self) -> set:
        """Cells whose per-draw records are kept (600 x 300 cells of the grid layer)."""
        return {nd for nd in self.cells if self.layer == "grid" and nd == REFERENCE_SETTING}

    def digest(self) -> str:
        """Hash of the task settings and seeds. Input data are excluded."""
        obj = dict(key=self.key, biopsy=self.biopsy, fraction=self.fraction, parent_seed=self.parent_seed,
                   independent=sorted((str(k), v) for k, v in self.independent.items()),
                   nested=sorted((str(k), v) for k, v in self.nested.items()))
        return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def build_tasks(plan: pd.DataFrame, draws_cap: int | None = None) -> list[DilutionTask]:
    """
    Group plan rows into tasks.

    Parameters
    ----------
    plan : DataFrame
        Plan table (every cell of each task that is to run: a nested parent draws all of its settings).
    draws_cap : int, optional
        Cap every cell's draws (a prefix of its streams; quick tests only).

    Returns
    -------
    list of DilutionTask
        One task per (layer, biopsy, fraction) of the grid layer and per (layer, biopsy, fraction, depth) of the
        dense layer.
    """
    cap = (lambda x: int(min(x, draws_cap))) if draws_cap else int
    keys = ["layer", "biopsy", "tumor_fraction", np.where(plan.layer.eq("dense"), plan.n_molecules, 0)]
    tasks = []
    for (layer, biopsy, f, depth), g in plan.groupby(keys, sort=True):
        f = float(f)
        key = f"{layer}__{biopsy}__{f:.6f}" + (f"__D{depth}" if layer == "dense" else "")
        t = DilutionTask(key=key, layer=layer, biopsy=biopsy, fraction=f)
        for r in g.itertuples(index=False):
            nd = (int(r.n_loci), int(r.n_molecules))
            if r.kernel == "independent":
                t.independent[nd] = (int(r.seed), cap(r.n_draws))
            else:
                if t.parent_seed not in (None, int(r.seed)):
                    raise ValueError(f"nested cells of {key} have different seeds")
                t.parent_seed = int(r.seed)
                t.nested[nd] = cap(r.n_draws)
        if t.nested and not set(t.nested) <= set(PANEL_SETTINGS):
            raise ValueError("nested cells must lie on the 24-setting grid")
        tasks.append(t)
    return tasks


def tasks_for_cells(plan: pd.DataFrame, chosen: pd.DataFrame, draws_cap: int | None = None
                    ) -> tuple[list[DilutionTask], dict]:
    """
    Tasks covering the chosen cells.

    Parameters
    ----------
    plan : DataFrame
        Plan table.
    chosen : DataFrame
        Selected plan rows (:func:`select_cells`).
    draws_cap : int, optional
        Passed to :func:`build_tasks`.

    Returns
    -------
    (tasks, only)
        The tasks, and per task key the set of chosen (n_loci, depth) cells (None: all of them).
    """
    group = ["layer", "biopsy", "tumor_fraction"]
    wanted = set(map(tuple, chosen[group].to_numpy().tolist()))
    sub = plan[[tuple(x) in wanted for x in plan[group].to_numpy().tolist()]]
    want: dict = {}
    for r in chosen.itertuples(index=False):
        want.setdefault((r.layer, r.biopsy, float(r.tumor_fraction)), set()).add((int(r.n_loci), int(r.n_molecules)))
    tasks, only = [], {}
    for t in build_tasks(sub, draws_cap):
        cells = want.get((t.layer, t.biopsy, t.fraction), set()) & set(t.cells)
        if cells:
            tasks.append(t)
            only[t.key] = None if cells == set(t.cells) else cells
    return tasks, only
