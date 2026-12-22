"""Run resumable dilution simulation tasks."""

from __future__ import annotations

import json
import os
import resource
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np
import pandas as pd

from storm.dilution.constants import CHUNK_DRAWS
from storm.dilution.engine import (check_diluted_probabilities, draws_to_records, fisher_pvalue_table,
                                   molecule_weights, simulate_cell_chunk, simulate_nested_chunk,
                                   summarize_cell_draws)
from storm.dilution.inputs import BiopsyProfile, DilutionInputs
from storm.dilution.plan import DilutionTask
from storm.dilution.seeds import chunk_seed
from storm.paper_constants import Q_REFERENCE


# ==============================================================================
# Paths
# ==============================================================================

_WORKER_INPUTS: DilutionInputs | None = None


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def draw_records_path(out, layer: str, biopsy: str, fraction: float, n_loci: int, depth: int) -> Path:
    """Per-draw record file of one cell."""
    return Path(out) / "work" / layer / "draw_records" / biopsy / f"{n_loci}x{depth}" / f"{fraction:.6f}.bin"


def task_output_paths(out, task: DilutionTask) -> tuple[Path, Path]:
    """(cell table, receipt) of a task."""
    base = Path(out) / "work" / task.layer / "tasks"
    return base / f"{task.key}.csv", base / f"{task.key}.json"


def is_task_complete(out, task: DilutionTask, only=None) -> bool:
    """True when the task finished with the same digest and covered `only` (None: every cell)."""
    table, receipt = task_output_paths(out, task)
    if not (table.exists() and receipt.exists()):
        return False
    try:
        meta = json.loads(receipt.read_text())
    except (ValueError, OSError):
        return False
    if meta.get("digest") != task.digest():
        return False
    stored = meta.get("only")
    if stored is None:
        return True
    return only is not None and set(map(tuple, only)) <= set(map(tuple, stored))


# ==============================================================================
# Simulation of one task
# ==============================================================================

def _simulate_independent_cell(profile: BiopsyProfile, weights, n_loci: int, depth: int, seed: int,
                               draws: int) -> np.ndarray:
    tab = fisher_pvalue_table(depth)
    chunks = []
    for c in range((draws + CHUNK_DRAWS - 1) // CHUNK_DRAWS):
        m = min(CHUNK_DRAWS, draws - c * CHUNK_DRAWS)
        chunks.append(draws_to_records(simulate_cell_chunk(
            chunk_seed(seed, c), m, n_loci, depth, profile.pb, profile.pt, profile.pb2, profile.pt2,
            weights, tab)))
    return np.concatenate(chunks)


def _simulate_nested_parent(profile: BiopsyProfile, weights, settings: dict, seed: int, wanted: set) -> dict:
    """Every chunk of a parent with all its settings active (they fix the draws); keep the `wanted` cells."""
    out = {nd: [] for nd in settings if nd in wanted}
    for c in range((max(settings.values()) + CHUNK_DRAWS - 1) // CHUNK_DRAWS):
        offset = c * CHUNK_DRAWS
        active = {nd for nd, draws in settings.items() if offset < draws}
        emit = active & set(out)
        if not emit:
            continue
        chunk_draws = min(CHUNK_DRAWS, max(settings[nd] - offset for nd in active))
        res = dict(simulate_nested_chunk(chunk_seed(seed, c), chunk_draws, profile.pb, profile.pt,
                                         profile.pb2, profile.pt2, weights, active, emit=emit))
        if set(res) != emit:
            raise RuntimeError("nested chunk setting mismatch")
        for nd in emit:
            keep = min(chunk_draws, settings[nd] - offset)
            out[nd].append(draws_to_records(res[nd][:keep]))
    return {nd: np.concatenate(v) for nd, v in out.items()}


def simulate_task(task: DilutionTask, inputs: DilutionInputs, out, only=None) -> tuple[str, int, float]:
    """
    Simulate one task and write its cell table and selected draw records.

    Parameters
    ----------
    task : DilutionTask
        Task to simulate.
    inputs : DilutionInputs
        Engine inputs of the run directory.
    out : path
        Output root.
    only : set of (n_loci, depth), optional
        Cells to write (the draws of nested parents are unchanged).

    Returns
    -------
    (str, int, float)
        Task key, cells written and seconds taken.
    """
    t0 = time.monotonic()
    profile = inputs.biopsy_profile(task.biopsy)
    weights = molecule_weights(task.fraction, profile.f0, profile.copies)
    check_diluted_probabilities(profile.pb, profile.pt, profile.pb2, profile.pt2, weights)
    cells = [nd for nd in task.cells if only is None or nd in only]
    need = {nd for nd in cells if nd in task.nested}
    parent_draws = _simulate_nested_parent(profile, weights, task.nested, task.parent_seed, need) \
        if need else {}
    rows = []
    for nd in cells:
        tc = time.monotonic()
        if nd in task.independent:
            seed, draws = task.independent[nd]
            records = _simulate_independent_cell(profile, weights, nd[0], nd[1], seed, draws)
        else:
            seed, records = task.parent_seed, parent_draws.pop(nd)
        row = dict(layer=task.layer, biopsy=task.biopsy, tumor_fraction=task.fraction, n_loci=nd[0], n_molecules=nd[1],
                   kernel="independent" if nd in task.independent else "nested", seed=seed,
                   native_cell_fraction=profile.f0, n_panel_loci=len(profile.loci),
                   n_copy_ne_2=int(np.count_nonzero(profile.copies != 2)),
                   min_molecule_weight=float(weights.min()), max_molecule_weight=float(weights.max()),
                   reference_q_used=Q_REFERENCE)
        row.update(summarize_cell_draws(records))
        row["elapsed_seconds"] = time.monotonic() - tc
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        row["peak_rss_kib"] = rss // 1024 if sys.platform == "darwin" else rss   # macOS reports bytes
        if nd in task.draw_records:
            _atomic_write(draw_records_path(out, task.layer, task.biopsy, task.fraction, *nd), records.tobytes())
        rows.append(row)
    table, receipt = task_output_paths(out, task)
    frame = pd.DataFrame(rows)
    frame["seed"] = frame.seed.astype("uint64")
    covered = set(cells)
    previous = _previous_rows(out, task)
    if previous is not None:                       # same digest: keep earlier cells of this task
        keep = previous[[(n, d) not in covered for n, d in zip(previous.n_loci, previous.n_molecules)]]
        covered |= set(zip(keep.n_loci.astype(int), keep.n_molecules.astype(int)))
        frame = pd.concat([keep, frame], ignore_index=True)
    frame = frame.sort_values(["n_loci", "n_molecules"]).reset_index(drop=True)
    _atomic_write(table, frame.to_csv(index=False).encode())
    stored_only = None if covered >= set(task.cells) else sorted(map(list, covered))
    _atomic_write(receipt, (json.dumps(dict(digest=task.digest(), key=task.key, cells=len(frame),
                                            only=stored_only, seconds=time.monotonic() - t0),
                                       indent=1) + "\n").encode())
    return task.key, len(rows), time.monotonic() - t0


def _previous_rows(out, task: DilutionTask):
    """Rows of an earlier run of the same task (same digest), else None."""
    table, receipt = task_output_paths(out, task)
    if not (table.exists() and receipt.exists()):
        return None
    try:
        if json.loads(receipt.read_text()).get("digest") != task.digest():
            return None
    except (ValueError, OSError):
        return None
    return pd.read_csv(table, dtype={"seed": "uint64"}, float_precision="round_trip")


# ==============================================================================
# Many tasks
# ==============================================================================

def _init_worker(run, fractions) -> None:
    global _WORKER_INPUTS
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    _WORKER_INPUTS = DilutionInputs(run, fractions)


def _simulate_in_worker(args):
    task, out, only = args
    return simulate_task(task, _WORKER_INPUTS, out, only)


def simulate_tasks(tasks: list[DilutionTask], run, out, *, fractions=None, workers: int = 1, only=None,
                   force: bool = False, log=print) -> list:
    """
    Simulate tasks, skipping completed ones.

    Parameters
    ----------
    tasks : list of DilutionTask
        Tasks to simulate.
    run : path
        Run directory with the engine inputs.
    out : path
        Output root.
    fractions : path, optional
        Native-fraction override.
    workers : int
        Worker processes (about 0.5 GB each).
    only : dict, optional
        Cells to write per task key (None: every cell of the task).
    force : bool
        Recompute completed tasks.
    log : callable
        Progress printer.

    Returns
    -------
    list of (str, int, float)
        Task key, cells written and seconds taken, for every task run.
    """
    only = only or {}
    todo = [t for t in tasks if force or not is_task_complete(out, t, only.get(t.key))]
    log(f"{len(tasks)} tasks, {len(tasks) - len(todo)} already complete, {len(todo)} to run, {workers} workers")
    if not todo:
        return []
    jobs = [(t, out, only.get(t.key)) for t in todo]
    done, t0 = [], time.monotonic()

    def report(result):
        done.append(result)
        log(f"  {result[0]}: {result[1]} cells, {result[2]:.1f}s ({len(done)}/{len(jobs)}, "
            f"{(time.monotonic() - t0) / 60:.1f} min elapsed)")

    if workers == 1:
        _init_worker(run, fractions)
        for job in jobs:
            report(_simulate_in_worker(job))
        return done
    pool = ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(str(run), fractions))
    queue = iter(jobs)
    pending = {}
    try:
        for job in [next(queue) for _ in range(min(workers, len(jobs)))]:
            pending[pool.submit(_simulate_in_worker, job)] = job
        while pending:
            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            for fu in finished:
                pending.pop(fu)
                report(fu.result())
                job = next(queue, None)
                if job is not None:
                    pending[pool.submit(_simulate_in_worker, job)] = job
    except BaseException:
        for fu in pending:
            fu.cancel()
        for proc in list(getattr(pool, "_processes", {}).values()):   # do not leave orphaned workers
            proc.terminate()
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    pool.shutdown(wait=True)
    return done


def collect_cells(out, layer: str) -> pd.DataFrame:
    """Every finished cell row of a layer."""
    files = sorted((Path(out) / "work" / layer / "tasks").glob("*.csv"))
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_csv(p, dtype={"seed": "uint64"}, float_precision="round_trip") for p in files],
                     ignore_index=True)
