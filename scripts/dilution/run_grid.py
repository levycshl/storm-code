#!/usr/bin/env python
"""Run resumable dilution-grid simulations."""
import argparse
import os
import signal
import sys
import time
from pathlib import Path

# On macOS arm64, disable the 'medium' malloc zone, which otherwise keeps freed NumPy buffers resident (a nested parent
# grows past 2 GB instead of ~0.5 GB).  The setting is read at process start, so re-exec once; workers inherit it.
if (sys.platform == "darwin" and os.uname().machine == "arm64"
        and os.environ.get("MallocMediumZone") != "0"):
    os.execve(sys.executable, [sys.executable] + sys.argv, {**os.environ, "MallocMediumZone": "0"})

from storm.dilution.inputs import DilutionInputs  # noqa: E402
from storm.dilution.plan import build_plan, select_cells, tasks_for_cells  # noqa: E402
from storm.dilution.runner import simulate_tasks  # noqa: E402


def _stop(signum, _frame):
    raise KeyboardInterrupt(f"signal {signum}")


def main(argv=None) -> int:
    signal.signal(signal.SIGTERM, _stop)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run directory with base/ and intermediate/ (engine inputs)")
    ap.add_argument("--out", help="output root (default: --run)")
    ap.add_argument("--seed", type=int, required=True, help="base seed of the grid")
    ap.add_argument("--dense", action="store_true", help="also simulate the dense cells")
    ap.add_argument("--cells", help="cell filter, e.g. biopsy=B01,B02;setting=600x300;limit=10")
    ap.add_argument("--draws", type=int, help="cap every cell at this many draws")
    ap.add_argument("--workers", type=int, default=1, help="worker processes")
    ap.add_argument("--shard", help="i/n: run every n-th task starting at i")
    ap.add_argument("--fractions", help="native-fraction table (biopsy, tf_estimate) replacing the run's estimates")
    ap.add_argument("--force", action="store_true", help="recompute finished tasks")
    ap.add_argument("--dry-run", action="store_true", help="print the task and cell counts only")
    a = ap.parse_args(argv)
    run = Path(a.run)
    out = Path(a.out) if a.out else run
    inputs = DilutionInputs(run, a.fractions)
    members = inputs.members[inputs.members.grid_member.astype(bool)]
    plan = build_plan({b: inputs.native_fraction(b) for b in members.biopsy}, a.seed, dense=a.dense)
    chosen = select_cells(plan, a.cells)
    if chosen.empty:
        print("no cells selected")
        return 0
    tasks, only = tasks_for_cells(plan, chosen, draws_cap=a.draws)
    if a.shard:
        i, n = map(int, a.shard.split("/"))
        tasks = tasks[i::n]
    n_cells = draws = 0
    for task in tasks:
        cells = only[task.key] or task.cells
        n_cells += len(cells)
        draws += sum(task.nested[cell] if cell in task.nested else task.independent[cell][1] for cell in cells)
    print(f"{len(tasks)} tasks, {n_cells} cells, {int(draws):,} cell-draws")
    if a.dry_run:
        return 0
    t0 = time.time()
    simulate_tasks(tasks, run, out, fractions=a.fractions, workers=a.workers, only=only, force=a.force)
    print(f"done in {(time.time() - t0) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
