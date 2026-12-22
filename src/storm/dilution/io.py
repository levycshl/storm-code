"""Read and write dilution grid tables."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import os
from pathlib import Path

import pandas as pd


# ==============================================================================
# Constants
# ==============================================================================

DENSE_MANIFEST = "intermediate/dilution_grid_dense_cells.parts.json"
DENSE_MONOLITH = "intermediate/dilution_grid_dense_cells.csv.gz"
DENSE_SCHEMA = "storm-dense-grid-parts-v1"   # "schema" value of the parts manifest
LIMIT_INPUT_TABLES = ("intermediate/dilution_grid.csv.gz", "intermediate/dilution_grid_members.csv",
                      "intermediate/dilution_curves_600x300.csv", "intermediate/biopsy_shift_rates.csv")


# ==============================================================================
# Dense cells
# ==============================================================================

def dense_source(run) -> Path:
    """The dense table's manifest if present, else the single-file table."""
    run = Path(run)
    manifest = run / DENSE_MANIFEST
    return manifest if (manifest.exists() or manifest.is_symlink()) else run / DENSE_MONOLITH


def dense_parts(source) -> list[Path]:
    """
    Ordered gzip CSV files of the dense table.

    Parameters
    ----------
    source : path
        Parts manifest (.json) or single csv.gz.
    Returns
    -------
    list of Path
        The part files in order (the single file itself for a csv.gz).
    """
    source = Path(source)
    if source.suffix != ".json":
        if not source.exists():
            raise FileNotFoundError(source)
        return [source]
    data = json.loads(source.read_text())
    if data.get("schema") != DENSE_SCHEMA or not data.get("parts"):
        raise ValueError(f"invalid dense-grid manifest {source}")
    parts, rows = [], 0
    for part in data["parts"]:
        rel = Path(part["path"])
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError(f"unsafe part path {rel}")
        p = (source.parent / rel).resolve()
        if not p.is_file() or p.stat().st_size != part["bytes"]:
            raise ValueError(f"missing or truncated dense-grid part {p}")
        digest = hashlib.sha256()
        with p.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != part["sha256"]:
            raise ValueError(f"dense-grid part hash differs {p}")
        with gzip.open(p, "rt", newline="") as handle:
            reader = csv.reader(handle)
            if next(reader) != data["header"]:
                raise ValueError(f"dense-grid part header differs {p}")
            if sum(1 for _ in reader) != part["rows"]:
                raise ValueError(f"dense-grid part row count differs {p}")
        rows += part["rows"]
        parts.append(p)
    if rows != data["rows"]:
        raise ValueError("dense-grid manifest row total differs")
    return parts


class _LogicalCsv(io.RawIOBase):
    """Binary stream: the first part whole, later parts without their header line."""

    def __init__(self, files):
        self.files, self.current, self.first = iter(files), None, True

    def readable(self):
        return True

    def readinto(self, buffer):
        while True:
            if self.current is None:
                path = next(self.files, None)
                if path is None:
                    return 0
                self.current = gzip.open(path, "rb")
                if not self.first:
                    self.current.readline()
                self.first = False
            chunk = self.current.read(len(buffer))
            if chunk:
                buffer[:len(chunk)] = chunk
                return len(chunk)
            self.current.close()
            self.current = None


def read_dense_grid(run=None, source=None, **read_csv_options) -> pd.DataFrame:
    """
    The dense cells of a run directory (or of an explicit manifest / csv.gz).

    Parameters
    ----------
    run : path, optional
        Run directory.
    source : path, optional
        Explicit manifest or csv.gz.
    **read_csv_options
        Passed to pandas.read_csv.

    Returns
    -------
    DataFrame
        The dense cells.
    """
    files = dense_parts(source if source is not None else dense_source(run))
    with io.BufferedReader(_LogicalCsv(files)) as stream:
        return pd.read_csv(stream, **read_csv_options)


# ==============================================================================
# Writing
# ==============================================================================

def write_text(path, text: str) -> Path:
    """Write text; .gz files are written as deterministic gzip (no name, mtime 0)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        path.unlink()
    if path.suffix == ".gz":
        with open(path, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as fh:
            fh.write(text.encode())
    else:
        path.write_text(text)
    return path


def link_limit_inputs(source, target) -> list[str]:
    """
    Symlink the grid-layer inputs of the limit derivations from `source` into `target`.

    Returns
    -------
    list of str
        Relative paths linked.
    """
    source, target = Path(source), Path(target)
    files = list(LIMIT_INPUT_TABLES)
    manifest = source / DENSE_MANIFEST
    if manifest.exists():
        files.append(DENSE_MANIFEST)
        files += ["intermediate/" + p["path"] for p in json.loads(manifest.read_text())["parts"]]
    elif (source / DENSE_MONOLITH).exists():
        files.append(DENSE_MONOLITH)
    linked = []
    for rel in files:
        src, dst = source / rel, target / rel
        if not src.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        os.symlink(src.resolve(), dst)
        linked.append(rel)
    return linked
