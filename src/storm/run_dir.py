"""Read and write analysis-directory tables."""

from __future__ import annotations

import argparse
import gzip
from pathlib import Path

import pandas as pd


# ==============================================================================
# Constants
# ==============================================================================

REPO_ROOT = Path(__file__).resolve().parents[2]


# ==============================================================================
# Command line
# ==============================================================================

def build_run_parser(description: str) -> argparse.ArgumentParser:
    """Argument parser with the ``--run`` option every analysis script takes.

    Parameters
    ----------
    description : str
        Help text (the calling script's module docstring).

    Returns
    -------
    argparse.ArgumentParser
        Parser to which a script may add its own options.
    """
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True,
                        help="run directory (inputs and outputs: base/, intermediate/, figures/)")
    return parser


# ==============================================================================
# Run directory
# ==============================================================================

class RunDirectory:
    """Read and write the tables of one run directory.

    Parameters
    ----------
    root : Path
        The run directory.
    """

    def __init__(self, root: Path):
        self.root = Path(root).resolve()

    def path(self, relative_path: str) -> Path:
        """Absolute path of a table inside the run directory."""
        return self.root / relative_path

    def read_table(self, relative_path: str, **read_csv_kwargs) -> pd.DataFrame:
        """Read one table of the run directory (keyword arguments go to ``pandas.read_csv``)."""
        table_path = self.path(relative_path)
        if not table_path.exists():
            raise FileNotFoundError(f"run input missing: {table_path}")
        return pd.read_csv(table_path, **read_csv_kwargs)

    def write_table(self, table: pd.DataFrame, relative_path: str, float_format: str | None = None) -> Path:
        """Write a table, gzip-compressed when the name ends in .gz.

        Parameters
        ----------
        table : pd.DataFrame
            Table to write.
        relative_path : str
            Path below the run directory, e.g. ``"intermediate/eligibility.csv.gz"``.
        float_format : str, optional
            ``to_csv`` float format.

        Returns
        -------
        Path
            The written file.
        """
        table_path = self.path(relative_path)
        table_path.parent.mkdir(parents=True, exist_ok=True)
        csv_text = table.to_csv(index=False, float_format=float_format)
        if table_path.suffix == ".gz":
            with gzip.open(table_path, "wt", newline="") as handle:
                handle.write(csv_text)
        else:
            table_path.write_text(csv_text)
        print(f"wrote {relative_path} ({csv_text.count(chr(10)) - 1} rows)")
        return table_path

    def write_and_reload(self, table: pd.DataFrame, relative_path: str, float_format: str | None = None,
                         **read_csv_kwargs) -> pd.DataFrame:
        """Write a table and return it as read back from disk, so later steps use the stored digits."""
        self.write_table(table, relative_path, float_format)
        return self.read_table(relative_path, **read_csv_kwargs)
