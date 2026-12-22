#!/usr/bin/env python
"""Assemble grid tables from completed dilution tasks."""
import argparse
import json
import sys

from storm.dilution.assemble import write_grid_tables


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run directory (annotation, grid members)")
    ap.add_argument("--out", help="output root holding work/ from run_grid.py (default: --run)")
    a = ap.parse_args(argv)
    written = write_grid_tables(a.run, a.out or a.run)
    print(json.dumps(written, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
