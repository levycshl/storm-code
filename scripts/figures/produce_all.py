#!/usr/bin/env python3
"""Produce all figures and tables."""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

SCRIPTS = ['produce_figure_1.py', 'produce_figure_2.py', 'produce_figure_3.py', 'produce_figure_4.py',
           'produce_tables.py']


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', required=True, type=Path, help='run directory with base/, intermediate/, figures/')
    parser.add_argument('--out', required=True, type=Path, help='output folder')
    args = parser.parse_args()
    script_dir = Path(__file__).resolve().parent
    failed = []
    for script in SCRIPTS:
        started = time.time()
        process = subprocess.run([sys.executable, str(script_dir / script), '--data', str(args.data),
                                  '--out', str(args.out)])
        print(f"{'ok  ' if process.returncode == 0 else 'FAIL'} {script} ({time.time() - started:.1f} s)", flush=True)
        if process.returncode:
            failed.append(script)
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
