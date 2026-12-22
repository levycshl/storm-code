#!/usr/bin/env python3
"""Run the analysis scripts in order."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from storm.run_dir import build_run_parser

SCRIPT_DIR = Path(__file__).resolve().parent


def main() -> None:
    parser = build_run_parser(__doc__)
    parser.add_argument("--data", type=Path, default=None, help="10_export_base.py --data (default data/)")
    parser.add_argument("--inputs", type=Path, default=None, help="10_export_base.py --inputs (default data/)")
    parser.add_argument("--merged", type=Path, required=True,
                        help="locus_model_results.csv (scripts/4_decorate.py) for 20_export_model.py")
    parser.add_argument("--llr", type=Path, required=True, help="locus_llr.csv (scripts/5_filter.py) for 20_export_model.py")
    args = parser.parse_args()
    run_root = args.run.resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    base_arguments = (["--data", str(args.data)] if args.data else []) \
        + (["--inputs", str(args.inputs)] if args.inputs else [])
    steps = [("10_export_base.py", base_arguments),
             ("20_export_model.py", ["--merged", str(args.merged), "--llr", str(args.llr)]),
             ("30_direct_test.py", []), ("31_blood_tables.py", []), ("40_joint_alleles.py", []),
             ("50_tumor_fraction_classify.py", [])]
    for script, extra_arguments in steps:
        print(f"=== {script}", flush=True)
        subprocess.run([sys.executable, str(SCRIPT_DIR / script), "--run", str(run_root)] + extra_arguments, check=True)


if __name__ == "__main__":
    main()
