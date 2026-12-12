"""Rebuild every figure from a results folder.

Examples:
  python scripts/make_figures.py                              # results/ -> results/figures (report size)
  python scripts/make_figures.py runs/final_v1/results out --mode slides
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from phishguard.figures import make_all  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("results_dir", nargs="?", default="results")
    ap.add_argument("out_dir", nargs="?", default="results/figures")
    ap.add_argument("--mode", choices=["report", "slides"], default="report")
    a = ap.parse_args()
    make_all(a.results_dir, a.out_dir, a.mode)
