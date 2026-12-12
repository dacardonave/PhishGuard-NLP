"""Run the whole project: WS1 -> WS2 -> WS3 -> figures (same as notebooks/PhishGuard_Full_Pipeline_executed.ipynb).

Examples:
  python scripts/run_all.py --mock                 # offline smoke test in about a minute
  python scripts/run_all.py --run-name rerun       # full run; cached LLM answers are free
"""

from _common import parse

from phishguard.experiments import run_all

if __name__ == "__main__":
    cfg, a = parse(__doc__.splitlines()[0], distilbert=True)
    run_all(cfg, with_distilbert=not a.skip_distilbert)
