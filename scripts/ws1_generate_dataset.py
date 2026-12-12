"""WS1 (Daniel Cardona Velasquez): build the AI-generated email dataset.

Outputs, in runs/<run-name>/generated/:
  llm_emails_v1.csv      1,000 emails (eval and retrain pools) with full provenance per row
  generation_stats.json  refusals, duplicates, leakage checks, model, temperature, date
  DATA_CARD.md           data card

Examples:
  python scripts/ws1_generate_dataset.py --mock      # offline smoke test, no API key
  python scripts/ws1_generate_dataset.py             # real run; reuses data/cache/llm_cache.jsonl (free)
"""

from _common import parse

from phishguard.config import seed_everything
from phishguard.experiments import run_ws1

if __name__ == "__main__":
    cfg, _ = parse(__doc__.splitlines()[0])
    seed_everything(cfg.seed)
    run_ws1(cfg)
