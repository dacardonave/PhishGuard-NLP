"""WS3 (Noor Ullah Irfan): LLM detector (RQ1), prompt-injection attacks (RQ3) and defenses (RQ4).

Reads the generated set from runs/<run-name>/generated/ (or the shipped copy in data/generated/).
With the shipped LLM cache every API answer is reused, so the reported numbers are reproduced at no cost.
Outputs, in runs/<run-name>/results/: all_metrics.csv, rq3_asr_by_strategy.csv, rq4_defense_tradeoff.csv,
rq3_rq4_injection_outcomes.csv.

Examples:
  python scripts/ws3_injection_defenses.py --mock
  python scripts/ws3_injection_defenses.py
"""

from _common import parse

from phishguard.config import seed_everything
from phishguard.data import build_corpus
from phishguard.experiments import rq1_llm_detector, rq3_rq4_injection
from phishguard.generation import load_generated
from phishguard.harness import ResultsLogger
from phishguard.llm import make_client

if __name__ == "__main__":
    cfg, _ = parse(__doc__.splitlines()[0])
    seed_everything(cfg.seed)
    corpus = build_corpus(cfg)
    gen = load_generated(cfg)
    llm = make_client(cfg)
    logger = ResultsLogger(cfg.dir("results"))
    rq1_llm_detector(cfg, corpus, gen, llm, logger)
    asr, tradeoff = rq3_rq4_injection(cfg, corpus, gen, llm, logger)
    print(tradeoff.to_string(index=False))
    print("LLM usage:", llm.usage)
