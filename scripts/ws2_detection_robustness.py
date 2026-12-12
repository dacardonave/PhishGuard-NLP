"""WS2 (Mohamed Jaied): TF-IDF and DistilBERT detectors, RQ1 robustness drop and RQ2 recovery curves.

Reads the generated set from runs/<run-name>/generated/ (or the shipped copy in data/generated/).
Outputs, in runs/<run-name>/results/: all_metrics.csv, results.csv, rq1_recall_by_category.csv,
tfidf_top_features.csv, rq2_recovery_runs.csv, rq2_recovery_summary.csv.

Examples:
  python scripts/ws2_detection_robustness.py --mock
  python scripts/ws2_detection_robustness.py --skip-distilbert     # CPU only
  python scripts/ws2_detection_robustness.py                       # full run, GPU recommended
"""

from _common import parse

from phishguard.config import seed_everything
from phishguard.data import build_corpus
from phishguard.experiments import rq1_trained_models, rq2_recovery
from phishguard.generation import load_generated
from phishguard.harness import ResultsLogger

if __name__ == "__main__":
    cfg, a = parse(__doc__.splitlines()[0], distilbert=True)
    seed_everything(cfg.seed)
    corpus = build_corpus(cfg)
    gen = load_generated(cfg)
    logger = ResultsLogger(cfg.dir("results"))
    trained = rq1_trained_models(cfg, corpus, gen, logger, with_distilbert=not a.skip_distilbert)
    print(rq2_recovery(cfg, corpus, gen, logger, trained, with_distilbert=not a.skip_distilbert).to_string())
