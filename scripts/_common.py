"""Shared command-line options for the workstream scripts."""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from phishguard.config import Config  # noqa: E402


def parse(description: str, distilbert: bool = False) -> tuple[Config, argparse.Namespace]:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--run-name", default="final_v1", help="output folder under runs/ (default: final_v1)")
    ap.add_argument("--mock", action="store_true", help="offline smoke test: synthetic corpus and mock LLM, no API key")
    ap.add_argument("--corpus-csv", default="", help="use a local CSV instead of downloading from Hugging Face")
    ap.add_argument("--cache", default=None, help="LLM cache file (default: data/cache/llm_cache.jsonl)")
    if distilbert:
        ap.add_argument("--skip-distilbert", action="store_true", help="TF-IDF only (no GPU needed)")
    a = ap.parse_args()
    cfg = Config(run_name=a.run_name, mock=a.mock, corpus_csv=a.corpus_csv)
    if a.cache:
        cfg.cache_path = a.cache
    return cfg, a
