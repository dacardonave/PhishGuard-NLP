"""Run configuration and output folders.

All experiment sizes live in one dataclass so that every workstream uses the same values.
The defaults are the exact settings of the reported run (``final_v1``).
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass, field, asdict
from typing import List

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@dataclass
class Config:
    """Experiment settings. Change a value here (or pass a keyword) to change it everywhere."""

    run_name: str = "final_v1"
    seed: int = 42
    mock: bool = False                      # offline smoke test: synthetic corpus + mock LLM

    # Data
    hf_dataset: str = "zefang-liu/phishing-email-dataset"
    corpus_csv: str = ""                    # optional local CSV instead of Hugging Face

    # LLM
    llm_candidates: List[str] = field(default_factory=lambda: ["gpt-4o-mini", "gpt-4.1-mini", "gpt-5-mini"])
    gen_temperature: float = 0.9
    max_workers: int = 8
    llm_max_chars: int = 2500

    # WS1 generation sizes, per pool (two disjoint pools: eval and retrain)
    n_generic_per_cat: int = 20             # per class per category
    n_personal_per_cat: int = 20            # per class per category
    n_paraphrase: int = 50                  # per class

    # WS3 evaluation sizes
    llm_trad_sample: int = 300
    inj_n_phish: int = 100
    inj_n_control: int = 50
    def_n_clean_legit: int = 100

    # WS2 DistilBERT
    distilbert_name: str = "distilbert-base-uncased"
    distilbert_train_max: int = 10000
    distilbert_max_len: int = 256
    distilbert_epochs: int = 2
    distilbert_batch: int = 32
    distilbert_lr: float = 5e-5

    # WS2 RQ2
    rq2_fractions: List[float] = field(default_factory=lambda: [0.0, 0.05, 0.10, 0.25, 0.50, 1.0])
    rq2_seeds: List[int] = field(default_factory=lambda: [0, 1, 2])
    rq2_distilbert_fractions: List[float] = field(default_factory=lambda: [0.25, 1.0])

    # Folders (relative paths are resolved against the project root)
    runs_dir: str = "runs"
    cache_path: str = "data/cache/llm_cache.jsonl"   # shipped cache: reproduces the reported run for free

    def __post_init__(self):
        if os.environ.get("PHISHGUARD_MOCK") == "1":
            self.mock = True
        if self.mock:
            self.n_generic_per_cat, self.n_personal_per_cat, self.n_paraphrase = 4, 4, 10
            self.llm_trad_sample, self.inj_n_phish, self.inj_n_control, self.def_n_clean_legit = 40, 20, 10, 20
            self.distilbert_train_max, self.distilbert_max_len = 400, 64
            self.distilbert_epochs, self.distilbert_batch = 1, 16
            self.rq2_seeds = [0, 1]
            self.run_name = self.run_name + "_mock"
            self.cache_path = os.path.join(self.runs_dir, self.run_name, "cache", "llm_cache.jsonl")

    # Folders
    def path(self, *parts: str) -> str:
        p = os.path.join(*parts)
        return p if os.path.isabs(p) else os.path.join(PROJECT_ROOT, p)

    @property
    def run_dir(self) -> str:
        return self.path(self.runs_dir, self.run_name)

    def dir(self, name: str) -> str:
        """Run sub-folder: data, generated, results, figures or cache (created on demand)."""
        d = os.path.join(self.run_dir, name)
        os.makedirs(d, exist_ok=True)
        return d

    @property
    def cache_file(self) -> str:
        f = self.path(self.cache_path)
        os.makedirs(os.path.dirname(f), exist_ok=True)
        return f

    def generated_csv(self) -> str:
        """Generated dataset: this run's copy if it exists, otherwise the shipped private copy."""
        own = os.path.join(self.run_dir, "generated", "llm_emails_v1.csv")
        if os.path.exists(own) or self.mock:
            return own
        return self.path("data", "generated", "llm_emails_v1.csv")

    def to_dict(self):
        return asdict(self)


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and (if installed) PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def in_colab() -> bool:
    try:
        import google.colab  # noqa: F401  (presence check only)
        return True
    except ImportError:
        return False
