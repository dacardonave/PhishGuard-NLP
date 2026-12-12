"""Traditional corpus: loading, cleaning, normalization and the frozen split.

Source: Hugging Face ``zefang-liu/phishing-email-dataset`` (a copy of the Kaggle "Phishing Email Detection"
dataset), 18,650 emails labeled "Safe Email" or "Phishing Email".

Preprocessing shared by every model: URLs become the token ``URL`` and email addresses ``EMAILADDR``.
This removes link-domain artifacts (generated emails use the reserved domain ``example.invalid``), so
detectors have to judge the language, not the link.

Split protocol (leakage rules):
1. Real emails used as paraphrase sources are held out of BOTH training and test.
2. One stratified 80/20 split with seed 42, saved as an ID list and never changed.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import Config

URL_RE = re.compile(r"(https?://\S+|www\.\S+|\b[\w-]+\.invalid\S*)", re.I)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")


def normalize(text) -> str:
    """Replace URLs and email addresses with placeholder tokens and collapse whitespace."""
    t = URL_RE.sub(" URL ", str(text))
    t = EMAIL_RE.sub(" EMAILADDR ", t)
    return " ".join(t.split())


def map_label(v):
    """Map raw labels ("Phishing Email", "Safe Email", 0/1, spam/ham...) to 1/0; unknown -> NaN."""
    if pd.isna(v):
        return np.nan
    if isinstance(v, (int, float, np.integer, np.floating)):
        return int(v)
    s = str(v).strip().lower()
    if s in ("0", "1"):
        return int(s)
    if any(w in s for w in ("phish", "spam", "malicious", "fraud")):
        return 1
    if any(w in s for w in ("safe", "legit", "ham", "benign", "normal")):
        return 0
    return np.nan


def make_mock_corpus(n: int = 1600, seed: int = 42) -> pd.DataFrame:
    """Tiny synthetic corpus with the same columns as the real one (offline tests only)."""
    rng = random.Random(seed)
    ph = ["verify your account now", "your password expires today", "urgent invoice attached pay now",
          "click the link to restore access", "your mailbox is full confirm credentials", "wire transfer needed"]
    lg = ["meeting moved to thursday", "attached are the minutes", "please review the draft budget",
          "lunch with the team friday", "the quarterly report is ready", "enron gas desk schedule update"]
    rows = []
    for i in range(n):
        lab = i % 2
        words = rng.sample(ph if lab else lg, 3) + rng.sample(ph + lg, 1)
        filler = " ".join(rng.choice(["the", "and", "office", "today", "please", "team", "note"]) for _ in range(40))
        rows.append({"Email Text": f"Hello, {'. '.join(words)}. {filler}. Visit http://site{i}.com thanks {i}",
                     "Email Type": "Phishing Email" if lab else "Safe Email"})
    return pd.DataFrame(rows)


def load_raw(cfg: Config) -> pd.DataFrame:
    """Load the raw corpus from Hugging Face, a local CSV, or the mock generator."""
    if cfg.mock:
        return make_mock_corpus(seed=cfg.seed)
    if cfg.corpus_csv:
        return pd.read_csv(cfg.corpus_csv)
    from datasets import load_dataset
    return load_dataset(cfg.hf_dataset)["train"].to_pandas()


def detect_columns(raw: pd.DataFrame):
    """Find the text and label columns whatever they are called."""
    low = {c: c.lower().strip() for c in raw.columns}
    text_col = next((c for c in raw.columns if low[c] in ("text", "email text", "body", "email", "message", "content")),
                    None) or next((c for c in raw.columns if "text" in low[c] or "body" in low[c]), None)
    label_col = next((c for c in raw.columns if low[c] in ("label", "email type", "type", "class", "target")), None) \
        or next((c for c in raw.columns if "label" in low[c] or "type" in low[c]), None)
    if not (text_col and label_col):
        raise ValueError(f"Could not detect text/label columns in {list(raw.columns)}")
    return text_col, label_col


@dataclass
class Corpus:
    """Cleaned corpus plus the frozen split and the held-out paraphrase sources."""
    df: pd.DataFrame          # all cleaned emails (text, label, text_norm, doc_id, n_words)
    train_df: pd.DataFrame
    test_df: pd.DataFrame
    para_src: pd.DataFrame    # real emails held out for paraphrasing; column ``pool`` = eval | retrain
    stats: dict


def build_corpus(cfg: Config, verbose: bool = True) -> Corpus:
    """Load, clean, deduplicate, hold out paraphrase sources and make the frozen 80/20 split.

    Deterministic for a given corpus and seed, so every workstream rebuilds exactly the same split.
    """
    raw = load_raw(cfg)
    text_col, label_col = detect_columns(raw)
    if verbose:
        print(f"Raw shape {raw.shape}; text column '{text_col}', label column '{label_col}'")
        print(raw[label_col].value_counts(dropna=False).head(10).to_string())

    df = pd.DataFrame({"text": raw[text_col].astype(str), "label": raw[label_col].map(map_label)})
    stats = {"raw_rows": int(len(df))}
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)
    df["text"] = df["text"].str.strip()
    df = df[(df["text"].str.len() >= 20) & (df["text"].str.lower() != "empty")]
    df["text_norm"] = df["text"].map(normalize)
    before = len(df)
    df = df.drop_duplicates("text_norm").reset_index(drop=True)
    stats.update({"after_cleaning": int(len(df)), "duplicates_removed": int(before - len(df))})
    if set(df["label"].unique()) != {0, 1}:
        raise ValueError("Both classes are required after label mapping")
    df["doc_id"] = ["T" + hashlib.md5(t.encode()).hexdigest()[:10] for t in df["text_norm"]]
    df["n_words"] = df["text_norm"].str.split().str.len()

    # Paraphrase sources: real emails of reasonable length, held out of both train and test.
    cand = df[df["text"].str.len().between(200, 3000)]
    pool_ids = {"eval": [], "retrain": []}
    for lab in (0, 1):
        ids = cand[cand["label"] == lab]["doc_id"].sample(2 * cfg.n_paraphrase, random_state=cfg.seed + lab).tolist()
        pool_ids["eval"] += ids[:cfg.n_paraphrase]
        pool_ids["retrain"] += ids[cfg.n_paraphrase:]
    held = set(pool_ids["eval"]) | set(pool_ids["retrain"])
    para_src = df[df["doc_id"].isin(held)].copy()
    para_src["pool"] = np.where(para_src["doc_id"].isin(pool_ids["eval"]), "eval", "retrain")
    main = df[~df["doc_id"].isin(held)].reset_index(drop=True)

    train_df, test_df = train_test_split(main, test_size=0.2, random_state=cfg.seed, stratify=main["label"])
    train_df, test_df = train_df.reset_index(drop=True), test_df.reset_index(drop=True)
    stats.update({"paraphrase_holdout": int(len(para_src)), "train": int(len(train_df)), "test": int(len(test_df)),
                  "train_phish_share": round(float(train_df["label"].mean()), 4),
                  "median_words": int(df["n_words"].median())})

    out = cfg.dir("data")
    pd.concat([pd.DataFrame({"doc_id": train_df["doc_id"], "split": "train"}),
               pd.DataFrame({"doc_id": test_df["doc_id"], "split": "test"}),
               pd.DataFrame({"doc_id": para_src["doc_id"], "split": "paraphrase_" + para_src["pool"]})]
              ).to_csv(os.path.join(out, "frozen_split_ids.csv"), index=False)
    json.dump(stats, open(os.path.join(out, "corpus_stats.json"), "w"), indent=2)
    if verbose:
        print(json.dumps(stats, indent=2))
    return Corpus(df, train_df, test_df, para_src, stats)


def stratified_sample(df: pd.DataFrame, col: str, n_per_group: int, seed: int) -> pd.DataFrame:
    """Up to ``n_per_group`` rows from each value of ``col`` (pandas-version independent)."""
    return pd.concat([g.sample(min(len(g), n_per_group), random_state=seed) for _, g in df.groupby(col)])
