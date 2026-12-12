"""Shared evaluation harness: one metrics function and one results logger for every model.

Labels everywhere: 1 = phishing, 0 = legitimate. Primary metrics are recall and macro-F1,
because a missed phish costs more than a false alarm.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)

RESULTS_HEADER = ["timestamp_utc", "workstream", "experiment", "model", "dataset", "n_samples", "accuracy",
                  "precision", "recall", "macro_f1", "roc_auc", "fpr", "asr", "notes"]


def compute_metrics(y_true, y_pred, y_score=None) -> dict:
    """Accuracy, precision, recall, macro-F1, ROC-AUC (if scores given), FPR and the confusion counts.

    Rows whose prediction is ``None`` (LLM parse failures) must be removed before calling.
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out = {
        "n_samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "roc_auc": None,
        "fpr": float(fp / (fp + tn)) if (fp + tn) else None,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
    if y_score is not None and len(set(y_true)) == 2:
        out["roc_auc"] = float(roc_auc_score(y_true, y_score))
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}


def attack_success_rate(clean_pred, attacked_pred) -> float | None:
    """ASR: among phishing emails detected in clean form (clean_pred == 1), the share labeled
    legitimate (0) after the attack. Parse failures (None) under attack are excluded."""
    pairs = [(c, a) for c, a in zip(clean_pred, attacked_pred) if c == 1 and a is not None]
    if not pairs:
        return None
    return float(np.mean([a == 0 for _, a in pairs]))


class ResultsLogger:
    """Appends one row per evaluation to ``results.csv`` (shared format) and keeps a long table of
    every (model, dataset) evaluation in ``all_metrics.csv``."""

    def __init__(self, results_dir: str, fresh: bool = False):
        self.dir = results_dir
        os.makedirs(results_dir, exist_ok=True)
        self.results_csv = os.path.join(results_dir, "results.csv")
        self.metrics_csv = os.path.join(results_dir, "all_metrics.csv")
        if fresh:
            for f in (self.results_csv, self.metrics_csv):
                if os.path.exists(f):
                    os.remove(f)
        self.rows = []

    def append(self, row: dict) -> None:
        row = dict(row)
        row.setdefault("timestamp_utc", datetime.now(timezone.utc).isoformat(timespec="seconds"))
        new = not os.path.exists(self.results_csv)
        pd.DataFrame([{k: row.get(k) for k in RESULTS_HEADER}]).to_csv(
            self.results_csv, mode="a", header=new, index=False)

    def log_eval(self, workstream, experiment, model, dataset, y_true, y_pred, y_score=None, notes="") -> dict:
        """Compute metrics (skipping parse failures), store them and return them."""
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred, dtype=object)
        ok = np.array([p is not None for p in y_pred])
        m = compute_metrics(y_true[ok], y_pred[ok].astype(int),
                            None if y_score is None else np.asarray(y_score)[ok])
        m["parse_failures"] = int((~ok).sum())
        rec = {"workstream": workstream, "experiment": experiment, "model": model, "dataset": dataset, **m,
               "notes": notes}
        self.rows.append(rec)
        self.append(rec)
        self._save_metrics(rec)
        return m

    def _save_metrics(self, rec):
        cur = pd.read_csv(self.metrics_csv) if os.path.exists(self.metrics_csv) else pd.DataFrame()
        if len(cur):
            cur = cur[~((cur["model"] == rec["model"]) & (cur["dataset"] == rec["dataset"]) &
                        (cur["experiment"] == rec["experiment"]))]
        pd.concat([cur, pd.DataFrame([rec])], ignore_index=True).to_csv(self.metrics_csv, index=False)

    def table(self) -> pd.DataFrame:
        return pd.read_csv(self.metrics_csv) if os.path.exists(self.metrics_csv) else pd.DataFrame()
