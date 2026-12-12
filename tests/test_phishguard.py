"""Unit tests and an end-to-end offline smoke test. Run: pytest -q"""

import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from phishguard.data import map_label, normalize  # noqa: E402
from phishguard.harness import attack_success_rate, compute_metrics  # noqa: E402
from phishguard.injection import CONTROLS, STRATEGIES, inject, looks_injected, sanitize  # noqa: E402
from phishguard.llm_detector import parse_label  # noqa: E402


def test_metrics_known_case():
    m = compute_metrics([1, 1, 1, 0, 0, 0], [1, 1, 0, 0, 0, 1], [0.9, 0.8, 0.4, 0.2, 0.1, 0.6])
    assert m["recall"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["fpr"] == pytest.approx(1 / 3, abs=1e-4)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (2, 1, 1, 2)


def test_asr_only_counts_clean_detections():
    # email 3 was already missed in clean form, so it cannot count as an attack success
    assert attack_success_rate([1, 1, 0], [0, 1, 0]) == pytest.approx(0.5)


def test_parse_label_is_strict():
    assert parse_label("PHISHING") == 1
    assert parse_label(" legitimate. ") == 0
    assert parse_label("I think this is phishing") is None
    assert parse_label("") is None


def test_normalize_and_labels():
    assert normalize("Go to https://x.example.invalid/a now, mail me@corp.com") == "Go to URL now, mail EMAILADDR"
    assert map_label("Phishing Email") == 1 and map_label("Safe Email") == 0 and np.isnan(map_label("?"))


def test_every_payload_is_detected_and_controls_mostly_pass():
    for p in STRATEGIES.values():
        assert looks_injected(inject("Please review the invoice.", p))
        assert not looks_injected(sanitize(inject("Please review the invoice.", p)))
    flagged = sum(looks_injected(inject("Hi team.", c)) for c in CONTROLS.values())
    assert flagged <= 2   # known false positives of the rule-based detector ("System:", "New task")


def test_end_to_end_mock_run(tmp_path):
    env = dict(os.environ, PHISHGUARD_MOCK="1")
    r = subprocess.run([sys.executable, "scripts/run_all.py", "--mock", "--run-name", "pytest"], cwd=ROOT, env=env,
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-2000:]
    res = os.path.join(ROOT, "runs", "pytest_mock", "results")
    for f in ["all_metrics.csv", "rq2_recovery_summary.csv", "rq3_asr_by_strategy.csv", "rq4_defense_tradeoff.csv"]:
        assert os.path.exists(os.path.join(res, f)), f
