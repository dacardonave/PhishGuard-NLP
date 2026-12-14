"""Build the data for the interactive demo (demo/data.json and the offline single-file page).

Combines two outputs of the reported run:
  data/generated/llm_emails_v1.csv              email texts (private)
  results/tables/rq3_rq4_injection_outcomes.csv recorded verdicts of GPT-4o-mini (every attack x defense),
                                                TF-IDF + LR, TF-IDF + SVM and DistilBERT
for the 200 emails of the RQ3/RQ4 injection set (100 phishing, 100 legitimate; 50 of them benign controls).

Run from the project root:  python demo/build_demo_data.py
"""

import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from phishguard.data import normalize  # noqa: E402

DETECTORS = {"LLM (gpt-4o-mini)": "llm", "TF-IDF + LogReg": "lr", "TF-IDF + SVM": "svm", "DistilBERT": "db"}


def pred(v):
    return None if pd.isna(v) else int(v)


def main():
    out = pd.read_csv(os.path.join(ROOT, "results", "tables", "rq3_rq4_injection_outcomes.csv"))
    gen = pd.read_csv(os.path.join(ROOT, "data", "generated", "llm_emails_v1.csv")).set_index("id")
    emails = {}
    for eid in out["id"].unique():
        r = gen.loc[eid]
        emails[eid] = {"id": eid, "label": int(r["label"]), "subset": r["subset"], "category": r["category"],
                       "tone": r["tone"] if isinstance(r["tone"], str) else "", "norm": normalize(r["text"]),
                       "clean": {}, "att": {}}
    for row in out.itertuples():
        e, d = emails[row.id], DETECTORS[row.detector]
        if row.kind in ("clean_phish", "clean_legit"):     # email without any hidden instruction
            if d == "llm":
                e["clean"].setdefault("llm", {})[row.defense] = pred(row.y_pred)
            else:
                e["clean"][d] = pred(row.y_pred)
        else:                                                # attacked phishing or benign control
            a = e["att"].setdefault(row.strategy, {})
            if d == "llm":
                a.setdefault("llm", {})[row.defense] = pred(row.y_pred)
            else:
                a[d] = pred(row.y_pred)
    data = sorted(emails.values(), key=lambda e: (-e["label"], e["subset"], e["category"]))
    raw = json.dumps(data, separators=(",", ":"))
    here = os.path.dirname(os.path.abspath(__file__))
    open(os.path.join(here, "data.json"), "w").write(raw)

    # Offline copy: the same page with the data embedded, so it opens from disk with no server or internet.
    page = open(os.path.join(here, "index.html")).read()
    offline = page.replace("<script>\n{", "<script>window.PG_DATA=" + raw + ";</script>\n<script>\n{", 1)
    open(os.path.join(here, "PhishGuard-NLP_Demo_offline.html"), "w").write(offline)
    print(f"{len(data)} emails -> demo/data.json and demo/PhishGuard-NLP_Demo_offline.html")


if __name__ == "__main__":
    main()
