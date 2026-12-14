# Interactive demo

A presentation demo that replays the real recorded results of the run; it makes no live API calls.

- **Detector showdown**: pick one of the 200 AI-generated emails of the injection test set and compare the
  verdicts of GPT-4o-mini, TF-IDF + Logistic Regression, TF-IDF + SVM and DistilBERT with the true label.
- **Injection lab**: pick a phishing email (or a benign control), a hidden instruction and a defense. The page
  shows exactly what GPT-4o-mini received, its recorded answer, and the attack success rate over all emails.

## Files

| File | What it is |
|---|---|
| `index.html` | The page; loads `data.json` |
| `data.json` | Email texts + recorded verdicts (built by the script below) |
| `PhishGuard-NLP_Demo_offline.html` | Single file with the data embedded: open it in any browser, no internet needed |
| `build_demo_data.py` | Rebuilds the two files above from `data/generated/llm_emails_v1.csv` and `results/tables/rq3_rq4_injection_outcomes.csv` |

## Run it

- Easiest: double-click `PhishGuard-NLP_Demo_offline.html`.
- Or serve the folder: `python -m http.server 8000 --directory demo`, then open http://localhost:8000.
- To rebuild the data: `python demo/build_demo_data.py` (needs the private generated dataset in `data/generated/`).

The numbers match the report: e.g. "Note after the signature" with no defense succeeds on 64 of 89 emails (72%),
and with sanitize + hierarchy + spotlight on 1 of 90.

Note: `data.json` and the offline page contain synthetic phishing emails (fictional names, links on
`example.invalid`). Keep this repository private.
