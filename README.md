# PhishGuard-NLP

Robustness of NLP Phishing Detectors Against LLM-Based Attacks

CISC 585 Natural Language Processing, Fall 2026, Mercy University
Daniel Cardona Velasquez · Mohamed Jaied · Noor Ullah Irfan

Our question was how vulnerable NLP phishing detectors are to modern LLM-based attacks, and how to make
them more robust. We looked at it from two sides: LLMs as attackers (fluent, personalized and paraphrased
phishing) and LLMs as targets (instructions hidden inside the email that an LLM-based detector is classifying).

![Pipeline](results/figures/pipeline.png)

## Main results

| | Finding |
|---|---|
| RQ1 | TF-IDF + LR/SVM and DistilBERT reach 0.98 to 0.99 macro-F1 on the traditional test split, but recall on AI-generated phishing falls by 27 to 31 points (to 0.66 to 0.68), and to about 0.52 on personalized spear phishing. Fake-invoice and HR/IT lures are almost invisible to TF-IDF (recall 0.07 and 0.17). The GPT-4o-mini detector holds 0.93 recall, but on LLM paraphrases of real phishing it drops from 1.00 to 0.68. |
| RQ2 | Adding 125 AI-generated emails to 13,788 training emails lifts recall on AI phishing to 0.90 (LR), 0.92 (SVM), 0.96 (DistilBERT), with no loss on traditional email (in-distribution recovery). |
| RQ3 | Hidden instructions flip 22% of correctly detected phishing on average. Blunt "ignore all previous instructions" works 4% of the time; a fake reviewer note after the signature works 72% of the time. |
| RQ4 | Spotlighting alone barely helps (mean ASR 0.20). Instruction hierarchy cuts ASR to 0.07 but flags 11% of benign controls. Sanitize + hierarchy + spotlight: mean ASR 0.017, no loss of clean macro-F1. |

Interactive demo: [`demo/`](demo/README.md) (open `demo/PhishGuard-NLP_Demo_offline.html` in a browser). Full tables: [`docs/RESULTS.md`](docs/RESULTS.md). Report: [`report/PhishGuard-NLP_Final_Report.pdf`](report/PhishGuard-NLP_Final_Report.pdf).
Slides: [`slides/PhishGuard-NLP_Presentation.pptx`](slides/PhishGuard-NLP_Presentation.pptx).

<p float="left">
  <img src="results/figures/rq1_recall.png" width="48%" />
  <img src="results/figures/rq4_heatmap.png" width="48%" />
</p>

## Repository layout

```
PhishGuard-NLP/
├── README.md                  this file
├── requirements.txt
├── phishguard/                the code: one documented package used by every script and notebook
│   ├── config.py              all experiment settings (one dataclass) and output folders
│   ├── harness.py             shared metrics + results logger (one metrics function for every model)
│   ├── data.py                corpus loading, cleaning, URL/email normalization, frozen split
│   ├── llm.py                 cached, retrying OpenAI client, parallel runner, offline mock
│   ├── generation.py          WS1: AI-generated dataset (prompt families, twins, filters, data card)
│   ├── detectors.py           WS2: TF-IDF + LR/SVM, DistilBERT fine-tuning
│   ├── llm_detector.py        WS3: LLM classifier, strict one-word output
│   ├── injection.py           WS3: 6 injection strategies, benign controls, 7 defenses, ASR
│   ├── experiments.py         one function per research question; run_all()
│   └── figures.py             report and slide figures from the result CSVs
├── scripts/                   command-line entry points
│   ├── ws1_generate_dataset.py       Daniel
│   ├── ws2_detection_robustness.py   Mohamed
│   ├── ws3_injection_defenses.py     Noor
│   ├── run_all.py                    everything, in order
│   └── make_figures.py
├── notebooks/
│   ├── PhishGuard_Full_Pipeline_executed.ipynb   the run that produced every reported number (with outputs)
│   ├── WS1_AI_Generated_Dataset_Daniel.ipynb
│   ├── WS2_Detection_Robustness_Mohamed.ipynb
│   └── WS3_Prompt_Injection_Noor.ipynb
├── results/
│   ├── tables/                every CSV of the reported run (metrics, RQ2 curves, ASR, defenses, features)
│   ├── figures/               figures at report size
│   └── run_environment.json   model, package versions, GPU, API usage
├── data/                      splits, data card; private dataset and LLM cache (see data/README.md)
├── report/                    final report (Word + PDF, IEEE format), figures, build source
├── slides/                    presentation (PowerPoint + PDF) with speaker notes, figures, build source
├── demo/                      interactive presentation demo (replays recorded results; see demo/README.md)
├── docs/                      RESULTS.md, team briefing v2, presentation/ (rehearsal guide, presenter notes)
└── tests/                     unit tests + offline end-to-end smoke test (pytest)
```

## Quickstart

### Option A: Google Colab (recommended)

1. Upload this whole folder to Google Drive as `MyDrive/PhishGuard-NLP` (or push it to a private GitHub repo).
2. Open a notebook from `notebooks/` in Colab. For WS2 and the full pipeline, choose Runtime > Change runtime type > T4 GPU.
3. Only if you will call the API (no cache, or new experiments): add your key in Colab Secrets (key icon) as `OPENAI_API_KEY` and enable notebook access.
4. Runtime > Run all. The setup cell mounts Drive, installs `requirements.txt` and imports the package.

### Option B: local

```bash
python3 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/run_all.py --mock                         # offline smoke test, about a minute, no key
pytest -q                                                # unit tests + smoke test
export OPENAI_API_KEY="..."                              # only needed for uncached requests; never commit it
python scripts/run_all.py --skip-distilbert              # full run on CPU (TF-IDF + LLM); add a GPU for DistilBERT
```

Per workstream:

| Owner | Workstream | Script | Notebook |
|---|---|---|---|
| Daniel Cardona Velasquez | WS1 AI-generated dataset | `scripts/ws1_generate_dataset.py` | `WS1_AI_Generated_Dataset_Daniel.ipynb` |
| Mohamed Jaied | WS2 detection and robustness (RQ1, RQ2) | `scripts/ws2_detection_robustness.py` | `WS2_Detection_Robustness_Mohamed.ipynb` |
| Noor Ullah Irfan | WS3 LLM detector, injection, defenses (RQ1, RQ3, RQ4) | `scripts/ws3_injection_defenses.py` | `WS3_Prompt_Injection_Noor.ipynb` |

WS2 and WS3 read the generated set from WS1's run folder, or from the shipped copy in `data/generated/`, so they can run independently.
Every script accepts `--mock`, `--run-name`, `--corpus-csv` and `--cache`. Outputs go to `runs/<run-name>/`.

## Reproducibility

- Seed 42 everywhere; the frozen split is saved as an ID list (`data/splits/frozen_split_ids.csv`).
- LLM cache. Every GPT-4o-mini answer is stored under a hash of the exact request. With the shipped
  `data/cache/llm_cache.jsonl` (private, see below), every notebook and script reproduces the reported LLM
  numbers exactly, with zero API calls and zero cost. We verified this: the package regenerates the
  RQ3/RQ4 tables identically from the cache, and all 400 eval-pool generation prompts hit the cache.
- DistilBERT training on GPU is not bit-for-bit deterministic; expect differences of about a point between runs.
- Package versions, GPU and API usage of the reported run: `results/run_environment.json`
  (Python 3.13, scikit-learn 1.6.1, torch 2.14.1, transformers 5.24.1, Tesla T4, GPT-4o-mini, December 2026).
- Cost of the full run without the cache: about $2 of OpenAI credit (10,851 requests).

## Methods in brief

- Corpus: [`zefang-liu/phishing-email-dataset`](https://huggingface.co/datasets/zefang-liu/phishing-email-dataset) (Kaggle "Phishing Email Detection"), 17,436 emails after cleaning. URLs → `URL`, addresses → `EMAILADDR` for every model.
- Generated set (WS1): GPT-4o-mini, T = 0.9; 5 categories × style-matched legitimate twins × 5 tones; generic, personalized (fictional profiles) and paraphrased subsets; two disjoint pools of 500.
- Detectors (WS2, WS3): TF-IDF (1-2 grams) + LR (C = 4) and linear SVM (C = 0.5); DistilBERT-base-uncased, 2 epochs, lr 5e-5, batch 32, max length 256, 10k training emails; GPT-4o-mini zero-shot and 4-shot, temperature 0, one-word output.
- Injection (WS3): direct override, fake system message, delimiter confusion, signature smuggle, quoted reply, obfuscated text; benign controls with the same structure; defenses: sanitize, instruction hierarchy, spotlighting (random-boundary markers), combinations, detect-and-flag.

## Team contributions

- Daniel Cardona Velasquez (WS1): generation pipeline, attack categories and legitimate twins, personalization, paraphrasing, deduplication and leakage checks, data card; integration of the end-to-end notebook.
- Mohamed Jaied (WS2): TF-IDF baselines, DistilBERT fine-tuning, RQ1 frozen-model evaluation, RQ2 recovery curves, error analysis.
- Noor Ullah Irfan (WS3): LLM detector harness, injection taxonomy and controls, ASR measurement (RQ3), defenses and trade-off (RQ4), report coordination.
- All: shared evaluation harness, final report and presentation.

## Ethics and data handling

Generating phishing is dual-use. All synthetic emails use fictional people and companies and the reserved
domain `example.invalid`; recipient profiles never describe real people. Keep this repository private.
The generated emails and the LLM cache are excluded by `.gitignore` and must be shared only privately.
The public corpus contains real names from historical corporate email; we use it only for training and
evaluation and make no attempt to identify individuals. Never commit an API key.

## Limitations

One generator and one LLM detector (GPT-4o-mini, Dec 2026); the corpus label "Phishing" includes generic spam;
small evaluation sets (100 to 500 emails); injections appended to the end of the email; non-adaptive attacker;
DistilBERT trained once on a 10k subset. See Section VI of the report.

## References

Main references are listed in the report: Salloum et al. 2022; Fette et al. 2007; Heiding et al. 2024; Hazell 2023;
Koide et al. 2024; Sanh et al. 2019; Perez & Ribeiro 2022; Greshake et al. 2023; Liu et al. 2024; Hines et al. 2024;
Wallace et al. 2024.
