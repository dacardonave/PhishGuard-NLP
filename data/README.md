# Data

| Path | What it is | In git? |
|---|---|---|
| `splits/frozen_split_ids.csv` | IDs of the frozen train / test split and the held-out paraphrase sources (seed 42) | yes |
| `splits/corpus_stats.json` | Corpus size after cleaning and split sizes | yes |
| `generated/DATA_CARD.md` | Data card of the AI-generated set: prompt families, filters, leakage checks, counts | yes |
| `generated/generation_stats.json` | Generation statistics (refusals, duplicates, overlap, model, temperature, date) | yes |
| `generated/llm_emails_v1.csv` | Private. The 1,000 AI-generated emails (eval and retrain pools) with provenance | no |
| `generated/error_examples_*.csv` | Private. Examples of missed phishing and false alarms, for error analysis | no |
| `cache/llm_cache.jsonl` | Private. Every GPT-4o-mini answer of the reported run (10,851 requests) | no |

## Traditional corpus

Not stored here. The code downloads it from Hugging Face:
[`zefang-liu/phishing-email-dataset`](https://huggingface.co/datasets/zefang-liu/phishing-email-dataset), a copy of
the Kaggle "Phishing Email Detection" dataset (18,650 emails, LGPL-3.0). After cleaning: 17,436 emails.
To use a local copy instead: `python scripts/run_all.py --corpus-csv path/to/Phishing_Email.csv`.

## Why the private files matter

The cache stores each response under a hash of the exact request. With `cache/llm_cache.jsonl` in place, every
notebook and script reproduces the reported numbers exactly, makes no API calls and costs nothing.
Without it, a rerun calls the API again (about $2 in total) and generation at temperature 0.9 produces different
emails, so the numbers will differ slightly.

## Ethics

The generated emails are synthetic phishing created only for controlled academic evaluation. They use fictional
people and companies and the reserved domain `example.invalid`. Keep them private and never publish them as an
attack kit.
