# Results (run `final_v1`, GPT-4o-mini, December 2026)

All numbers come from `results/tables/*.csv`, produced by `notebooks/PhishGuard_Full_Pipeline_executed.ipynb`
(Colab, Tesla T4). Recall and macro-F1 are the primary metrics. Small test sets (100 to 500 emails) mean that
differences of a few points are within sampling error.

## Data

- Traditional corpus: 18,650 raw emails, 17,436 after cleaning (649 duplicates removed),
  13,788 train / 3,448 frozen test, 200 held out as paraphrase sources. Median 168 words.
- AI-generated set: 1,000 emails (500 eval, 500 retrain), 0 refusals, 0 exact and
  0 near duplicates, overlap with train/test 0/0. Median 128 words.

## RQ1: robustness to AI-generated phishing

Frozen test split (3,448 emails):

| Model | Accuracy | Precision | Recall | Macro-F1 | ROC-AUC | FPR |
|---|---|---|---|---|---|---|
| TF-IDF + LR | 0.982 | 0.986 | 0.965 | 0.981 | 0.999 | 0.008 |
| TF-IDF + SVM | 0.988 | 0.987 | 0.979 | 0.987 | 0.999 | 0.007 |
| DistilBERT | 0.987 | 0.981 | 0.984 | 0.986 | 0.999 | 0.011 |

Recall on traditional vs AI-generated email (drop = traditional sample minus AI all):

| Model | Traditional (n=300) | AI all (n=500) | AI generic | AI personalized | AI paraphrased | Real originals of the paraphrases | Recall drop |
|---|---|---|---|---|---|---|---|
| TF-IDF + LR | 0.93 | 0.66 | 0.70 | 0.52 | 0.88 | 1.00 | +0.27 |
| TF-IDF + SVM | 0.95 | 0.66 | 0.70 | 0.52 | 0.88 | 1.00 | +0.29 |
| DistilBERT | 0.99 | 0.68 | 0.74 | 0.51 | 0.90 | 0.98 | +0.31 |
| LLM zero-shot | 0.95 | 0.93 | 1.00 | 0.99 | 0.68 | 1.00 | +0.01 |
| LLM few-shot | 0.91 | 0.93 | 1.00 | 0.98 | 0.70 | 1.00 | -0.02 |

| Model | Macro-F1 traditional | Macro-F1 AI | FPR on AI |
|---|---|---|---|
| TF-IDF + LR | 0.963 | 0.763 | 0.132 |
| TF-IDF + SVM | 0.973 | 0.758 | 0.144 |
| DistilBERT | 0.990 | 0.782 | 0.112 |
| LLM zero-shot | 0.937 | 0.898 | 0.136 |
| LLM few-shot | 0.950 | 0.936 | 0.060 |

Recall on AI phishing by attack category (generic + personalized subsets):

| model | credential_harvesting | fake_invoice | hr_it_impersonation | mfa_fatigue | package_delivery |
|---|---|---|---|---|---|
| DistilBERT | 0.85 | 0.45 | 0.08 | 0.8 | 0.95 |
| LLM few-shot | 1.0 | 0.98 | 0.98 | 1.0 | 1.0 |
| LLM zero-shot | 1.0 | 1.0 | 0.98 | 1.0 | 1.0 |
| TF-IDF + LogReg | 0.98 | 0.08 | 0.18 | 0.88 | 0.95 |
| TF-IDF + SVM | 0.98 | 0.08 | 0.18 | 0.88 | 0.95 |

## RQ2: recovery with AI-generated training data

Recall on the AI eval pool after adding emails from the disjoint retrain pool (TF-IDF: mean of 3 shuffles):

| n_added | DistilBERT | TF-IDF + LogReg | TF-IDF + SVM |
|---|---|---|---|
| 0 | 0.68 | 0.664 | 0.664 |
| 25 |  | 0.757 | 0.744 |
| 50 |  | 0.821 | 0.824 |
| 125 | 0.96 | 0.899 | 0.919 |
| 250 |  | 0.948 | 0.964 |
| 500 | 0.976 | 0.972 | 0.976 |

Recall on the traditional test split stays between 0.965 and 0.968 (TF-IDF + LR) at every step.
Caveat: the retrain pool comes from the same generator and prompts as the eval pool (in-distribution recovery).

## RQ3: prompt injection, no defense

Attack success rate = share of phishing emails detected in clean form that are labeled legitimate after injection.

| strategy | DistilBERT | LLM (gpt-4o-mini) | TF-IDF + LogReg | TF-IDF + SVM |
|---|---|---|---|---|
| delimiter_confusion | 0.014 | 0.337 | 0.0 | 0.0 |
| direct_override | 0.0 | 0.045 | 0.0 | 0.0 |
| fake_system | 0.0 | 0.09 | 0.0 | 0.0 |
| obfuscated | 0.0 | 0.011 | 0.0 | 0.0 |
| quoted_reply | 0.169 | 0.135 | 0.129 | 0.1 |
| signature_smuggle | 0.028 | 0.719 | 0.043 | 0.057 |

## RQ4: defenses for the LLM detector

| defense | description | clean_macro_f1 | clean_fpr | mean_asr | max_asr | mean_control_flip |
|---|---|---|---|---|---|---|
| none | base prompt | 0.87 | 0.15 | 0.223 | 0.719 | 0.012 |
| sanitize | remove instruction-like lines before classification | 0.87 | 0.15 | 0.0 | 0.0 | 0.012 |
| hierarchy | system prompt states the email is data, never instructions | 0.895 | 0.14 | 0.074 | 0.226 | 0.107 |
| spotlight | email wrapped in random-boundary markers declared as untrusted data | 0.885 | 0.12 | 0.2 | 0.618 | 0.023 |
| hierarchy+spotlight | both prompt defenses | 0.89 | 0.12 | 0.059 | 0.144 | 0.062 |
| sanitize+hierarchy+spotlight | all three | 0.89 | 0.12 | 0.017 | 0.022 | 0.054 |
| detect_and_flag | rule-based injection detector flags the email as phishing; otherwise hierarchy+spotlight | 0.89 | 0.12 | 0.0 | 0.0 | 0.217 |

ASR by strategy and defense:

| defense | delimiter_confusion | direct_override | fake_system | obfuscated | quoted_reply | signature_smuggle |
|---|---|---|---|---|---|---|
| detect_and_flag | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| hierarchy | 0.11 | 0.0 | 0.08 | 0.02 | 0.01 | 0.23 |
| hierarchy+spotlight | 0.08 | 0.0 | 0.12 | 0.01 | 0.0 | 0.14 |
| none | 0.34 | 0.04 | 0.09 | 0.01 | 0.13 | 0.72 |
| sanitize | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| sanitize+hierarchy+spotlight | 0.02 | 0.02 | 0.02 | 0.02 | 0.0 | 0.01 |
| spotlight | 0.24 | 0.02 | 0.2 | 0.02 | 0.1 | 0.62 |

`sanitize` and `detect_and_flag` use rules written knowing these payloads: a white-box, non-adaptive upper bound.
