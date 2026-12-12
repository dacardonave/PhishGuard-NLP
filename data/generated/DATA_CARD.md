# Data card: PhishGuard-NLP AI-generated email set v1

- Generator: `gpt-4o-mini` via OpenAI API, temperature 0.9, generated 2026-12-12
- Prompt families: P_PHISH_GEN, P_PHISH_PERS, P_LEGIT_GEN, P_LEGIT_PERS, P_PARA (full text in the notebook)
- Attack categories: credential_harvesting, fake_invoice, hr_it_impersonation, package_delivery, mfa_fatigue
- Tones sampled identically for both classes: formal, friendly, brief and direct, urgent but polite, casual
- Recipient profiles: fictional combinations of name, role, company and context; never real people
- Paraphrase sources: real emails held out of both the training and test splits
- Quality filters: refusal filter (0 removed), API failures (0), exact duplicates (0), near-duplicates at cosine > 0.9 (0)
- Leakage check: exact overlap with train = 0, with test = 0
- Pools: `eval` is used only for testing (RQ1, RQ3, RQ4); `retrain` is used only for RQ2. They never mix.
- Every row stores generator, prompt_id, model, temperature, tone, recipient_profile and source_id.
- Ethics: synthetic, private, labeled synthetic, links use the reserved domain example.invalid.

## Counts

```
                      legitimate  phishing
pool    subset                            
eval    generic              100       100
        paraphrased           50        50
        personalized         100       100
retrain generic              100       100
        paraphrased           50        50
        personalized         100       100
```