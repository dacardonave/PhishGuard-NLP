# Mohamed: Presenter Notes for PhishGuard-NLP (WS2, slides 5 to 8)

December 12, 2026 · Daniel Cardona Velasquez

You present slides 5 to 8 (about 4 minutes): the robustness drop (RQ1), why it happens, the paraphrase surprise, and recovery with AI training data (RQ2). Your one message: detectors that score 0.98 on the benchmark miss a third of AI-written phishing, and a little synthetic training data fixes most of it.

## Your part at a glance

| Item | Detail |
| --- | --- |
| Slides | 5, 6, 7, 8 (after Daniel, before Noor) |
| Time | 1:15 + 1:00 + 0:45 + 1:00 = 4:00 |
| Models you own | TF-IDF + Logistic Regression, TF-IDF + linear SVM, DistilBERT |
| Code | phishguard/detectors.py, rq1\_trained\_models() and rq2\_recovery() in phishguard/experiments.py, scripts/ws2\_detection\_robustness.py |
| Notebook | notebooks/WS2\_Detection\_Robustness\_Mohamed.ipynb |
| Result files | results/tables/all\_metrics.csv, rq1\_recall\_by\_category.csv, tfidf\_top\_features.csv, rq2\_recovery\_summary.csv |
| Report sections | IV-A (detectors), V-A (RQ1), V-B (RQ2), V-E (error analysis) |

## Slide-by-slide notes

### Slide 5: RQ1, 98% on the benchmark, 66% on AI phishing (1:15)

On screen: a bar chart of recall for the five detectors, light blue for traditional emails and orange for AI-generated emails; three big numbers on the right (−31 pts, 0.52, 0.93).

Say: "On the classic benchmark all three trained models are near perfect: macro-F1 0.98 to 0.99 on 3,448 test emails. On the AI-written emails recall drops 27 to 31 points, to about 0.66. On personalized spear phishing it is 0.52, so half the attacks get through. The GPT-4o-mini detector, zero-shot or few-shot, stays at 0.93."

Point at: the gap between the light-blue and orange bars for the first three models, then the two LLM bars on the right where the gap disappears.

### Slide 6: Why the models learned where emails came from (1:00)

On screen: a heatmap of recall by attack category and model; two cards on the right (missed business pretexts, top TF-IDF features).

Say: "Breaking it down by category explains the drop. Credential and delivery lures are still caught. Fake invoices are at 0.07 recall and HR or IT impersonation at 0.17, because they read like ordinary business mail. The strongest features tell you why: old spam words like 'click here', 'free' and 'money' on one side, and Enron names and years like 2001 on the other. The classifiers learned the source corpora more than the tactics of a lure."

Point at: the pale cells in the Invoice and HR/IT columns, then the feature card.

### Slide 7: Paraphrasing flips the picture (0:45)

On screen: recall on 50 real phishing emails before (light blue) and after LLM paraphrasing (orange).

Say: "One surprise: we took 50 real phishing emails that no model had seen and paraphrased them with the LLM. Every model catches the originals. After paraphrasing, the trained models still get 0.88 to 0.90, but the LLM detector drops to 0.68. Our hypothesis is that much of the corpus 'phishing' is generic spam, and a fluent rewrite looks like normal marketing. So the two families fail on different emails."

Point at: the two right-hand pairs, where the orange bar falls to 0.68 and 0.70.

### Slide 8: RQ2, 125 AI emails close most of the gap (1:00)

On screen: a line chart of recall on the AI test set as AI emails are added to training (+0 to +500), for TF-IDF + LR and SVM; DistilBERT numbers on the right.

Say: "Recovery is cheap. Adding just 125 AI emails to 13,788 training emails takes TF-IDF from 0.66 to 0.90 and DistilBERT to 0.96, without hurting traditional email. The honest caveat: those emails come from the same generator as the test set, so this is the best case."

Point at: the steep part of the curve between +0 and +125, then the flat top.

Hand-off: "Noor will now show the other side: attacking the LLM detector itself."

## Your code explained

If the instructor opens the repository, these are the pieces to walk through.

1. Data in (phishguard/data.py, shared). build\_corpus() loads the Hugging Face dataset, maps "Phishing Email"/"Safe Email" to 1/0, drops short and duplicate texts, replaces URLs with URL and addresses with EMAILADDR, holds out 200 paraphrase sources, then makes one stratified 80/20 split with seed 42. Every model reads the text\_norm column.
2. TF-IDF baselines (detectors.py, fit\_tfidf). One TfidfVectorizer: word 1-2 grams, min\_df=2, max\_df=0.95, sublinear TF, up to 300,000 features. Two linear models on the same matrix: LogisticRegression(C=4) and LinearSVC(C=0.5). predict\_tfidf() returns labels and a score (probability for LR, margin for SVM) for ROC-AUC.
3. Interpretability (top\_features). Sorts the LR coefficients and returns the 25 strongest n-grams per class; that table is the source for slide 6.
4. DistilBERT (DistilBERTClassifier). distilbert-base-uncased with a 2-class head, fine-tuned with a plain PyTorch loop: AdamW (lr 5e-5, weight decay 0.01), linear warm-up over 6% of steps, gradient clipping at 1.0, fp16 on GPU, batch 32, max length 256, 2 epochs. Training data: a class-proportional sample of 10,000 training emails (distilbert\_train\_sample). We avoided the Hugging Face Trainer so the code works across library versions.
5. RQ1 (experiments.rq1\_trained\_models). Trains the three models once on the frozen split and evaluates them on: the full test split, the 300-email traditional sample shared with the LLM, the AI eval pool (all, generic, personalized, paraphrased) and the real originals of the paraphrases. Every evaluation goes through one metrics function (harness.compute\_metrics) and is logged to all\_metrics.csv; recall per attack category is saved for slide 6.
6. RQ2 (experiments.rq2\_recovery). Shuffles the 500-email retrain pool (3 seeds), adds the first 0, 25, 50, 125, 250 or 500 emails to training, refits vectorizer and models each time, and scores both the AI eval pool and the traditional test split. DistilBERT is retrained at 125 and 500 added emails. The retrain pool never touches the eval pool.

To run it yourself: open the WS2 notebook in Colab with a T4 GPU and choose Run all, or locally run python scripts/ws2\_detection\_robustness.py --skip-distilbert for a CPU-only check.

## Backup answers for deeper questions

| Question | Answer |
| --- | --- |
| Why compare on 300 emails and not the full test set? | The LLM costs money per email, so all five detectors are compared on the same stratified 300 (150 per class). Full-test numbers for your models are in Table III: macro-F1 0.981 (LR), 0.987 (SVM), 0.986 (DistilBERT), ROC-AUC 0.999. |
| Why didn't DistilBERT beat TF-IDF on AI emails? | It was fine-tuned on the same old corpus, so it learned the same shortcuts. A stronger architecture can't fix biased training data; RQ2 shows the data fix works. |
| Why only 10,000 emails and 2 epochs for DistilBERT? | Free Colab GPU time. It already reaches 0.986 macro-F1 on the full test split, so more training would not change the RQ1 story. |
| Is the 125-email recovery real? | Only in distribution: the retrain pool shares the generator and prompt families with the test pool. Lures from another model or prompt style would probably recover less. |
| Why do false alarms rise on AI emails? | FPR goes from under 0.02 to 0.11 to 0.14. Legitimate shipping and MFA notices use 'delivery', 'tracking' and 'verify', which the old corpus tied to phishing; 15 of the first 20 LR false alarms were shipping notices. |
| Why does the SVM have the same recall as LR on AI data? | Both are linear models on the same TF-IDF features, so they rank emails almost identically; both give 0.66 overall and 0.52 on personalized lures. |
| Why recall and macro-F1 as main metrics? | A missed phish costs more than a false alarm, so recall comes first; macro-F1 weighs both classes equally despite the 37% phishing share. |
| Do the RQ2 error bands matter? | The bands are ±1 standard deviation over 3 shuffles; at 25 to 125 added emails the spread is 3 to 5 points, so which emails you add matters when the budget is small. |
| Could the drop just be the URL token? | Every model sees URLs replaced by the same token in all data, traditional and generated, so the domain can't give the label away. The token does appear among top legitimate features, which we note as a corpus artifact. |
