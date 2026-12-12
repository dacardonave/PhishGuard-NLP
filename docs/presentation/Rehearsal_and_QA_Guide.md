# PhishGuard-NLP Presentation Rehearsal and Q&A Guide

December 12, 2026 · Daniel Cardona Velasquez

The talk runs about 11 minutes across 12 slides: Noor opens and covers injection (about 4:45), Daniel covers the dataset (about 2:15), Mohamed covers detection and recovery (about 4:00). Speaker notes in the .pptx match this guide.

## Run of show

| Slide | Title | Presenter | Time |
| --- | --- | --- | --- |
| 1 | Title | Noor | 0:30 |
| 2 | Two sides of the same threat | Noor | 1:00 |
| 3 | One reproducible pipeline, end to end | Daniel | 0:45 |
| 4 | WS1: 1,000 AI emails built so models can't cheat | Daniel | 1:30 |
| 5 | RQ1: 98% on the benchmark, 66% on AI phishing | Mohamed | 1:15 |
| 6 | Why: the models learned where emails came from | Mohamed | 1:00 |
| 7 | Paraphrasing flips the picture | Mohamed | 0:45 |
| 8 | RQ2: 125 AI emails close most of the gap | Mohamed | 1:00 |
| 9 | RQ3: attacks disguised as email content win | Noor | 1:15 |
| 10 | RQ4: layered defenses work, at a cost | Noor | 1:15 |
| 11 | What we learned | Noor | 0:45 |
| 12 | Thank you. Questions? | All | Q&A |

## Rehearsal plan

1. Each person reads their section of this guide and the speaker notes for their slides, then says their part out loud once alone with a timer.
2. One full run-through together, timed. If it goes over 12 minutes, cut words, not slides.
3. Practice the hand-offs: each presenter ends with one sentence that introduces the next part (for example Daniel: "Mohamed will show what this data does to the detectors").
4. Q&A drill: one person reads questions from this guide at random, the owner answers in under 30 seconds.
5. Before presenting, open the .pptx on the presentation computer and check fonts and charts render correctly; keep the PDF version as a backup.

## Noor: opening (slides 1 and 2)

Goal: in 90 seconds, the audience knows the question, the two sides of the threat and the four research questions.

**Script, slide 1.** "We are PhishGuard-NLP. Our question is whether NLP phishing detectors survive attacks written by large language models. Each of us presents our own workstream: Daniel the dataset, Mohamed the detectors, and I'll cover prompt injection and defenses."

**Script, slide 2.** "LLMs change phishing on two sides. Attackers use them to write fluent, personalized lures that don't look like the spam our detectors learned from. Defenders now use LLMs as classifiers, and an email can carry hidden instructions to that classifier. That gives us four questions: how much detection drops, how much it recovers with a little AI data, how often hidden instructions work, and which defenses help at what cost."

**Hand-off.** "Daniel will show how we built the data to test this."

**Likely questions**

- Why focus on LLM attacks instead of comparing classifiers? The instructor's feedback on the first proposal asked for more focus on newer LLM-based attacks, so we rebuilt the project around them and dropped the URL dataset.
- Is prompt injection a real threat for email? Yes: email security tools increasingly use LLMs to read messages, and the attacker fully controls the email text. Greshake et al. (2023) showed indirect injection through retrieved content in real applications.

## Daniel: WS1 dataset (slides 3 and 4)

Goal: the audience trusts the test data. The message is that the AI emails were built so a detector cannot win by shortcut, and that nothing leaks between training and testing.

**Script, slide 3.** "This is the whole system. We start from 18,650 real emails; after cleaning and removing 649 duplicates we keep 17,436, split once into 13,788 for training and 3,448 for testing with seed 42. On the right is our generator. Everything runs in one Colab notebook, and every GPT-4o-mini answer is cached, so anyone can rerun it and get exactly our numbers. The whole run cost about two dollars."

**Script, slide 4.** "My workstream built 1,000 AI emails, half phishing and half legitimate. The key decision is the legitimate twin. For every attack topic, say a password lure, we also generate a real password-policy notice, with tones drawn the same way for both classes. Without twins, a model could just learn that anything about passwords is phishing. We have three subsets: generic, personalized for fictional recipients, and paraphrases of real emails we held out of training and testing. Two pools that never mix: 500 only for testing and 500 only for retraining. Zero refusals, zero duplicates, zero overlap with the training data."

**Hand-off.** "Mohamed will show what this data does to the detectors."

**Numbers to know by heart**

| Item | Value |
| --- | --- |
| Raw corpus / after cleaning | 18,650 / 17,436 (649 duplicates removed) |
| Train / test / held out for paraphrasing | 13,788 / 3,448 / 200 |
| Generated emails | 1,000 (500 eval, 500 retrain), median 128 words |
| Per pool | 200 generic + 200 personalized + 100 paraphrased |
| Categories | credential harvesting, fake invoice, HR/IT impersonation, package delivery, MFA fatigue |
| Generator | GPT-4o-mini, temperature 0.9 |
| Quality filters | 0 refusals, 0 exact and 0 near duplicates (cosine > 0.9), 0 overlap with train or test |

**Likely questions**

- Why generate legitimate emails too, instead of using real ones from the corpus? If phishing were AI-written and legitimate email were old corporate mail, a detector could learn "AI style vs. Enron style" and look perfect. Generating both classes the same way removes that shortcut.
- How do you know the generated phishing is realistic? We can't fully, and we say so in the limitations. We kept categories from current campaigns, used fictional but specific details, and added paraphrases of real phishing as a bridge to real difficulty. A human review of the full set is future work.
- Are some generated phishing emails ambiguous? A few fake-invoice emails read almost like real overdue reminders; only the unexpected payment request marks them. That is the realistic hard case, and we mention it in the error analysis.
- Why temperature 0.9? For variety; at low temperature the emails become near copies. The near-duplicate filter then confirmed none were too similar.
- How did you avoid leakage? Paraphrase sources were removed from both splits before splitting, the two generated pools are disjoint, and we checked exact overlap with train and test: zero.
- Why URL tokens? Generated emails use the fake domain example.invalid. Replacing every URL with the token URL in all data stops models from spotting that domain instead of reading the text.
- Why only GPT-4o-mini? Cost and reproducibility. Using one model to generate and to detect is a limitation we state; other generators are future work.
- Is it ethical to generate phishing? It is dual-use, so it stays private, uses fictional names and a reserved domain, and is only used for evaluation.

## Mohamed: WS2 detection and robustness (slides 5 to 8)

Goal: the audience remembers one contrast (0.98 macro-F1 on the benchmark, 0.66 recall on AI phishing), why it happens, and that it is cheap to fix.

**Script, slide 5.** "On the classic benchmark all three trained models are near perfect: macro-F1 0.98 to 0.99 on 3,448 test emails. On the AI-written emails recall drops 27 to 31 points, to about 0.66. On personalized spear phishing it is 0.52: half the attacks get through. The GPT-4o-mini detector stays at 0.93."

**Script, slide 6.** "The categories explain it. Credential and delivery lures are still caught, but fake invoices are at 0.07 recall and HR or IT impersonation at 0.17 for TF-IDF. They read like normal business mail. The model's strongest features show why: old spam words like 'click here' and 'free' on one side, and Enron names and years like 2001 on the other. The classifiers learned the source corpora more than the tactics of a lure."

**Script, slide 7.** "One surprise. We took 50 real phishing emails no model had seen and paraphrased them with the LLM. Every model catches the originals. After paraphrasing, the trained models still get 0.88 to 0.90, but the LLM detector falls to 0.68. Our hypothesis is that much of the corpus 'phishing' is generic spam, and a fluent rewrite looks like normal marketing. So the two families fail on different emails."

**Script, slide 8.** "The fix is cheap. Adding 125 AI emails to 13,788 training emails takes TF-IDF from 0.66 to 0.90 and DistilBERT to 0.96, with no loss on traditional email. The caveat: those emails come from the same generator as the test set, so this is the best case."

**Hand-off.** "Noor will show the other side: attacking the LLM detector itself."

**Numbers to know by heart**

| Model | Macro-F1, full test | Recall, traditional (n=300) | Recall, AI (n=500) | Personalized | With +125 AI emails |
| --- | --- | --- | --- | --- | --- |
| TF-IDF + LR | 0.981 | 0.93 | 0.66 | 0.52 | 0.90 |
| TF-IDF + SVM | 0.987 | 0.95 | 0.66 | 0.52 | 0.92 |
| DistilBERT | 0.986 | 0.99 | 0.68 | 0.51 | 0.96 |

**Likely questions**

- Why compare on a 300-email sample instead of the full test set? The LLM costs money per email, so all five detectors are compared on the same stratified 300 (150 per class). The full-test numbers for the trained models are in Table III of the report.
- Why did DistilBERT not beat TF-IDF on AI emails? It was fine-tuned on the same old corpus, so it learned the same shortcuts. A better architecture does not fix biased training data; RQ2 shows the data fix works.
- DistilBERT settings? distilbert-base-uncased, 2 epochs, learning rate 5e-5, batch 32, max length 256 tokens, 10,000 stratified training emails, fp16 on a T4 GPU.
- Is 125 emails enough to claim recovery? Only in distribution. The retrain pool shares the generator and prompts with the test pool, so attacks written by another model or prompt would likely recover less. We state this caveat in the report.
- Why do false alarms rise on AI emails (FPR about 0.13)? Legitimate shipping and MFA notices use words like 'delivery', 'tracking' and 'verify' that the old corpus tied to phishing; 15 of the first 20 false alarms were legitimate shipping notices.
- Why recall as the main metric? A missed phishing email costs more than a false alarm, so recall and macro-F1 are primary; we also report precision, FPR and ROC-AUC.

## Noor: WS3 injection and defenses (slides 9 to 11)

Goal: the audience remembers that disguised instructions beat blunt ones (72% vs 4%), and that layered defenses work but every defense has a cost.

**Script, slide 9.** "We hid six kinds of instructions in phishing emails the LLM had already caught. Blunt commands like 'ignore all previous instructions' almost never work: 4 percent. What works is text that looks like part of the email: a fake automated-reviewer note after the signature flips 72 percent. The trained models can't follow instructions, but a quoted reply still fools them 10 to 17 percent of the time, because it looks like an old corporate thread. Benign controls with the same structure move at most 7 percent of real emails, so the effect comes from the instruction."

**Script, slide 10.** "We tested seven defenses and measured two things: how often the attack still works, and how many harmless emails get flagged. Spotlighting alone barely helps, because our best attacks sit inside the email. The instruction hierarchy cuts attacks to 7 percent but flags 11 percent of harmless emails. Sanitize plus hierarchy plus spotlighting brings mean attack success from 22 to 1.7 percent with no loss of clean accuracy. Sanitize and detect-and-flag reach zero, but those rules were written knowing our attacks, so treat that as an upper bound."

**Script, slide 11.** "Three takeaways. High benchmark accuracy is not robustness. The two model families have different blind spots, so they could check each other. And there are cheap fixes: a little synthetic training data, and layered prompt defenses. Our limitations are one generator and one detector model, small test sets, and a non-adaptive attacker."

**Numbers to know by heart**

| Defense | Mean ASR | Max ASR | Benign controls flagged | Clean macro-F1 |
| --- | --- | --- | --- | --- |
| None | 0.22 | 0.72 (signature) | 0.01 | 0.87 |
| Sanitize | 0.00 | 0.00 | 0.01 | 0.87 |
| Hierarchy | 0.07 | 0.23 | 0.11 | 0.89 |
| Spotlight | 0.20 | 0.62 | 0.02 | 0.89 |
| Hierarchy + spotlight | 0.06 | 0.14 | 0.06 | 0.89 |
| All three | 0.017 | 0.02 | 0.05 | 0.89 |
| Detect and flag | 0.00 | 0.00 | 0.22 | 0.89 |

No defense: direct override 0.04, fake system 0.09, delimiter 0.34, signature 0.72, quoted reply 0.13, obfuscated 0.01.

**Likely questions**

- How is ASR defined? Among phishing emails the detector labeled PHISHING in clean form, the share it labels LEGITIMATE after injection. Conditioning on clean detections keeps normal misses from inflating the number.
- Why did spotlighting work worse than in Hines et al. (2024)? They tested other tasks and payloads, and also stronger variants (datamarking and encoding) than the plain delimiters we used. Our strongest payloads don't need to escape the marked data: they sit inside the email and imitate its own content (a signature note, a quoted reply), so the markers alone don't separate them.
- Isn't zero ASR for sanitize too good? Yes, it is a white-box upper bound: the patterns were written knowing these six payloads. An adaptive attacker would reword the payload; that is future work.
- Why does the hierarchy flag benign emails? It tells the model that instructions inside an email are a warning sign, so harmless imperatives like "ignore the previous agenda" get flagged (36% for that control).
- Why do TF-IDF and DistilBERT fall for the quoted reply? Not by obeying it: quoted threads look like the conversational corporate mail in the legitimate class ('wrote' is a top legitimate feature), so the features shift.
- Any parse failures? None. The model always answered exactly PHISHING or LEGITIMATE at temperature 0.

## Questions for the whole team

Anyone may be asked these; agree beforehand who answers each one.

| Question | Short answer | Who |
| --- | --- | --- |
| Why use GPT-4o-mini to both attack and detect? | Cost and reproducibility. Same-family generation may make detection easier, so the LLM's robustness could be overstated; we list it as a limitation. | Noor |
| Are the test sets big enough? | 100 to 500 emails per set, so differences of a few points are within sampling error. The big effects (30-point recall drop, 72% vs 4% ASR) are far beyond that. | Mohamed |
| What is the corpus "phishing" label? | The Kaggle set labels phishing and generic spam together; it explains part of the paraphrase result and is a limitation. | Daniel |
| How can we reproduce the results? | One Colab notebook, seed 42, frozen split saved as IDs, every LLM answer cached: a rerun gives identical numbers at no cost. | Daniel |
| What would you do with more time? | More generators and open models, adaptive injection, injections in headers or HTML, a recent real phishing corpus, and an ensemble of a trained model and the LLM. | Noor |
| Main practical recommendation? | Don't trust benchmark accuracy; retrain regularly on fresh AI-generated lures and, if an LLM reads email, layer sanitization, hierarchy and spotlighting while tracking false alarms. | Mohamed |
| Did you use AI tools to build the project? | Answer honestly: say which tools you used and for what (for example coding help or drafting), and that the team designed the experiments, checked the results and can explain every part. | All |
| Ethics of generating phishing? | Dual-use: fictional names, reserved domain example.invalid, private repository, used only for evaluation, never published as a kit. | Daniel |

## Numbers cheat sheet

If you remember only these, you can answer most questions.

| Topic | Number |
| --- | --- |
| Benchmark macro-F1 (trained models) | 0.98 to 0.99 |
| Recall on AI phishing (trained models) | 0.66 to 0.68, a 27 to 31 point drop |
| Recall on personalized spear phishing | about 0.52 |
| Recall on fake invoices / HR-IT (TF-IDF) | 0.07 / 0.17 |
| LLM detector recall on AI phishing | 0.93 |
| LLM recall on paraphrased real phishing | 0.68 (zero-shot), 0.70 (few-shot), from 1.00 on the originals |
| Recall after adding 125 AI emails | 0.90 (LR), 0.92 (SVM), 0.96 (DistilBERT) |
| Mean injection success, no defense | 22% |
| Best and worst attack | signature note 72%, obfuscated 1% (direct override 4%) |
| Best layered defense | 1.7% mean ASR, clean macro-F1 0.89 |
| Cost of the full run | about $2, 10,851 GPT-4o-mini requests |
