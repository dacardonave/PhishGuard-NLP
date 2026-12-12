"""WS2 (owner: Mohamed Jaied): classical baselines and DistilBERT.

* TF-IDF (word 1-2 grams, min_df=2, max_df=0.95, sublinear TF, up to 300k features) feeding a logistic
  regression (C=4) and a linear SVM (C=0.5).
* DistilBERT-base-uncased fine-tuned for binary classification with a plain PyTorch loop (no ``Trainer``,
  so it works across ``transformers`` versions): AdamW, linear warm-up, fp16 on GPU, max length 256.

PyTorch and transformers are imported lazily, so the TF-IDF parts run without them.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from .config import Config

TFIDF_NAMES = ["TF-IDF + LogReg", "TF-IDF + SVM"]


# TF-IDF
def fit_tfidf(texts, labels, seed: int = 42):
    """Fit the shared vectorizer and both linear models. Returns ``(vectorizer, {name: model})``."""
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.95, sublinear_tf=True, max_features=300000)
    X = vec.fit_transform(texts)
    lr = LogisticRegression(max_iter=3000, C=4.0, random_state=seed).fit(X, labels)
    svm = LinearSVC(C=0.5, random_state=seed).fit(X, labels)
    return vec, {"TF-IDF + LogReg": lr, "TF-IDF + SVM": svm}


def predict_tfidf(vec, model, texts):
    """Return ``(labels, scores)``; scores are probabilities (LR) or margins (SVM) for ROC-AUC."""
    X = vec.transform(texts)
    score = model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else model.decision_function(X)
    return model.predict(X), score


def top_features(vec, lr, k: int = 25) -> pd.DataFrame:
    """Strongest n-grams on each side of the logistic regression (interpretability)."""
    terms = np.array(vec.get_feature_names_out())
    order = np.argsort(lr.coef_[0])
    return pd.DataFrame({"phishing_terms": terms[order[::-1][:k]], "phishing_weight": lr.coef_[0][order[::-1][:k]],
                         "legit_terms": terms[order[:k]], "legit_weight": lr.coef_[0][order[:k]]})


# DistilBERT
class DistilBERTClassifier:
    """Fine-tune and apply DistilBERT for binary phishing classification."""

    def __init__(self, cfg: Config, train_texts_for_mock_vocab=None):
        import torch
        self.torch = torch
        self.cfg = cfg
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.mock_vocab = train_texts_for_mock_vocab
        if self.device == "cpu" and not cfg.mock:
            print("WARNING: no GPU found (Colab: Runtime > Change runtime type > T4 GPU). Using a small CPU run.")
            cfg.distilbert_train_max, cfg.distilbert_epochs = 2000, 1
        self.tok = self.model = None

    def _load(self, seed):
        torch = self.torch
        torch.manual_seed(seed)
        if not self.cfg.mock:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            tok = AutoTokenizer.from_pretrained(self.cfg.distilbert_name)
            mdl = AutoModelForSequenceClassification.from_pretrained(self.cfg.distilbert_name, num_labels=2)
            return tok, mdl
        # Offline test: tiny randomly initialised DistilBERT with a locally trained tokenizer.
        from tokenizers import Tokenizer, models, pre_tokenizers, trainers
        from transformers import DistilBertConfig, DistilBertForSequenceClassification, PreTrainedTokenizerFast
        tk = Tokenizer(models.WordPiece(unk_token="[UNK]"))
        tk.pre_tokenizer = pre_tokenizers.Whitespace()
        tk.train_from_iterator(list(self.mock_vocab), trainers.WordPieceTrainer(
            vocab_size=800, special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]))
        tok = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="[UNK]", pad_token="[PAD]", cls_token="[CLS]",
                                      sep_token="[SEP]", mask_token="[MASK]")
        conf = DistilBertConfig(vocab_size=tok.vocab_size, dim=32, n_layers=1, n_heads=2, hidden_dim=64, num_labels=2)
        return tok, DistilBertForSequenceClassification(conf)

    def _loader(self, texts, labels=None, shuffle=False, bs=None):
        from torch.utils.data import DataLoader
        enc = self.tok(list(texts), truncation=True, max_length=self.cfg.distilbert_max_len)
        items = [{"input_ids": enc["input_ids"][i], "attention_mask": enc["attention_mask"][i]}
                 for i in range(len(texts))]
        if labels is not None:
            for it, lab in zip(items, labels):
                it["labels"] = int(lab)
        return DataLoader(items, batch_size=bs or self.cfg.distilbert_batch, shuffle=shuffle,
                          collate_fn=lambda b: self.tok.pad(b, return_tensors="pt"))

    def fit(self, texts, labels, seed: int = 42):
        from transformers import get_linear_schedule_with_warmup
        torch, cfg = self.torch, self.cfg
        self.tok, self.model = self._load(seed)
        self.model.to(self.device)
        dl = self._loader(texts, labels, shuffle=True)
        opt = torch.optim.AdamW(self.model.parameters(), lr=cfg.distilbert_lr if not cfg.mock else 1e-3,
                                weight_decay=0.01)
        total = len(dl) * cfg.distilbert_epochs
        sch = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)
        amp = self.device == "cuda"
        scaler = torch.amp.GradScaler("cuda") if amp else None
        self.model.train()
        t0 = time.time()
        for ep in range(cfg.distilbert_epochs):
            losses = []
            for batch in dl:
                batch = {k: v.to(self.device) for k, v in batch.items()}
                opt.zero_grad()
                if amp:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        loss = self.model(**batch).loss
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss = self.model(**batch).loss
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    opt.step()
                sch.step()
                losses.append(loss.item())
            print(f"  epoch {ep + 1}/{cfg.distilbert_epochs} mean loss {np.mean(losses):.4f} ({time.time() - t0:.0f}s)")
        self.model.eval()
        return self

    def predict(self, texts):
        """Return ``(labels, phishing probabilities)``."""
        torch = self.torch
        probs = []
        with torch.no_grad():
            for batch in self._loader(texts, bs=64):
                batch = {k: v.to(self.device) for k, v in batch.items()}
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.device == "cuda"):
                    logits = self.model(**batch).logits
                probs.append(torch.softmax(logits.float(), -1)[:, 1].cpu().numpy())
        p = np.concatenate(probs) if probs else np.array([])
        return (p >= 0.5).astype(int), p

    def free(self):
        del self.model
        if self.device == "cuda":
            self.torch.cuda.empty_cache()


def distilbert_train_sample(cfg: Config, train_df: pd.DataFrame) -> pd.DataFrame:
    """Stratified, class-proportional sample of the frozen training split (about ``distilbert_train_max``)."""
    return pd.concat([g.sample(min(len(g), int(cfg.distilbert_train_max * len(g) / len(train_df))),
                               random_state=cfg.seed) for _, g in train_df.groupby("label")])
