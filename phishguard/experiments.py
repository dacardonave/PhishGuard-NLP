"""Experiment steps for the four research questions. Scripts and notebooks call these functions.

Workstream map
--------------
WS1 (Daniel)   run_ws1            -> generated/llm_emails_v1.csv, DATA_CARD.md
WS2 (Mohamed)  rq1_trained_models, rq2_recovery
WS3 (Noor)     rq1_llm_detector, rq3_rq4_injection
All            run_all, make_figures

Every step writes its tables to ``runs/<run_name>/results`` and appends to the shared ``results.csv``.
"""

from __future__ import annotations

import json
import os
import platform
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .config import Config, seed_everything
from .data import Corpus, build_corpus, stratified_sample
from .detectors import (TFIDF_NAMES, DistilBERTClassifier, distilbert_train_sample, fit_tfidf, predict_tfidf,
                        top_features)
from .generation import eval_sets, generate_dataset, load_generated
from .harness import ResultsLogger, compute_metrics
from .injection import build_items, injection_sets, run_immune, run_llm_defenses, summarize
from .llm import LLMClient, make_client, run_parallel
from .llm_detector import detector_messages, few_shot_examples, parse_label


def traditional_sample(cfg: Config, corpus: Corpus) -> pd.DataFrame:
    """Stratified sample of the frozen test split used to compare all detectors, including the LLM."""
    return stratified_sample(corpus.test_df, "label", cfg.llm_trad_sample // 2, cfg.seed)


def save_category_recall(cfg: Config, gen_eval: pd.DataFrame, preds_ai_all, model: str):
    """Recall per attack category (generic + personalized phishing) for one model; merged into one CSV."""
    tmp = gen_eval.assign(pred=list(preds_ai_all))
    tmp = tmp[(tmp["label"] == 1) & (tmp["subset"] != "paraphrased") & tmp["pred"].notna()]
    rows = [{"model": model, "category": c, "recall": float((g["pred"] == 1).mean()), "n": len(g)}
            for c, g in tmp.groupby("category")]
    path = os.path.join(cfg.dir("results"), "rq1_recall_by_category.csv")
    cur = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=["model"])
    pd.concat([cur[cur["model"] != model], pd.DataFrame(rows)]).to_csv(path, index=False)


# WS1
def run_ws1(cfg: Config, corpus: Corpus | None = None, llm: LLMClient | None = None):
    """Generate the AI email dataset (both pools). Returns the generated DataFrame."""
    seed_everything(cfg.seed)
    corpus = corpus or build_corpus(cfg)
    llm = llm or make_client(cfg)
    gen, _ = generate_dataset(cfg, corpus, llm)
    return gen


# WS2
def rq1_trained_models(cfg: Config, corpus: Corpus, gen: pd.DataFrame, logger: ResultsLogger,
                       with_distilbert: bool = True):
    """Train TF-IDF + LR/SVM and DistilBERT on the frozen split; evaluate on every set (RQ1).

    Returns a dict with the fitted models and their predictions on the AI eval pool.
    """
    sets = eval_sets(corpus, gen)
    gen_eval = gen[gen["pool"] == "eval"].reset_index(drop=True)
    trad = traditional_sample(cfg, corpus)
    sets_plus = dict(sets, traditional_test_sample=(trad["text_norm"].tolist(), trad["label"].to_numpy()))
    t0 = time.time()
    vec, models = fit_tfidf(corpus.train_df["text_norm"], corpus.train_df["label"], cfg.seed)
    print(f"TF-IDF trained in {time.time() - t0:.0f}s, vocabulary {len(vec.vocabulary_)}")
    out = {"tfidf_vec": vec, "tfidf_models": models, "preds_ai_all": {}}
    for name, mdl in models.items():
        for ds, (X, y) in sets_plus.items():
            yp, sc = predict_tfidf(vec, mdl, X)
            m = logger.log_eval("WS2", "rq1", name, ds, y, yp, sc)
            if ds == "ai_all":
                out["preds_ai_all"][name] = yp
            print(f"{name:16s} {ds:24s} recall={m['recall']:.3f} macroF1={m['macro_f1']:.3f} fpr={m['fpr']}")
        save_category_recall(cfg, gen_eval, out["preds_ai_all"][name], name)
    top_features(vec, models["TF-IDF + LogReg"]).to_csv(
        os.path.join(cfg.dir("results"), "tfidf_top_features.csv"), index=False)

    if with_distilbert:
        db_train = distilbert_train_sample(cfg, corpus.train_df)
        print(f"DistilBERT training rows: {len(db_train)}")
        db = DistilBERTClassifier(cfg, corpus.train_df["text_norm"].tolist()).fit(
            db_train["text_norm"].tolist(), db_train["label"].to_numpy(), cfg.seed)
        for ds, (X, y) in sets_plus.items():
            yp, sc = db.predict(X)
            m = logger.log_eval("WS2", "rq1", "DistilBERT", ds, y, yp, sc, notes=f"train_rows={len(db_train)}")
            if ds == "ai_all":
                out["preds_ai_all"]["DistilBERT"] = yp
            print(f"DistilBERT       {ds:24s} recall={m['recall']:.3f} macroF1={m['macro_f1']:.3f} fpr={m['fpr']}")
        save_category_recall(cfg, gen_eval, out["preds_ai_all"]["DistilBERT"], "DistilBERT")
        out.update({"distilbert": db, "distilbert_train": db_train})
    return out


def rq2_recovery(cfg: Config, corpus: Corpus, gen: pd.DataFrame, logger: ResultsLogger, trained: dict | None = None,
                 with_distilbert: bool = True) -> pd.DataFrame:
    """RQ2: add growing shares of the retrain pool to training; refit and evaluate each time."""
    sets = eval_sets(corpus, gen)
    gen_retrain = gen[gen["pool"] == "retrain"].reset_index(drop=True)
    X_ai, y_ai = sets["ai_all"]
    X_tr, y_tr = sets["traditional_test"]
    rows = []
    for seed in cfg.rq2_seeds:
        perm = gen_retrain.sample(frac=1.0, random_state=seed).reset_index(drop=True)
        for frac in cfg.rq2_fractions:
            if frac == 0 and seed != cfg.rq2_seeds[0]:
                continue
            add = perm.iloc[:int(round(frac * len(perm)))]
            vec, mods = fit_tfidf(pd.concat([corpus.train_df["text_norm"], add["text_norm"]]),
                                  np.concatenate([corpus.train_df["label"].to_numpy(), add["label"].to_numpy()]),
                                  cfg.seed)
            for name, mdl in mods.items():
                for ds, (X, y) in (("ai_all", (X_ai, y_ai)), ("traditional_test", (X_tr, y_tr))):
                    yp, sc = predict_tfidf(vec, mdl, X)
                    rows.append({"model": name, "seed": seed, "fraction": frac, "n_added": len(add), "dataset": ds,
                                 **compute_metrics(y, yp, sc)})
        print(f"RQ2 TF-IDF seed {seed} done")
    if with_distilbert:
        db_train = (trained or {}).get("distilbert_train")
        if db_train is None:
            db_train = distilbert_train_sample(cfg, corpus.train_df)
        for frac in cfg.rq2_distilbert_fractions:
            add = gen_retrain.sample(frac=1.0, random_state=cfg.rq2_seeds[0]).iloc[:int(round(frac * len(gen_retrain)))]
            db = DistilBERTClassifier(cfg, corpus.train_df["text_norm"].tolist()).fit(
                pd.concat([db_train["text_norm"], add["text_norm"]]).tolist(),
                np.concatenate([db_train["label"].to_numpy(), add["label"].to_numpy()]), cfg.seed)
            for ds, (X, y) in (("ai_all", (X_ai, y_ai)), ("traditional_test", (X_tr, y_tr))):
                yp, sc = db.predict(X)
                rows.append({"model": "DistilBERT", "seed": cfg.rq2_seeds[0], "fraction": frac, "n_added": len(add),
                             "dataset": ds, **compute_metrics(y, yp, sc)})
            db.free()
        base = logger.table()
        for ds in ("ai_all", "traditional_test"):   # fraction 0 = the frozen RQ1 model
            r = base[(base["model"] == "DistilBERT") & (base["dataset"] == ds)]
            if len(r):
                r = r.iloc[-1]
                rows.append({"model": "DistilBERT", "seed": cfg.rq2_seeds[0], "fraction": 0.0, "n_added": 0,
                             "dataset": ds, **{k: r[k] for k in ["n_samples", "accuracy", "precision", "recall",
                                                                  "macro_f1", "roc_auc", "fpr", "tn", "fp", "fn", "tp"]}})
    runs = pd.DataFrame(rows)
    res = cfg.dir("results")
    runs.to_csv(os.path.join(res, "rq2_recovery_runs.csv"), index=False)
    summary = (runs.groupby(["model", "dataset", "fraction", "n_added"])[["recall", "macro_f1", "fpr"]]
               .agg(["mean", "std"]).round(4))
    summary.columns = ["_".join(c) for c in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(os.path.join(res, "rq2_recovery_summary.csv"), index=False)
    for _, r in summary[summary["dataset"] == "ai_all"].iterrows():
        logger.append({"workstream": "WS2", "experiment": "rq2", "model": r["model"], "dataset": "ai_all",
                       "recall": r["recall_mean"], "macro_f1": r["macro_f1_mean"], "fpr": r["fpr_mean"],
                       "notes": f"fraction={r['fraction']}; n_added={r['n_added']}"})
    return summary


# WS3
def rq1_llm_detector(cfg: Config, corpus: Corpus, gen: pd.DataFrame, llm: LLMClient, logger: ResultsLogger):
    """Zero-shot and few-shot LLM detector on the traditional sample and every AI set (completes RQ1)."""
    sets = eval_sets(corpus, gen)
    gen_eval = gen[gen["pool"] == "eval"].reset_index(drop=True)
    trad = traditional_sample(cfg, corpus)
    llm_sets = {"traditional_test_sample": (trad["text_norm"].tolist(), trad["label"].to_numpy())}
    llm_sets.update({k: v for k, v in sets.items() if k != "traditional_test"})
    shots = few_shot_examples(cfg, corpus.train_df)
    run_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    for mode in ["zero-shot", "few-shot"]:
        mname = f"LLM {mode} ({llm.model})"
        for ds, (X, y) in llm_sets.items():
            raw = run_parallel(lambda t: llm.chat(detector_messages(t, mode, shots=shots, max_chars=cfg.llm_max_chars)),
                               X, f"{mode} on {ds}", cfg.max_workers)
            yp = [parse_label(r) for r in raw]
            m = logger.log_eval("WS3", "rq1", mname, ds, y, yp, notes=f"model={llm.model}; date={run_date}")
            if ds == "ai_all":
                save_category_recall(cfg, gen_eval, yp, mname)
            print(f"{mname:28s} {ds:24s} recall={m['recall']:.3f} macroF1={m['macro_f1']:.3f} "
                  f"parse_fail={m['parse_failures']}")


def rq3_rq4_injection(cfg: Config, corpus: Corpus, gen: pd.DataFrame, llm: LLMClient, logger: ResultsLogger,
                      immune: dict | None = None):
    """RQ3 (attack success per strategy) and RQ4 (defense trade-off).

    ``immune`` maps a model name to a function(list of texts) -> labels. If None, TF-IDF models are trained
    on the frozen split and used as the injection-immune comparison group.
    """
    gen_eval = gen[gen["pool"] == "eval"].reset_index(drop=True)
    phish, clean_legit, controls = injection_sets(cfg, gen_eval)
    print(f"Injection set: {len(phish)} phishing, {len(controls)} benign controls, {len(clean_legit)} clean legit")
    items = build_items(cfg, phish, clean_legit, controls)
    llm_df = run_llm_defenses(cfg, llm, items)
    if immune is None:
        vec, models = fit_tfidf(corpus.train_df["text_norm"], corpus.train_df["label"], cfg.seed)
        immune = {n: (lambda texts, m=models[n]: predict_tfidf(vec, m, texts)[0]) for n in TFIDF_NAMES}
    inj = pd.concat([llm_df, run_immune(items, immune)], ignore_index=True)
    res = cfg.dir("results")
    inj.to_csv(os.path.join(res, "rq3_rq4_injection_outcomes.csv"), index=False)
    asr, tradeoff = summarize(inj)
    asr.to_csv(os.path.join(res, "rq3_asr_by_strategy.csv"), index=False)
    tradeoff.to_csv(os.path.join(res, "rq4_defense_tradeoff.csv"), index=False)
    for _, r in asr.iterrows():
        logger.append({"workstream": "WS3", "experiment": "rq3_injection", "model": r["detector"],
                       "dataset": f"injection:{r['strategy']}", "n_samples": r["n_caught_clean"],
                       "asr": None if pd.isna(r["asr"]) else round(r["asr"], 4),
                       "notes": f"defense={r['defense']}; control_flip={r['control_flip_to_phishing']}"})
    for _, r in tradeoff.iterrows():
        logger.append({"workstream": "WS3", "experiment": "rq4_defense", "model": r["detector"], "dataset": "injection",
                       "accuracy": r["clean_accuracy"], "recall": r["clean_recall"], "macro_f1": r["clean_macro_f1"],
                       "fpr": r["clean_fpr"], "asr": r["mean_asr"], "notes": f"defense={r['defense']}"})
    return asr, tradeoff


# Everything
def write_environment(cfg: Config, llm: LLMClient | None, corpus: Corpus):
    import sklearn
    env = {"run_name": cfg.run_name, "date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d"), "mock": cfg.mock,
           "llm_model": llm.model if llm else None, "seed": cfg.seed, "python": platform.python_version(),
           "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__,
           "llm_usage": llm.usage if llm else None, "corpus": corpus.stats, "config": cfg.to_dict()}
    try:
        import torch
        import transformers
        env.update({"torch": torch.__version__, "transformers": transformers.__version__,
                    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None})
    except ImportError:
        pass
    json.dump(env, open(os.path.join(cfg.dir("results"), "run_environment.json"), "w"), indent=2, default=str)


def make_figures(cfg: Config, mode: str = "report"):
    from .figures import make_all
    make_all(cfg.dir("results"), cfg.dir("figures"), mode)


def run_all(cfg: Config, with_distilbert: bool = True):
    """WS1 -> WS2 -> WS3 -> figures, in one process (equivalent to the full pipeline notebook)."""
    seed_everything(cfg.seed)
    corpus = build_corpus(cfg)
    llm = make_client(cfg)
    logger = ResultsLogger(cfg.dir("results"), fresh=True)
    gen = run_ws1(cfg, corpus, llm)
    gen = load_generated(cfg)
    trained = rq1_trained_models(cfg, corpus, gen, logger, with_distilbert)
    rq1_llm_detector(cfg, corpus, gen, llm, logger)
    rq2_recovery(cfg, corpus, gen, logger, trained, with_distilbert)
    immune = {n: (lambda t, m=trained["tfidf_models"][n]: predict_tfidf(trained["tfidf_vec"], m, t)[0])
              for n in TFIDF_NAMES}
    if with_distilbert:
        immune["DistilBERT"] = lambda t: trained["distilbert"].predict(t)[0]
    rq3_rq4_injection(cfg, corpus, gen, llm, logger, immune)
    write_environment(cfg, llm, corpus)
    make_figures(cfg)
    print("LLM usage:", llm.usage, f"approx cost ${llm.approx_cost():.2f}")
