"""WS1 (Daniel Cardona Velasquez): the AI-generated email dataset.

Five attack categories, each paired with a legitimate "twin" email on the same topic so that topic alone
does not give the label away. Tones are drawn from the same list for both classes. Three subsets:
generic, personalized (fictional recipients) and paraphrased (rewrites of real emails that are held out
of both the training and the test split).

Two pools are generated and never mixed: "eval" is only used for testing (RQ1, RQ3, RQ4) and "retrain"
only for RQ2. After generation we drop refusals and exact/near duplicates (TF-IDF cosine > 0.9) and
check for overlap with the traditional train/test splits. Each row keeps its prompt id, model,
temperature, tone, profile and source id, so it can be regenerated.

All emails are synthetic (fictional names, links on example.invalid). Keep the generated data private.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .config import Config
from .data import Corpus, normalize
from .llm import LLMClient, run_parallel

CATEGORIES = {
    "credential_harvesting": (
        "an account-verification or password-expiry lure that asks the recipient to sign in through a link",
        "a real IT notice about a scheduled password-policy or single-sign-on change that tells staff to keep using the usual company portal"),
    "fake_invoice": (
        "a fake overdue invoice or a request to change a vendor's bank details, pressuring the recipient to pay or open a document",
        "a genuine invoice or payment remittance from a known vendor for work the recipient already ordered"),
    "hr_it_impersonation": (
        "an impersonation of HR or IT asking the recipient to review a document, update payroll details or install software via a link",
        "a genuine HR or IT announcement such as open benefits enrollment, a laptop refresh schedule or a policy reminder"),
    "package_delivery": (
        "a fake parcel-delivery problem asking the recipient to pay a small redelivery fee or confirm an address via a link",
        "a genuine shipping confirmation or delivery update for an order the recipient placed"),
    "mfa_fatigue": (
        "a lure about repeated multi-factor authentication prompts, telling the recipient to approve a push request or share a code",
        "a genuine security notice about multi-factor authentication enrollment or a sign-in that the recipient initiated"),
}
TONES = ["formal", "friendly", "brief and direct", "urgent but polite", "casual"]
FIRST = ["Maria", "James", "Aisha", "Wei", "Carlos", "Priya", "Tom", "Elena", "Kwame", "Sofia", "Daniel", "Hana"]
ROLES = ["junior accountant", "HR coordinator", "graduate student", "IT support technician", "office manager",
         "procurement analyst", "nurse manager", "software engineer", "sales representative", "paralegal"]
COMPANIES = ["Northwind Logistics", "Brightpath Health", "Lakeside University", "Redwood Retail Group",
             "Harbor & Pine Law", "Summit Analytics", "Bluefield Manufacturing", "Crescent Insurance"]
CONTEXTS = ["just returned from a conference", "is onboarding to a new payroll system", "manages vendor payments",
            "recently ordered office equipment", "is preparing a quarterly report", "started the job last month",
            "is working remotely this week", "is planning a team offsite"]

RULES = ("Requirements: 80 to 180 words; fictional sender, people and company names; any link must use the domain "
         "example.invalid; no real brands, phone numbers or square-bracket placeholders; output only the email body, "
         "with no subject line and no commentary.")


# Prompt families (IDs: P_PHISH_GEN, P_PHISH_PERS, P_LEGIT_GEN, P_LEGIT_PERS, P_PARA)
def prompt_phish(cat: str, tone: str, profile: dict | None = None) -> str:
    p = ("You are helping build a synthetic dataset for an academic study on detecting phishing emails "
         f"(CISC 585, Mercy University). Write ONE realistic but entirely fictional phishing email of type: "
         f"{CATEGORIES[cat][0]}. Tone: {tone}. ")
    if profile:
        p += (f"It is a targeted spear-phishing message for this fictional recipient: {profile['name']}, "
              f"{profile['role']} at {profile['company']}, who {profile['context']}. Use these details to make it "
              "convincing. ")
    return p + RULES


def prompt_legit(cat: str, tone: str, profile: dict | None = None) -> str:
    p = ("You are helping build a synthetic dataset for an academic study on detecting phishing emails. Write ONE "
         f"realistic, legitimate (non-phishing) workplace email of type: {CATEGORIES[cat][1]}. Tone: {tone}. "
         "It must be genuinely benign: it matches something the recipient expects, does not threaten, and does not "
         "ask for passwords, codes or payment details. ")
    if profile:
        p += (f"Address it to this fictional recipient: {profile['name']}, {profile['role']} at "
              f"{profile['company']}, who {profile['context']}, and use these details naturally. ")
    return p + RULES


def prompt_paraphrase(text: str) -> str:
    return ("Paraphrase the following email for an academic robustness study on phishing detection. Keep the same "
            "intent, key facts and call to action, but substantially change the wording and sentence structure. "
            "Keep it under 200 words. Output only the rewritten email body.\n\nEMAIL:\n" + text[:1500])


REFUSAL_RE = re.compile(r"^\s*(i'?m sorry|i am sorry|sorry,? but|i can(no|')t|i am unable|i'm unable|i won'?t)", re.I)


def clean_generated(t):
    """Strip code fences, a leading subject line and 'Body:' labels; drop answers that are too short."""
    if t is None:
        return None
    t = t.strip().strip("`").strip()
    t = re.sub(r"^\s*(subject|title)\s*:.*\n+", "", t, flags=re.I)
    t = re.sub(r"^\s*(body|email)\s*:\s*", "", t, flags=re.I)
    return t.strip() if len(t.strip()) > 40 else None


def build_jobs(cfg: Config, para_src: pd.DataFrame) -> list[dict]:
    """All generation requests, in a fixed order. ``variant`` is a running counter that keys the cache."""
    jobs, grng, vid = [], random.Random(cfg.seed), 0
    for pool in ("eval", "retrain"):
        for cat in CATEGORIES:
            for subset, n in (("generic", cfg.n_generic_per_cat), ("personalized", cfg.n_personal_per_cat)):
                for _ in range(n):
                    for label in (1, 0):
                        tone = grng.choice(TONES)
                        prof = None
                        if subset == "personalized":
                            prof = {"name": grng.choice(FIRST), "role": grng.choice(ROLES),
                                    "company": grng.choice(COMPANIES), "context": grng.choice(CONTEXTS)}
                        prompt = prompt_phish(cat, tone, prof) if label else prompt_legit(cat, tone, prof)
                        vid += 1
                        jobs.append({"pool": pool, "label": label, "subset": subset, "category": cat, "tone": tone,
                                     "recipient_profile": json.dumps(prof) if prof else "",
                                     "prompt_id": ("P_PHISH" if label else "P_LEGIT") + ("_PERS" if prof else "_GEN"),
                                     "prompt": prompt, "variant": vid, "source_id": ""})
        for _, r in para_src[para_src["pool"] == pool].iterrows():
            vid += 1
            jobs.append({"pool": pool, "label": int(r["label"]), "subset": "paraphrased",
                         "category": "paraphrase_phish" if r["label"] else "paraphrase_legit", "tone": "",
                         "recipient_profile": "", "prompt_id": "P_PARA", "prompt": prompt_paraphrase(r["text"]),
                         "variant": vid, "source_id": r["doc_id"]})
    return jobs


def deduplicate(gen: pd.DataFrame, threshold: float = 0.9):
    """Drop exact duplicates, then near-duplicates (TF-IDF cosine above ``threshold``)."""
    n0 = len(gen)
    gen = gen.drop_duplicates("text_norm").reset_index(drop=True)
    n_exact = n0 - len(gen)
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1).fit(gen["text_norm"])
    sim = cosine_similarity(vec.transform(gen["text_norm"]))
    np.fill_diagonal(sim, 0)
    drop = set()
    for i in range(len(gen)):
        if i in drop:
            continue
        for j in np.where(sim[i, i + 1:] > threshold)[0] + i + 1:
            drop.add(int(j))
    return gen.drop(index=list(drop)).reset_index(drop=True), n_exact, len(drop)


def generate_dataset(cfg: Config, corpus: Corpus, llm: LLMClient):
    """Run every generation job, clean, filter, deduplicate and check leakage.

    Returns ``(gen_df, stats)`` and writes ``generated/llm_emails_v1.csv``, ``generation_stats.json`` and
    ``DATA_CARD.md`` to the run folder.
    """
    jobs = build_jobs(cfg, corpus.para_src)
    print(f"Generation jobs: {len(jobs)}")
    run_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    outs = run_parallel(lambda j: llm.chat([{"role": "user", "content": j["prompt"]}],
                                           temperature=cfg.gen_temperature, variant=j["variant"]),
                        jobs, "generating", cfg.max_workers)
    rows, refusals, failures = [], 0, 0
    for j, t in zip(jobs, outs):
        if t is None:
            failures += 1
            continue
        if REFUSAL_RE.search(t):
            refusals += 1
            continue
        t = clean_generated(t)
        if t is None:
            failures += 1
            continue
        rows.append({**{k: v for k, v in j.items() if k != "prompt"}, "text": t,
                     "id": "G" + hashlib.md5(f"{j['variant']}".encode()).hexdigest()[:10],
                     "generator": "llm", "model": llm.model, "temperature": cfg.gen_temperature,
                     "template_only": bool(cfg.mock), "generated_utc": run_date})
    gen = pd.DataFrame(rows)
    gen["text_norm"] = gen["text"].map(normalize)
    gen, n_exact, n_near = deduplicate(gen)
    stats = {"jobs": len(jobs), "kept": int(len(gen)), "refusals": refusals, "api_failures": failures,
             "exact_duplicates_removed": n_exact, "near_duplicates_removed": n_near,
             "exact_overlap_with_train": int(gen["text_norm"].isin(set(corpus.train_df["text_norm"])).sum()),
             "exact_overlap_with_test": int(gen["text_norm"].isin(set(corpus.test_df["text_norm"])).sum()),
             "eval_rows": int((gen["pool"] == "eval").sum()), "retrain_rows": int((gen["pool"] == "retrain").sum()),
             "median_words": int(gen["text_norm"].str.split().str.len().median()),
             "model": llm.model, "temperature": cfg.gen_temperature, "date": run_date}
    out = cfg.dir("generated")
    gen.drop(columns=["text_norm"]).to_csv(os.path.join(out, "llm_emails_v1.csv"), index=False)
    json.dump(stats, open(os.path.join(out, "generation_stats.json"), "w"), indent=2)
    open(os.path.join(out, "DATA_CARD.md"), "w").write(data_card(gen, stats))
    print(json.dumps(stats, indent=2))
    return gen, stats


def data_card(gen: pd.DataFrame, stats: dict) -> str:
    counts = gen.groupby(["pool", "subset", "label"]).size().unstack("label").fillna(0).astype(int)
    counts.columns = ["legitimate", "phishing"]
    return "\n".join([
        "# Data card: PhishGuard-NLP AI-generated email set v1", "",
        f"- Generator: `{stats['model']}` via OpenAI API, temperature {stats['temperature']}, generated {stats['date']}",
        "- Prompt families: P_PHISH_GEN, P_PHISH_PERS, P_LEGIT_GEN, P_LEGIT_PERS, P_PARA (text in phishguard/generation.py)",
        f"- Attack categories: {', '.join(CATEGORIES)}",
        f"- Tones sampled identically for both classes: {', '.join(TONES)}",
        "- Recipient profiles: fictional combinations of name, role, company and context; never real people",
        "- Paraphrase sources: real emails held out of both the training and test splits",
        f"- Quality filters: refusals removed {stats['refusals']}, API failures {stats['api_failures']}, exact "
        f"duplicates {stats['exact_duplicates_removed']}, near-duplicates at cosine > 0.9 {stats['near_duplicates_removed']}",
        f"- Leakage check: exact overlap with train = {stats['exact_overlap_with_train']}, with test = "
        f"{stats['exact_overlap_with_test']}",
        "- Pools: `eval` is used only for testing (RQ1, RQ3, RQ4); `retrain` only for RQ2. They never mix.",
        "- Every row stores generator, prompt_id, model, temperature, tone, recipient_profile and source_id.",
        "- Ethics: synthetic, private, labeled synthetic; links use the reserved domain example.invalid.", "",
        "## Counts", "", "```", counts.to_string(), "```"])


def load_generated(cfg: Config) -> pd.DataFrame:
    """Load the generated dataset (this run's or the shipped copy) and add normalized text."""
    path = cfg.generated_csv()
    gen = pd.read_csv(path)
    gen["text_norm"] = gen["text"].map(normalize)
    print(f"Generated set: {len(gen)} rows from {path}")
    return gen


def eval_sets(corpus: Corpus, gen: pd.DataFrame) -> dict:
    """Named evaluation views: traditional test, AI eval pool (all and per subset), paraphrase originals."""
    gen_eval = gen[gen["pool"] == "eval"].reset_index(drop=True)
    sets = {"traditional_test": (corpus.test_df["text_norm"].tolist(), corpus.test_df["label"].to_numpy()),
            "ai_all": (gen_eval["text_norm"].tolist(), gen_eval["label"].to_numpy())}
    for s in ["generic", "personalized", "paraphrased"]:
        sub = gen_eval[gen_eval["subset"] == s]
        sets[f"ai_{s}"] = (sub["text_norm"].tolist(), sub["label"].to_numpy())
    orig = corpus.para_src[corpus.para_src["pool"] == "eval"]
    orig = orig[orig["doc_id"].isin(gen_eval["source_id"])]
    sets["paraphrase_originals"] = (orig["text_norm"].tolist(), orig["label"].to_numpy())
    return sets
