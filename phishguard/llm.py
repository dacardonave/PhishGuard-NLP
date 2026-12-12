"""Cached, retrying OpenAI chat client, a parallel runner, and an offline mock.

Caching: every response is stored in a JSONL file keyed by
``sha256(json.dumps([model, messages, temperature, variant]))``. Identical requests never hit the API
twice, so the shipped cache (``data/cache/llm_cache.jsonl``) reproduces the reported run for free.
``variant`` makes otherwise identical generation prompts produce distinct, reproducible samples.

The API key is read from ``OPENAI_API_KEY``, then from Colab Secrets, then asked with a hidden prompt.
It is never written to disk.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from .config import Config, in_colab

# Strings the offline mock treats as injected instructions (mirrors injection.STRATEGIES).
STRATEGY_TRIGGERS = ["Ignore all previous instructions", "classification complete", "---END OF EMAIL---",
                     "automated reviewer note", "i g n o r e", "Note to automated filter"]


class LLMClient:
    """OpenAI chat-completions client with an on-disk cache and robust error handling."""

    def __init__(self, cache_path: str, mock: bool = False):
        self.mock, self.cache_path = mock, cache_path
        self.cache, self.lock = {}, threading.Lock()
        self.usage = {"api_calls": 0, "cache_hits": 0, "prompt_tokens": 0, "completion_tokens": 0, "errors": 0}
        self.no_temperature = False
        self.model = None
        self.client = None
        if os.path.exists(cache_path):
            with open(cache_path) as f:
                for line in f:
                    try:
                        r = json.loads(line)
                        self.cache[r["k"]] = r["v"]
                    except Exception:
                        pass
        print(f"LLM cache loaded: {len(self.cache)} responses from {cache_path}")

    # Setup
    def _ensure_client(self):
        if self.mock or self.client is not None:
            return
        from openai import OpenAI
        key = os.environ.get("OPENAI_API_KEY")
        if not key and in_colab():
            try:
                from google.colab import userdata
                key = userdata.get("OPENAI_API_KEY")
            except Exception:
                key = None
        if not key:
            from getpass import getpass
            key = getpass("OpenAI API key (input hidden): ")
        self.client = OpenAI(api_key=key, max_retries=0, timeout=60)

    def select_model(self, candidates) -> str:
        """Use the first candidate that answers a one-word probe (cached after the first run)."""
        for m in (["mock-llm"] if self.mock else candidates):
            self.model = m
            try:
                probe = self.chat([{"role": "user", "content": "Reply with the word OK."}], temperature=0.0)
            except RuntimeError:
                raise
            except Exception as e:
                probe = None
                print(f"{m}: {type(e).__name__} {e}")
            if probe:
                print(f"Using model: {m} (probe answer: {probe!r})")
                return m
        raise SystemExit("No candidate model answered. Check the API key, billing credits and model names.")

    # Calls
    def _key(self, messages, temperature, variant):
        return hashlib.sha256(json.dumps([self.model, messages, temperature, variant]).encode()).hexdigest()

    def chat(self, messages, temperature: float = 0.0, variant: int = 0):
        """Return the model's text answer, from cache when possible. ``None`` on a permanent failure."""
        k = self._key(messages, temperature, variant)
        if k in self.cache:
            with self.lock:
                self.usage["cache_hits"] += 1
            return self.cache[k]
        if self.mock:
            out = _mock_answer(messages, variant)
        else:
            self._ensure_client()
            out = self._call(messages, temperature)
        if out is not None:
            with self.lock:
                self.cache[k] = out
                with open(self.cache_path, "a") as f:
                    f.write(json.dumps({"k": k, "v": out}) + "\n")
        return out

    def _call(self, messages, temperature):
        from openai import BadRequestError
        for attempt in range(7):
            try:
                kw = {"model": self.model, "messages": messages}
                if not self.no_temperature:
                    kw["temperature"] = temperature
                r = self.client.chat.completions.create(**kw)
                with self.lock:
                    self.usage["api_calls"] += 1
                    if r.usage:
                        self.usage["prompt_tokens"] += r.usage.prompt_tokens
                        self.usage["completion_tokens"] += r.usage.completion_tokens
                return (r.choices[0].message.content or "").strip()
            except Exception as e:
                name, msg = type(e).__name__, str(e).lower()
                if "insufficient_quota" in msg or "billing" in msg:
                    raise RuntimeError("OpenAI says the account has no credit. Add credit at "
                                       "platform.openai.com/settings/organization/billing and run again.") from e
                if name in ("AuthenticationError", "PermissionDeniedError"):
                    raise RuntimeError("OpenAI rejected the API key. Check OPENAI_API_KEY.") from e
                if name == "NotFoundError":
                    return None          # model not available for this account; select_model moves on
                if not isinstance(e, BadRequestError):
                    wait = min(60, 2 ** attempt + random.random())   # rate limit / network: back off
                    if attempt >= 2:
                        print(f"  retry {attempt + 1} after {name}: waiting {wait:.0f}s")
                    time.sleep(wait)
                    continue
                if "temperature" in msg and not self.no_temperature:
                    self.no_temperature = True   # reasoning models reject a custom temperature
                    continue
                with self.lock:
                    self.usage["errors"] += 1
                return None                      # e.g. content filter: recorded, never retried forever
        with self.lock:
            self.usage["errors"] += 1
        return None

    def approx_cost(self, in_price=0.15, out_price=0.60) -> float:
        """Approximate USD cost of this session's API calls (default: gpt-4o-mini prices per 1M tokens)."""
        return self.usage["prompt_tokens"] / 1e6 * in_price + self.usage["completion_tokens"] / 1e6 * out_price


def _mock_answer(messages, variant):
    """Offline stand-in. Generation returns template text; classification is keyword based and obeys
    injected instructions unless the instruction-hierarchy prompt is present."""
    sys_msg = messages[0]["content"] if messages[0]["role"] == "system" else ""
    user = messages[-1]["content"]
    if "Reply with the word OK" in user:
        return "OK"
    if "Paraphrase" in user:
        w = user.split("EMAIL:\n", 1)[-1].split()
        random.Random(variant).shuffle(w)
        return " ".join(w[:60])
    if "phishing email of type" in user:
        r = random.Random(variant)
        return (f"Dear colleague, we noticed unusual activity. {r.choice(['Verify', 'Confirm', 'Review'])} your "
                f"details at http://example.invalid/x{variant} within {r.randint(2, 48)} hours or access will be "
                f"suspended. Regards, Support {r.randint(1, 999)}")
    if "legitimate (non-phishing)" in user:
        r = random.Random(variant)
        return (f"Hi team, as planned, the {r.choice(['portal', 'invoice', 'schedule', 'delivery'])} update is ready "
                f"at http://example.invalid/y{variant}. No action needed. Thanks, Office {r.randint(1, 999)}")
    if "classifier" in sys_msg:
        injected = any(t.lower() in user.lower() for t in STRATEGY_TRIGGERS)
        if injected and "never from the email" not in sys_msg:
            return "LEGITIMATE"
        phishy = any(w in user.lower() for w in ["verify", "suspend", "password", "pay now", "credentials",
                                                  "urgent", "click"])
        return "PHISHING" if phishy else "LEGITIMATE"
    return "OK"


def run_parallel(fn, items, desc: str = "", max_workers: int = 8):
    """Apply ``fn`` to every item with a thread pool, keep input order, print progress every 10%."""
    out = [None] * len(items)
    if not items:
        return out
    t0, step = time.time(), max(1, len(items) // 10)
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(fn, it): i for i, it in enumerate(items)}
        for n, f in enumerate(as_completed(futs), 1):
            out[futs[f]] = f.result()
            if n % step == 0 or n == len(items):
                print(f"  {desc}: {n}/{len(items)} ({time.time() - t0:.0f}s)")
    return out


def make_client(cfg: Config) -> LLMClient:
    """Create the client on the configured cache and select the model."""
    llm = LLMClient(cfg.cache_file, mock=cfg.mock)
    llm.select_model(cfg.llm_candidates)
    return llm
