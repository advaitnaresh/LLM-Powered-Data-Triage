"""LLM labelers with an on-disk response cache and cost accounting.

Backends
--------
mlx        Free local inference on Apple Silicon via MLX.
claude     Claude via the Anthropic SDK, structured JSON output.
simulated  OFFLINE DEV ONLY: returns the dataset's gold label, optionally
           flipped with probability ``simulated_noise``. It exists so the
           pipeline and tests run without API calls. Never report results
           from it as LLM results: the proposal requires LLM-generated
           training labels.

Usable responses are cached in a JSONL file keyed by (model, prompt), so
re-running an experiment never pays for the same label twice.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import prompts
from .config import LabelerConfig

LABEL_SCHEMA = {
    "type": "object",
    "properties": {"relevant": {"type": "boolean"}},
    "required": ["relevant"],
    "additionalProperties": False,
}


@dataclass
class LabelStats:
    requested: int = 0        # labels asked for (budget units)
    api_calls: int = 0        # cache misses that hit the API
    cache_hits: int = 0
    refusals: int = 0
    parse_errors: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def as_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if not k.startswith("_")}


class ResponseCache:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._data: dict[str, dict] = {}
        if self.path.exists():
            for line in self.path.open():
                if line.strip():
                    rec = json.loads(line)
                    self._data[rec["key"]] = rec

    @staticmethod
    def key(model: str, prompt: str) -> str:
        return hashlib.sha256(f"{model}\x00{prompt}".encode()).hexdigest()

    def get(self, key: str) -> dict | None:
        return self._data.get(key)

    def put(self, rec: dict) -> None:
        with self._lock:
            self._data[rec["key"]] = rec
            with self.path.open("a") as f:
                f.write(json.dumps(rec) + "\n")


class Labeler:
    """Base: label(texts, gold) -> list of 0/1/None (None = no usable label)."""

    def __init__(self, cfg: LabelerConfig):
        self.cfg = cfg
        self.stats = LabelStats()

    def label(self, texts: list[str], gold: list[int] | None = None) -> list[int | None]:
        raise NotImplementedError


class SimulatedLabeler(Labeler):
    def __init__(self, cfg: LabelerConfig, seed: int = 0):
        super().__init__(cfg)
        self.rng = np.random.default_rng(seed)

    def label(self, texts, gold=None):
        if gold is None:
            raise ValueError("SimulatedLabeler needs gold labels")
        self.stats.requested += len(texts)
        flips = self.rng.random(len(gold)) < self.cfg.simulated_noise
        return [int(g) ^ int(f) for g, f in zip(gold, flips)]


class ClaudeLabeler(Labeler):
    def __init__(self, cfg: LabelerConfig):
        super().__init__(cfg)
        import anthropic

        self.client = anthropic.Anthropic()
        self.template = prompts.get_template(cfg.prompt)
        self.cache = ResponseCache(cfg.cache_path)
        if not cfg.task_description:
            raise ValueError("labeler.task_description must say what counts as relevant")

    def _request(self, prompt: str) -> dict:
        kwargs = dict(
            model=self.cfg.model,
            max_tokens=self.cfg.max_tokens,
            system=prompts.SYSTEM,
            messages=[{"role": "user", "content": prompt}],
            output_config={"effort": self.cfg.effort, "format": {"type": "json_schema", "schema": LABEL_SCHEMA}},
        )
        if self.cfg.use_fallbacks:
            resp = self.client.beta.messages.create(
                betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs
            )
        else:
            resp = self.client.messages.create(**kwargs)
        text = next((b.text for b in resp.content if b.type == "text"), "")
        return {
            "model": resp.model,
            "stop_reason": resp.stop_reason,
            "text": text,
            "input_tokens": resp.usage.input_tokens,
            "output_tokens": resp.usage.output_tokens,
        }

    def _label_one(self, text: str) -> int | None:
        prompt = prompts.render(self.template, self.cfg.task_description, text)
        key = ResponseCache.key(self.cfg.model, prompt)
        rec = self.cache.get(key)
        def usable(record):
            try:
                return record["stop_reason"] != "refusal" and isinstance(json.loads(record["text"])["relevant"], bool)
            except (json.JSONDecodeError, KeyError, TypeError):
                return False
        if rec is not None and not usable(rec):
            rec = None
        if rec is None:
            rec = {"key": key, **self._request(prompt)}
            if usable(rec):
                self.cache.put(rec)
            pin, pout = self.cfg.input_price_per_million, self.cfg.output_price_per_million
            with self.stats._lock:
                self.stats.api_calls += 1
                self.stats.input_tokens += rec["input_tokens"]
                self.stats.output_tokens += rec["output_tokens"]
                if self.cfg.backend == "openrouter_paid":
                    self.stats.cost_usd += rec.get("cost_usd", 0.0)
                elif self.cfg.backend == "claude" and pin is not None and pout is not None:
                    self.stats.cost_usd += (rec["input_tokens"] * pin + rec["output_tokens"] * pout) / 1e6
        else:
            with self.stats._lock:
                self.stats.cache_hits += 1
        if rec["stop_reason"] == "refusal":
            with self.stats._lock:
                self.stats.refusals += 1
            return None
        try:
            value = json.loads(rec["text"])["relevant"]
            if not isinstance(value, bool):
                raise ValueError("relevant must be boolean")
            return int(value)
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            with self.stats._lock:
                self.stats.parse_errors += 1
            return None

    def label(self, texts, gold=None):
        self.stats.requested += len(texts)
        with ThreadPoolExecutor(max_workers=self.cfg.concurrency) as pool:
            return list(pool.map(self._label_one, texts))


class MLXLabeler(ClaudeLabeler):
    """Run an open-weight instruction model locally, with a persistent cache."""

    def __init__(self, cfg: LabelerConfig):
        Labeler.__init__(self, cfg)
        if not cfg.task_description:
            raise ValueError("labeler.task_description must say what counts as relevant")
        try:
            from mlx_lm import load
        except ModuleNotFoundError as exc:
            if exc.name != "mlx_lm":
                raise
            raise RuntimeError('Install local dependencies with: uv sync --extra local') from exc
        self.model, self.tokenizer = load(cfg.model)
        self.template = prompts.get_template(cfg.prompt)
        self.cache = ResponseCache(cfg.cache_path)

    def _request(self, prompt: str) -> dict:
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_sampler

        messages = [{"role": "system", "content": prompts.SYSTEM}, {"role": "user", "content": prompt}]
        rendered = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        answer = generate(self.model, self.tokenizer, prompt=rendered,
                          max_tokens=self.cfg.max_tokens, sampler=make_sampler(temp=0.0), verbose=False)
        return {"model": self.cfg.model, "stop_reason": "end_turn", "text": answer,
                "input_tokens": len(self.tokenizer.encode(rendered)),
                "output_tokens": len(self.tokenizer.encode(answer))}

    def label(self, texts, gold=None):
        self.stats.requested += len(texts)
        return [self._label_one(text) for text in texts]


class OpenRouterLabeler(ClaudeLabeler):
    """OpenRouter free models only; no paid model or fallback is permitted."""

    def __init__(self, cfg: LabelerConfig):
        Labeler.__init__(self, cfg)
        if cfg.backend == "openrouter" and cfg.model != "openrouter/free" and not cfg.model.endswith(":free"):
            raise ValueError("OpenRouter model must be openrouter/free or end in :free")
        if cfg.backend == "openrouter_paid" and cfg.model != "openai/gpt-4.1-mini":
            raise ValueError("Only the approved fixed-price GPT-4.1 Mini model is enabled for paid experiments")
        if not cfg.task_description:
            raise ValueError("labeler.task_description must say what counts as relevant")
        self.api_key = os.environ.get("OPENROUTER_API_KEY")
        env_file = Path(".env")
        if not self.api_key and env_file.is_file():
            for line in env_file.read_text().splitlines():
                key, separator, value = line.partition("=")
                if separator and key.strip() == "OPENROUTER_API_KEY":
                    self.api_key = value.strip().strip("\"'")
                    break
        if not self.api_key:
            raise ValueError("Set OPENROUTER_API_KEY in the environment or project .env file")
        self.template = prompts.get_template(cfg.prompt)
        self.cache = ResponseCache(cfg.cache_path)
        self.last_request = 0.0

    def _request(self, prompt: str) -> dict:
        # Conservative pacing for the documented 20 requests/minute free limit.
        paid = self.cfg.backend == "openrouter_paid"
        if paid:
            # Leave a wide margin under the user's $10 ceiling even if a
            # provider processes an in-flight request near the key limit.
            if len(prompt.encode("utf-8")) > 100_000 or not 1 <= self.cfg.max_tokens <= 128:
                raise ValueError("Paid requests require prompts <=100 KB and max_tokens <=128")
            self._check_paid_cap()
        else:
            time.sleep(max(0.0, 3.2 - (time.monotonic() - self.last_request)))
        payload = {"model": self.cfg.model, "messages": [
            {"role": "system", "content": prompts.SYSTEM}, {"role": "user", "content": prompt}],
            "max_tokens": self.cfg.max_tokens, "temperature": 0,
            "provider": {"max_price": {"prompt": 0.4 if paid else 0, "completion": 1.6 if paid else 0}},
            "usage": {"include": True}}
        request = Request("https://openrouter.ai/api/v1/chat/completions",
                          data=json.dumps(payload).encode(), method="POST",
                          headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"})
        self.last_request = time.monotonic()
        try:
            with urlopen(request, timeout=120) as response:
                result = json.load(response)
        except HTTPError as exc:
            raise RuntimeError(f"OpenRouter request failed (HTTP {exc.code}); check key, free-model availability, and rate limits") from None
        except URLError as exc:
            raise RuntimeError(f"OpenRouter connection failed: {exc.reason}") from None
        usage = result.get("usage") or {}
        choice = result["choices"][0]
        if paid and not isinstance(usage.get("cost"), (int, float)):
            raise RuntimeError("OpenRouter omitted request cost; stopping paid runs until usage is reconciled")
        return {"model": result.get("model", self.cfg.model), "stop_reason": choice.get("finish_reason"),
                "text": choice["message"].get("content") or "", "input_tokens": usage.get("prompt_tokens", 0),
                "output_tokens": usage.get("completion_tokens", 0), "cost_usd": usage.get("cost", 0.0)}

    def _check_paid_cap(self):
        req = Request("https://openrouter.ai/api/v1/key", headers={"Authorization": f"Bearer {self.api_key}"})
        try:
            with urlopen(req, timeout=20) as response:
                data = json.load(response)["data"]
        except (HTTPError, URLError, ValueError, KeyError) as exc:
            raise RuntimeError("Cannot verify OpenRouter's key spending cap; paid requests are disabled") from None
        limit, remaining = data.get("limit"), data.get("limit_remaining")
        if (not isinstance(limit, (int, float)) or limit > 5 or limit <= 0 or
            data.get("limit_reset") is not None or not isinstance(remaining, (int, float)) or remaining <= 0):
            raise RuntimeError("Paid requests require a non-resetting OpenRouter key limit of at most $5 and remaining credit")

    def label(self, texts, gold=None):
        self.stats.requested += len(texts)
        if self.cfg.backend == "openrouter_paid":
            # Paid requests run with bounded parallelism. Each request checks
            # the server-side key cap before sending and cache writes are locked.
            with ThreadPoolExecutor(max_workers=min(4, self.cfg.concurrency)) as pool:
                return list(pool.map(self._label_one, texts))
        return [self._label_one(text) for text in texts]


def make_labeler(cfg: LabelerConfig, seed: int = 0) -> Labeler:
    if cfg.backend in {"openrouter", "openrouter_paid"}:
        return OpenRouterLabeler(cfg)
    if cfg.backend == "mlx":
        return MLXLabeler(cfg)
    if cfg.backend == "claude":
        return ClaudeLabeler(cfg)
    if cfg.backend == "simulated":
        return SimulatedLabeler(cfg, seed)
    raise ValueError(f"Unknown labeler backend '{cfg.backend}'")
