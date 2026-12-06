"""LLM labelers with an on-disk response cache and cost accounting.

Backends
--------
claude     Claude via the Anthropic SDK, structured JSON output.
simulated  OFFLINE DEV ONLY: returns the dataset's gold label, optionally
           flipped with probability ``simulated_noise``. It exists so the
           pipeline and tests run without API calls. Never report results
           from it as LLM results: the proposal requires LLM-generated
           training labels.

Every response is cached in a JSONL file keyed by (model, prompt), so
re-running an experiment never pays for the same label twice.
"""

from __future__ import annotations

import hashlib
import json
import threading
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
        if rec is None:
            rec = {"key": key, **self._request(prompt)}
            self.cache.put(rec)
            pin, pout = self.cfg.input_price_per_million, self.cfg.output_price_per_million
            with self.stats._lock:
                self.stats.api_calls += 1
                self.stats.input_tokens += rec["input_tokens"]
                self.stats.output_tokens += rec["output_tokens"]
                if pin is not None and pout is not None:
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


def make_labeler(cfg: LabelerConfig, seed: int = 0) -> Labeler:
    if cfg.backend == "claude":
        return ClaudeLabeler(cfg)
    if cfg.backend == "simulated":
        return SimulatedLabeler(cfg, seed)
    raise ValueError(f"Unknown labeler backend '{cfg.backend}'")
