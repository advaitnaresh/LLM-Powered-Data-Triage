"""Sampling strategies: which unlabeled records to send to the LLM next.

All samplers share one interface so they can be compared at equal budget:

    idx, arm = sampler.select(n, ctx)   # pool row indices to label next
    sampler.update(arm, reward)         # feedback after the round

Methods
-------
random          uniform over the remaining pool
cluster         stratified: spread each batch evenly over clusters (round-robin)
lts             Lean-to-Sample: Thompson sampling over clusters (VIDA-NYU/LTS)
lts_uncertainty extension slot: LTS arm choice + uncertainty-aware picks inside the arm
"""

from __future__ import annotations

from dataclasses import dataclass
import contextlib
import hashlib
import importlib.util
import io
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from .classifier import TextClassifier
from .config import SamplerConfig


@dataclass
class SampleContext:
    texts: list[str]               # full pool
    clusters: np.ndarray           # cluster id per pool row
    available: np.ndarray          # bool mask: not yet labeled
    classifier: TextClassifier | None
    rng: np.random.Generator
    query_scores: np.ndarray | None = None


class Sampler:
    name = "base"

    def select(self, n: int, ctx: SampleContext) -> tuple[np.ndarray, int | None]:
        raise NotImplementedError

    def update(self, arm: int | None, reward: float) -> None:
        pass


class UpstreamThompsonSampler(Sampler):
    """Run the pinned upstream sampler itself with prediction filtering off.

    The surrounding classifier and reward loop are the shared framework, so
    this is an upstream *sampler* comparison, not an original end-to-end LTS
    reproduction. The upstream source writes state in the working directory;
    isolate those files per trajectory and restore the caller's RNG state.
    """
    name = "upstream_thompson"
    SOURCE_SHA256 = "76971d9f0ec806c5c3a98fe1e75857a5cd4113e308f26da528064d04aac8ff34"

    def __init__(self, n_arms, cfg):
        source = Path("data/raw/LTS/thompson_sampling.py").resolve()
        if not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest() != self.SOURCE_SHA256:
            raise RuntimeError("Expected pinned upstream source at data/raw/LTS/thompson_sampling.py; see README")
        spec = importlib.util.spec_from_file_location("triage_upstream_thompson", source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.scratch = tempfile.TemporaryDirectory(prefix="triage-lts-")
        with self._cwd():
            self.upstream = module.ThompsonSampler(n_arms, alpha=cfg.alpha, beta=cfg.beta, decay=cfg.decay)

    @contextlib.contextmanager
    def _cwd(self):
        prior = os.getcwd()
        os.chdir(self.scratch.name)
        try:
            yield
        finally:
            os.chdir(prior)

    def select(self, n, ctx):
        indices = np.flatnonzero(ctx.available)
        frame = pd.DataFrame({"id": indices.astype(str), "label_cluster": ctx.clusters[indices]})
        previous = np.random.get_state()
        try:
            np.random.seed(int(ctx.rng.integers(0, 2**32 - 1)))
            with self._cwd(), contextlib.redirect_stdout(io.StringIO()):
                chosen, arm = self.upstream.get_sample_data(frame, n, False, None)
        finally:
            np.random.set_state(previous)
        return chosen["id"].astype(int).to_numpy(), int(arm)

    def update(self, arm, reward):
        if arm is not None:
            with self._cwd():
                self.upstream.update(arm, reward)


class RandomSampler(Sampler):
    name = "random"

    def select(self, n, ctx):
        avail = np.flatnonzero(ctx.available)
        return ctx.rng.choice(avail, size=min(n, len(avail)), replace=False), None


class QuerySampler(Sampler):
    """Rank records by unsupervised similarity to the task description."""
    name = "query"

    def select(self, n, ctx):
        if ctx.query_scores is None:
            raise ValueError("Query sampling requires task-description similarity scores")
        available = np.flatnonzero(ctx.available)
        # Shuffle first to give reproducible, seed-dependent tie breaking.
        shuffled = ctx.rng.permutation(available)
        ranked = np.argsort(-ctx.query_scores[shuffled], kind="stable")
        return shuffled[ranked[:n]], None


class MixedQuerySampler(QuerySampler):
    """Balance task-relevant examples with random pool coverage."""
    name = "query_mixed"

    def select(self, n, ctx):
        available = np.flatnonzero(ctx.available)
        n = min(n, len(available))
        high, _ = super().select((n + 1) // 2, ctx)
        rest = np.setdiff1d(available, high)
        random = ctx.rng.choice(rest, size=n - len(high), replace=False)
        return np.concatenate([high, random]).astype(int), None


class ClusterSampler(Sampler):
    """Simple cluster-based baseline: equal share from every non-empty cluster."""
    name = "cluster"

    def select(self, n, ctx):
        chosen: list[int] = []
        buckets = {
            c: list(ctx.rng.permutation(np.flatnonzero(ctx.available & (ctx.clusters == c))))
            for c in np.unique(ctx.clusters)
        }
        order = list(ctx.rng.permutation(list(buckets)))
        while len(chosen) < n and any(buckets.values()):
            for c in order:
                if buckets[c] and len(chosen) < n:
                    chosen.append(buckets[c].pop())
        return np.array(chosen, dtype=int), None


class ThompsonLTSSampler(Sampler):
    """Lean-to-Sample, following VIDA-NYU/LTS ``ThompsonSampler``.

    One Beta-Bernoulli bandit per cluster. Each round draws theta_k ~
    Beta(wins_k + alpha, losses_k + beta) for every non-empty cluster, takes
    the batch from the argmax cluster, and after the round records a win if
    the reward is positive (else a loss), then decays all counts.
    """
    name = "lts"

    def __init__(self, n_arms: int, cfg: SamplerConfig):
        self.cfg = cfg
        self.wins = np.zeros(n_arms)
        self.losses = np.zeros(n_arms)
        self.history: list[dict] = []

    def choose_arm(self, ctx: SampleContext) -> int:
        nonempty = np.array([np.any(ctx.available & (ctx.clusters == k)) for k in range(len(self.wins))])
        theta = ctx.rng.beta(self.wins + self.cfg.alpha, self.losses + self.cfg.beta)
        theta[~nonempty] = -np.inf
        return int(np.argmax(theta))

    def pick_within(self, idx: np.ndarray, n: int, ctx: SampleContext) -> np.ndarray:
        """Original LTS: once a classifier exists, half predicted-positive, half predicted-negative."""
        if len(idx) <= n:
            return idx
        if not (self.cfg.split_by_prediction and ctx.classifier is not None):
            return ctx.rng.choice(idx, size=n, replace=False)
        pred = ctx.classifier.predict([ctx.texts[i] for i in idx])
        pos, neg = ctx.rng.permutation(idx[pred == 1]), ctx.rng.permutation(idx[pred == 0])
        k = min(n // 2, len(pos))
        picked = list(pos[:k]) + list(neg[: n - k])
        if len(picked) < n:  # not enough negatives: top up with remaining positives
            picked += list(pos[k : k + n - len(picked)])
        return np.array(picked, dtype=int)

    def select(self, n, ctx):
        arm = self.choose_arm(ctx)
        idx = np.flatnonzero(ctx.available & (ctx.clusters == arm))
        chosen = self.pick_within(idx, n, ctx)
        if len(chosen) < n:  # cluster exhausted: fill the rest at random
            rest = np.setdiff1d(np.flatnonzero(ctx.available), chosen)
            chosen = np.concatenate([chosen, ctx.rng.choice(rest, size=min(n - len(chosen), len(rest)), replace=False)])
        return chosen.astype(int), arm

    def update(self, arm, reward):
        if arm is None:
            return
        if reward > 0:
            self.wins[arm] += 1
        else:
            self.losses[arm] += 1
        self.wins *= self.cfg.decay
        self.losses *= self.cfg.decay
        self.history.append({"arm": arm, "reward": reward})


class UncertaintyLTSSampler(ThompsonLTSSampler):
    """Extension slot (proposal step 5): same bandit, but inside the chosen
    cluster prefer likely-positive (rare-class) records and records the
    classifier is least sure about, instead of a random half/half split.
    Replace or tune this to test your own sampling change."""
    name = "lts_uncertainty"

    def pick_within(self, idx, n, ctx):
        if len(idx) <= n or ctx.classifier is None:
            return super().pick_within(idx, n, ctx)
        p = ctx.classifier.predict_proba([ctx.texts[i] for i in idx])
        n_pos = n // 2
        by_pos = idx[np.argsort(-p)][:n_pos]                        # most likely positive
        remaining = np.setdiff1d(idx, by_pos)
        p_rem = ctx.classifier.predict_proba([ctx.texts[i] for i in remaining])
        by_unc = remaining[np.argsort(np.abs(p_rem - 0.5))][: n - n_pos]  # most uncertain
        return np.concatenate([by_pos, by_unc]).astype(int)


def make_sampler(method: str, n_arms: int, cfg: SamplerConfig) -> Sampler:
    if method == "upstream_thompson":
        return UpstreamThompsonSampler(n_arms, cfg)
    if method == "random":
        return RandomSampler()
    if method == "query":
        return QuerySampler()
    if method == "query_mixed":
        return MixedQuerySampler()
    if method == "cluster":
        return ClusterSampler()
    if method == "lts":
        return ThompsonLTSSampler(n_arms, cfg)
    if method == "lts_uncertainty":
        return UncertaintyLTSSampler(n_arms, cfg)
    raise ValueError(f"Unknown sampling method '{method}'")
