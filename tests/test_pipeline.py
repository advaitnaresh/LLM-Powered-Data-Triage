import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from triage import labeling
from triage.config import (ClusterConfig, DatasetConfig, ExperimentConfig, LabelerConfig,
                           SamplerConfig, SplitConfig, load_config)
from triage.data import clean, load_emotions, make_task, split
from triage.pipeline import run_experiment
from triage.samplers import SampleContext, ThompsonLTSSampler, make_sampler


@pytest.fixture
def csv_path(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("mk", "scripts/make_sample_data.py")
    mk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mk)
    path = tmp_path / "smoke.csv"
    mk.main(str(path), n=600)
    return path


def make_cfg(csv_path, tmp_path, **over):
    cfg = ExperimentConfig(
        name="t",
        dataset=DatasetConfig(name="csv", path=str(csv_path), positive_label="earnings"),
        split=SplitConfig(val_size=80),
        cluster=ClusterConfig(method="kmeans", n_clusters=4),
        labeler=LabelerConfig(backend="simulated"),
        methods=["random", "cluster", "lts", "lts_uncertainty"],
        budgets=[40, 80],
        batch_size=20,
        output_dir=str(tmp_path / "out"),
    )
    for k, v in over.items():
        setattr(cfg, k, v)
    return cfg


def test_clean_drops_empty_and_duplicates():
    df = clean(pd.DataFrame({"text": ["a  b", "a b", "", "c"], "label": ["x", "x", "y", "y"]}))
    assert df["text"].tolist() == ["a b", "c"]
    assert df["id"].tolist() == [0, 1]


def test_emotions_loader(tmp_path):
    (tmp_path / "train.txt").write_text("i feel great;joy\nwow; did not expect that;surprise\n")
    df = load_emotions(DatasetConfig(name="emotions", path=str(tmp_path), positive_label="joy"))
    assert df["label"].tolist() == ["joy", "surprise"]
    assert df["text"].iloc[1] == "wow; did not expect that"


def test_splits_are_disjoint(csv_path):
    df = make_task(clean(pd.read_csv(csv_path)), "earnings")
    s = split(df, SplitConfig(val_size=80))
    ids = [set(x["id"]) for x in (s.pool, s.val, s.test)]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])


def test_thompson_prefers_rewarded_arm():
    s = ThompsonLTSSampler(3, SamplerConfig(decay=1.0))
    for _ in range(30):
        s.update(1, 1.0)
        s.update(0, -1.0)
        s.update(2, -1.0)
    ctx = SampleContext(["t"] * 30, np.repeat([0, 1, 2], 10), np.ones(30, bool), None, np.random.default_rng(0))
    arms = [s.select(5, ctx)[1] for _ in range(50)]
    assert np.mean(np.array(arms) == 1) > 0.9


@pytest.mark.parametrize("method", ["random", "cluster", "lts", "lts_uncertainty"])
def test_samplers_return_unique_available(method):
    ctx = SampleContext(["t"] * 50, np.arange(50) % 5, np.arange(50) % 2 == 0, None, np.random.default_rng(0))
    idx, _ = make_sampler(method, 5, SamplerConfig()).select(12, ctx)
    assert len(idx) == 12 == len(set(idx))
    assert ctx.available[idx].all()


def test_end_to_end_simulated(csv_path, tmp_path):
    results = run_experiment(make_cfg(csv_path, tmp_path))
    assert set(results["method"]) == {"random", "cluster", "lts", "lts_uncertainty"}
    assert sorted(results["budget"].unique()) == [40, 80]
    assert results["test_f1"].between(0, 1).all()
    assert (tmp_path / "out" / "t" / "results.csv").exists()


def test_claude_labeler_parses_caches_and_costs(monkeypatch, tmp_path):
    calls = []

    def fake_create(**kwargs):
        calls.append(kwargs)
        relevant = "profit" in kwargs["messages"][0]["content"]
        return SimpleNamespace(
            model=kwargs["model"], stop_reason="end_turn",
            content=[SimpleNamespace(type="text", text=json.dumps({"relevant": relevant}))],
            usage=SimpleNamespace(input_tokens=100, output_tokens=10),
        )

    fake_client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=fake_create)),
                                  messages=SimpleNamespace(create=fake_create))
    import anthropic
    monkeypatch.setattr(anthropic, "Anthropic", lambda: fake_client)

    cfg = LabelerConfig(backend="claude", task_description="earnings news",
                        cache_path=str(tmp_path / "cache.jsonl"), concurrency=2,
                        input_price_per_million=4, output_price_per_million=20)
    lab = labeling.make_labeler(cfg)
    assert lab.label(["big profit", "rain today"]) == [1, 0]
    assert lab.stats.api_calls == 2 and lab.stats.cost_usd > 0
    assert calls[0]["output_config"]["format"]["type"] == "json_schema"

    lab2 = labeling.make_labeler(cfg)  # new process, same cache file
    assert lab2.label(["big profit"]) == [1]
    assert lab2.stats.api_calls == 0 and lab2.stats.cache_hits == 1


def test_clean_drops_missing_values():
    df = clean(pd.DataFrame({"text": [None, "valid", "other"], "label": ["x", "", "y"]}))
    assert df["text"].tolist() == ["other"]


def test_rejects_impossible_budget(csv_path, tmp_path):
    cfg = make_cfg(csv_path, tmp_path, budgets=[10000])
    with pytest.raises(ValueError, match="exceeds pool"):
        run_experiment(cfg)


def test_local_model_generates_and_reuses_labels(monkeypatch, tmp_path):
    import sys

    calls = []
    tokenizer = SimpleNamespace(apply_chat_template=lambda *a, **k: "prompt",
                                encode=lambda text: list(text))
    def generate(*args, **kwargs):
        calls.append(kwargs)
        return '{"relevant": true}'
    monkeypatch.setitem(sys.modules, "mlx_lm", SimpleNamespace(load=lambda model: (object(), tokenizer), generate=generate))
    monkeypatch.setitem(sys.modules, "mlx_lm.sample_utils", SimpleNamespace(make_sampler=lambda **kw: object()))
    cfg = LabelerConfig(backend="mlx", model="local-model", task_description="earnings",
                        cache_path=str(tmp_path / "cache.jsonl"))
    lab = labeling.make_labeler(cfg)
    assert lab.label(["example"], [0]) == [1]
    assert lab.label(["example"], [0]) == [1]
    assert len(calls) == 1 and lab.stats.cache_hits == 1 and lab.stats.cost_usd == 0


def test_openrouter_rejects_paid_models(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    with pytest.raises(ValueError, match="must be openrouter/free"):
        labeling.make_labeler(LabelerConfig(backend="openrouter", model="paid/model", task_description="news"))


def test_openrouter_uses_zero_price_ceiling_and_caches(monkeypatch, tmp_path):
    import io
    calls = []
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    def fake_open(request, timeout):
        calls.append(json.loads(request.data))
        data = {"model": "vendor/model:free", "choices": [{"finish_reason": "stop", "message": {"content": '{"relevant": true}'}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 4}}
        return io.BytesIO(json.dumps(data).encode())
    monkeypatch.setattr(labeling, "urlopen", fake_open)
    cfg = LabelerConfig(backend="openrouter", model="openrouter/free", task_description="news",
                        cache_path=str(tmp_path / "cache.jsonl"))
    lab = labeling.make_labeler(cfg)
    assert lab.label(["article"], [0]) == [1]
    assert lab.label(["article"], [0]) == [1]
    assert len(calls) == 1
    assert calls[0]["provider"]["max_price"] == {"prompt": 0, "completion": 0}
    assert lab.stats.input_tokens == 12 and lab.stats.cost_usd == 0


def test_bad_model_responses_are_not_cached(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    cfg = LabelerConfig(backend="openrouter", model="openrouter/free", task_description="news",
                        cache_path=str(tmp_path / "cache.jsonl"))
    lab = labeling.make_labeler(cfg)
    responses = iter(["bad response", '{"relevant": true}'])
    monkeypatch.setattr(lab, "_request", lambda prompt: {"model": cfg.model, "text": next(responses),
                        "stop_reason": "stop", "input_tokens": 1, "output_tokens": 1})
    assert lab.label(["article"]) == [None]
    assert lab.label(["article"]) == [1]
    assert lab.stats.api_calls == 2 and lab.stats.parse_errors == 1


def test_shipped_configs_parse():
    for name in ("smoke", "r8_earn", "emotions_surprise"):
        load_config(f"configs/{name}.yaml")
