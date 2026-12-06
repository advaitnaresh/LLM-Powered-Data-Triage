# LLM-Powered Data Triage

Evaluating and extending **Lean-to-Sample (LTS)** across datasets
(NYU, Team A2K Triage). LTS picks which records to send to an LLM for labeling,
trains a small classifier on those LLM labels, and uses a multi-armed bandit
over clusters to spend the labeling budget where it helps most.

This repo builds on [tangfqj/LLM-Powered-Data-Triage](https://github.com/tangfqj/LLM-Powered-Data-Triage), a configurable re-implementation of the
[VIDA-NYU/LTS](https://github.com/VIDA-NYU/LTS) loop so that the methods can be
compared **at equal requested-label budget** on Reuters R8 and Emotions. The `lts` method is an LTS-inspired approximation, not a direct run of the original implementation. A faithful original-LTS baseline is still needed for a claim comparing against original LTS.

## Pipeline

```
raw data ─► clean + one-vs-rest task ─► pool / val / test split
                                           │
pool ─► clusters (LDA or KMeans) ─► sampler picks batch ─► LLM labels (cached)
            ▲                                                   │
            └──── reward (Δ val F1) ◄── classifier retrained ◄──┘
                                           │
                              test metrics at each budget
```

| Module | What it does |
|---|---|
| `src/triage/data.py` | Loaders (`r8`, `emotions`, generic `csv`), cleaning, one-vs-rest, splits, class counts. Register new datasets in `LOADERS`. |
| `src/triage/cluster.py` | LDA dominant topic (as in original LTS) or KMeans over TF-IDF. Clusters = bandit arms. |
| `src/triage/samplers.py` | `random`, `cluster` (stratified), `lts` (Thompson sampling, original defaults α=β=0.5, decay 0.99, half predicted-pos/half predicted-neg), `lts_uncertainty` (extension slot). |
| `src/triage/labeling.py` | Claude labeler (structured JSON output, JSONL response cache, token/cost tracking) and an offline `simulated` labeler. |
| `src/triage/prompts.py` | Prompt templates as data; select by key or a `.txt` path in the config. |
| `src/triage/classifier.py` | TF-IDF + logistic regression baseline classifier. |
| `src/triage/pipeline.py` | The sample → label → train → reward loop; snapshots test metrics at each budget. |
| `src/triage/report.py` | Summary table (mean ± std over seeds) and F1/recall vs budget plot. |

## Setup

See [experiment status and protocol](docs/experiment-status.md) for dataset provenance, verified class counts, and work still required before reporting research findings.

```bash
uv venv && uv pip install -e ".[dev]"
```

Set `ANTHROPIC_API_KEY` in your environment. Verify that the configured model is available to your account and update the model in the YAML if necessary. API calls incur charges.

### Data

Download from Kaggle into `data/raw/` (git-ignored):

- **Reuters R8** → `data/raw/r8/` (either `r8-train-all-terms.txt` / `r8-test-all-terms.txt`, `label<TAB>text` per line, or a CSV — then set `dataset.path` to the file and `text_column` / `label_column`).
- **Emotions** → `data/raw/emotions/` (`train.txt`, `val.txt`, `test.txt`, `text;label` per line).

## Usage

```bash
# offline smoke test: synthetic data + simulated labels, no API calls
python scripts/make_sample_data.py data/sample/smoke.csv
triage run configs/smoke.yaml

# real experiments
triage stats  configs/r8_earn.yaml          # class counts + split sizes
triage run    configs/r8_earn.yaml          # all methods × budgets × seeds
triage report outputs/r8_earn               # summary.csv + budget_curves.png
```

Outputs per experiment in `outputs/<name>/`: `results.csv` (one row per
method/seed/budget), `labeled_<method>_seed<k>.csv` (what was sampled and how
the LLM labeled it), `label_stats.json`, `summary.csv`, `budget_curves.png`.
Each run also writes its resolved configuration and split files. All LLM responses are cached in `outputs/llm_cache.jsonl`, so reruns and
other methods reuse labels already paid for.

**Tip:** start with `dataset.max_pool_size: 2000`, one seed and small budgets
for the pilot. Set both `labeler.input_price_per_million` and `labeler.output_price_per_million` to current USD prices for your model to estimate cost. Otherwise `cost_usd` is blank for real LLM runs, while token usage is still recorded. Costs are incremental cache misses, so shared-cache ordering affects per-method spending; compare requested budgets for model quality and inspect cache hits and aggregate usage for spending. Estimates do not account for different fallback-model pricing.

## Rules this codebase keeps

- Training labels come only from the LLM. The dataset's gold labels are used for
  the val set (LTS reward / model selection), the held-out test set, and the
  `llm_*` label-quality columns, never as training labels.
- The `simulated` labeler (gold + noise) is for testing the pipeline offline only;
  never report its numbers as LLM results.
- Test data is never used for sampling, training, or reward; metrics are recorded at every budget. Avoid choosing methods based on repeated test inspection.

## Differences from the original LTS code

- scikit-learn LDA instead of gensim; TF-IDF + logistic regression instead of a
  fine-tuned BERT (fast enough for budget sweeps over several seeds; a BERT
  classifier can be added behind the same `fit` / `predict_proba` interface).
- Reward = change in val F1 since the previous round (original: metric minus a
  fixed baseline, with rejected rounds reverted). `sampler.reward: positive_rate`
  is a label-only alternative that needs no val set.
- Claude (`claude-opus-5-5`, low effort, JSON-schema output, server-side
  refusal fallbacks) instead of `gpt-4o-mini`. Model and effort are config
  options (`labeler.model`, `labeler.effort`).

## Where to extend

- New dataset: add a loader to `LOADERS` in `data.py` + a YAML config.
- New prompt: add to `PROMPTS` or point `labeler.prompt` at a `.txt` file.
- New sampling strategy: subclass `Sampler` and register it in `make_sampler`
  (`UncertaintyLTSSampler` is the starting point for the proposal's step 5).

```bash
pytest -q
```
