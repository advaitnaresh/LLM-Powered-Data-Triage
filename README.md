# LLM-Powered Data Triage

Evaluating and extending **Lean-to-Sample (LTS)** across datasets
(NYU, Team A2K Triage). LTS picks which records to send to an LLM for labeling,
trains a small classifier on those LLM labels, and uses a multi-armed bandit
over clusters to spend the labeling budget where it helps most.

This repo builds on [tangfqj/LLM-Powered-Data-Triage](https://github.com/tangfqj/LLM-Powered-Data-Triage), a configurable re-implementation of the
[VIDA-NYU/LTS](https://github.com/VIDA-NYU/LTS) loop so that the methods can be
compared **at equal requested-label budget** on Reuters R8, Emotions, and 20 Newsgroups. The `lts` method is an LTS-inspired approximation, not a direct run of the original implementation. A faithful original-LTS baseline is still needed for a claim comparing against original LTS.

## Pipeline

```
raw data ─► clean + one-vs-rest task ─► pool / val / test split
                                           │
pool ─► clusters (LDA or KMeans) ─► sampler picks batch ─► LLM labels (cached)
            ▲                                                   │
            └──── reward (Δ val F1) ◄── classifier retrained ◄──┘
                                           │
                              held-out metrics at configured budgets
```

| Module | What it does |
|---|---|
| `src/triage/data.py` | Loaders (`r8`, `emotions`, generic `csv`), cleaning, one-vs-rest, splits, class counts. Register new datasets in `LOADERS`. |
| `src/triage/cluster.py` | LDA dominant topic (as in original LTS) or KMeans over TF-IDF. Clusters = bandit arms. |
| `src/triage/samplers.py` | `random`, `cluster` (stratified), `lts` (Thompson sampling, original defaults α=β=0.5, decay 0.99, half predicted-pos/half predicted-neg), `lts_uncertainty` (extension slot). |
| `src/triage/labeling.py` | Free local MLX labeler on Apple Silicon, optional Claude labeler, response cache, usage tracking and an offline `simulated` labeler. |
| `src/triage/prompts.py` | Prompt templates as data; select by key or a `.txt` path in the config. |
| `src/triage/classifier.py` | TF-IDF + logistic regression baseline classifier. |
| `src/triage/pipeline.py` | The sample → label → train → reward loop; snapshots held-out metrics at configured budgets. |
| `src/triage/report.py` | Summary table (mean ± std over seeds) and F1/recall vs budget plot. |

## Setup

See the [final project report](docs/final-report.md) and [presentation](results/Final_Project_Study.pptx) for results, costs, and limitations.

See [experiment status and protocol](docs/experiment-status.md) for dataset provenance, verified class counts, and work still required before reporting research findings.
See [methodology](docs/methodology.md) for the study design and the differences from the original LTS implementation.
See [paid-model follow-up](docs/paid-followup.md) for the capped experiments, label audits and limitations.

```bash
uv sync --extra dev --extra local
source .venv/bin/activate
hf download mlx-community/Qwen3-4B-Instruct-2507-4bit --revision 50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b --local-dir data/raw/models/qwen3-4b
```

The default experiment configs use a local open-weight model on Apple Silicon. The first download is about 2.3 GB; subsequent inference runs locally without an API fee or key, though it uses your computer's electricity and compute. For other hardware, use an MLX-compatible Mac or configure another supported backend. Claude is optional and requires `ANTHROPIC_API_KEY`; Claude API usage incurs charges.

### Free OpenRouter option

Set `OPENROUTER_API_KEY` in the environment or an ignored `.env` file at the project root (`OPENROUTER_API_KEY=your_key`). Never commit or share the key. Then run `triage run configs/r8_earn_openrouter_pilot.yaml` or the corresponding Emotions pilot. The backend accepts only `openrouter/free` or a model ID ending in `:free` and sends a zero-price provider ceiling. It does not fall back to paid models. Free requests are rate limited; on accounts without purchased credits, OpenRouter documents up to 50 requests per day and 20 per minute, including failed attempts. Cached responses reduce repeat requests. A rate-limit error stops the run; retry later with the same cache.

The `openrouter/free` router can select different underlying models on different calls. Actual model IDs are saved in the ignored response cache. For a controlled study, choose a currently available specific `:free` model in the YAML and keep it fixed. Availability and free-tier limits may change. OpenRouter requests send dataset text to external providers.

The `*_openrouter.yaml` experiment configs use a fixed free model, while the smaller `*_openrouter_pilot.yaml` files test the free router. A full run may exceed the free daily quota; rerunning resumes cached labels, but intermediate experiment tables are only written after a trajectory completes. Check the actual labels and parse failures before using results.

### Capped paid experiment

`configs/r8_grain_paid_study.yaml` opts into paid GPT-4.1 Mini. Its backend checks the OpenRouter key before every request and refuses paid calls unless the key has a non-resetting limit of at most $5 and remaining credit. It restricts the model, provider token prices, prompt size, and output length, and allows at most four concurrent requests. Set a key limit in OpenRouter itself: the server-side cap, not the local configuration, is the spending control. The $5 key limit leaves a margin under this project's $10 authorized ceiling. Charges from other applications, billing fees, and a key whose settings are changed concurrently need separate consideration. Free and local configs do not require paid access.

The `query` method ranks the unlabeled text pool by TF-IDF similarity to the task description; `query_mixed` combines top-ranked records and random records. Neither uses pool reference labels in ranking; the classifier still trains exclusively on LLM-generated labels. Compare methods at the same requested-label budgets.

Set `threshold_mode: validation_f1` to select the classification threshold using validation labels only. Small positive counts can make this threshold unstable. `dataset.exclude_ids_path` optionally excludes a CSV of cleaned dataset `id` values before splitting; the emotion study uses this to reserve records seen during prompt-development audits. The IDs depend on the exact cleaned dataset and source files described in `docs/experiment-status.md`.

The emotion v2 audit used `scripts/audit_paid_labeler.py` with `--exclude-audit outputs/emotions_surprise_paid_pilot_label_audit/labels.csv --seed 43` to avoid repeating the original audit examples. Its results use reference labels for evaluation and are not a substitute for human review.

The independent 20 Newsgroups follow-up is specified in [the locked plan](docs/confirmation-plan.md). Run `python scripts/prepare_20newsgroups.py` to fetch only the benchmark training portion, then clone `https://github.com/VIDA-NYU/LTS.git` to `data/raw/LTS` at commit `7dcd584a271dcde49728a16fd05732d13d395328`. The `upstream_thompson` method executes the hash-verified upstream sampler with prediction filtering disabled inside the shared classifier/reward framework. It is a direct sampler test, not a reproduction of the original full BERT/LDA pipeline. The confirmation configuration delays held-out evaluation until the final budget.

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
triage run    configs/r8_earn_local_pilot.yaml
triage run    configs/emotions_surprise_local_pilot.yaml
triage run    configs/r8_earn_local_study.yaml
triage run    configs/r8_grain_local_study.yaml
triage run    configs/emotions_surprise_local_study.yaml
triage run    configs/r8_earn.yaml          # all methods × budgets × seeds
triage report outputs/r8_earn               # summary.csv + budget_curves.png
python scripts/build_study_report.py         # after all three local study runs finish
triage export outputs/newsgroups_space_confirmation --method query_mixed --seed 0
```

Outputs per experiment in `outputs/<name>/`: `results.csv` (one row per
method/seed/budget), `labeled_<method>_seed<k>.csv` (what was sampled and how
the LLM labeled it), `label_stats.json`, `summary.csv`, `budget_curves.png`.
Each run also writes its resolved configuration and split files. Usable LLM responses are cached in `outputs/llm_cache.jsonl`, so reruns and
other methods reuse labels already paid for.

`triage export` rebuilds the chosen trajectory's classifier using its saved LLM labels and writes an editable CSV with text, relevance probability and predicted label for eligible records not sent for labeling. Validation, held-out, reserved and previously requested records are excluded. If a sampling-pool cap was used, eligible records outside the cap are included. The saved `classifier.joblib` is a Python pickle-based artifact: load it only if you trust its source. Raw texts and model artifacts stay in ignored local output directories.

To prepare a blinded manual label review after a run, use `python scripts/create_review_sample.py outputs/<name> --size 40`. A reviewer can fill `reviewer_label` and `reviewer_notes` in `manual_review.csv`; compare with `manual_review_key.csv` only after review. The sample deliberately oversamples disagreements and is not a representative estimate of overall label accuracy.

**Tip:** start with `dataset.max_pool_size: 2000`, one seed and small budgets
for the pilot. Local inference reports $0 in API fees, not the cost of electricity or hardware. If using Claude, set both `labeler.input_price_per_million` and `labeler.output_price_per_million` to current USD prices; otherwise cost is blank. Costs are incremental cache misses, so shared-cache ordering affects per-method spending. Estimates do not account for different fallback-model pricing.

## Rules this codebase keeps

- Training labels come only from the LLM. The dataset's gold labels are used for
  the val set (LTS reward / model selection), the held-out test set, and the
  `llm_*` label-quality columns, never as training labels.
- The `simulated` labeler (gold + noise) is for testing the pipeline offline only;
  never report its numbers as LLM results.
- Test data is never used for sampling, training, or reward. Test metrics can be recorded at every budget, but the locked confirmation study withholds them until the final budget. Avoid choosing methods based on repeated test inspection.

## Differences from the original LTS code

- scikit-learn LDA instead of gensim; TF-IDF + logistic regression instead of a
  fine-tuned BERT (fast enough for budget sweeps over several seeds; the separate adapted upstream BERT reference is described in `docs/upstream-reference.md`).
- Reward = change in val F1 since the previous round (original: metric minus a
  fixed baseline, with rejected rounds reverted). `sampler.reward: positive_rate`
  is a label-only alternative that needs no val set.
- The default labeler is local Qwen3 4B instead of the original model. Its JSON response is validated but is not constrained by a schema, so failures count against the requested-label budget. The model and prompt should be held fixed for comparisons.

## Where to extend

- New dataset: add a loader to `LOADERS` in `data.py` + a YAML config.
- New prompt: add to `PROMPTS` or point `labeler.prompt` at a `.txt` file.
- New sampling strategy: subclass `Sampler` and register it in `make_sampler`
  (`UncertaintyLTSSampler` is the starting point for the proposal's step 5).

```bash
pytest -q
```
