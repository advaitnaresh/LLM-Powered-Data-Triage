# Original-code reference

The locked comparison invokes the original Thompson sampler inside a shared lightweight classifier and reward loop. A separate reference attempt uses the original `main_cluster.py`, gensim LDA, Thompson sampler, BERT fine-tuner and validation-based accept/reject loop from VIDA-NYU/LTS commit `7dcd584a271dcde49728a16fd05732d13d395328`. It uses the same Newsgroups pool, validation and held-out split as the locked comparison, with a 200-request budget in ten batches of 20.

The original code is wildlife-specific, so a task adapter supplies GPT-4.1 Mini labels through the capped OpenRouter backend. The adapter uses the shared Newsgroups cleaned text as the LDA and LLM input, rather than the upstream wildlife preprocessor. Other changes set weight decay to 0.0 instead of the source's `None`, load local model/tokenizer weights, and use Apple MPS where available. The unmodified 512-token, 20-epoch configuration put the 16-GB Mac under severe memory pressure and was stopped during its first training round. The reduced-compute run uses 128-token inputs, two epochs, training batches of four, evaluation batches of 16 and disables gradient clipping. Those changes make this an **adapted original-code reference**, not a faithful reproduction of the published full-compute experiment. The upstream acceptance metric is weighted F1; final evaluation reports positive-class metrics separately. It is one run, not three-seed evidence.

## Observed reference result

The reduced-compute run completed ten rounds and requested 193 labels against a nominal maximum of 200. The upstream sampler returned a short batch when a cluster was exhausted. On the same 2,195-record held-out set, containing 115 positives, the final accepted BERT checkpoint predicted every record negative: accuracy 0.9476 but positive-class precision, recall and F1 all 0. The upstream weighted validation F1 looked high despite this failure to identify the target class. The result is conditional on the adapted settings and one seed; it cannot establish that unmodified full-compute original LTS would behave the same way. The reference's 173 new model calls and 20 cache hits cost $0.02635 in this run; a separately stopped initial attempt is not included in that figure.

## Setup

In the project root, install the normal project environment and prepare the data as described in the README. Then:

```sh
git clone https://github.com/VIDA-NYU/LTS.git data/raw/LTS
git -C data/raw/LTS checkout 7dcd584a271dcde49728a16fd05732d13d395328
uv venv .venv-lts --python 3.11
uv pip install --python .venv-lts/bin/python -r requirements-upstream.txt
.venv-lts/bin/python -m nltk.downloader -d data/raw/nltk punkt
.venv/bin/hf download google-bert/bert-base-uncased config.json tokenizer.json tokenizer_config.json vocab.txt model.safetensors --revision 86b5e0934494bd15c9632b12f734a8a67f723594 --local-dir data/raw/models/bert-base-uncased
.venv-lts/bin/python -u scripts/run_upstream_reference.py --reduced-compute
```

The labeler requires a valid OpenRouter key with the non-resetting $5 key cap described in the README. The reference script refuses to overwrite a non-empty result directory. Once all ten rounds finish, run `scripts/evaluate_upstream_reference.py` with the isolated Python to evaluate the last accepted BERT checkpoint on the same held-out records. Do not interpret validation metrics or an incomplete run as held-out results. Raw data, checkpoints, label responses and predictions remain under the ignored `data/raw` and `outputs` directories.
