# Experiment status and protocol

The final [Newsgroups follow-up](final-report.md) ran the pinned upstream sampler alongside the shared-pipeline methods and completed one reduced-compute original-code BERT reference. This reference is adapted rather than a faithful full-compute replication; independent human review remains outstanding. See [upstream reference](upstream-reference.md) for the concrete deviations and observed result.

For the later capped paid-model study, see [paid-model follow-up](paid-followup.md). It tests a task-description sampler and validation-calibrated thresholds and reports both improvements and remaining limitations.

The code is an LTS-inspired experiment framework, not yet the complete original-LTS comparison. On 2026-12-05, an exploratory local study completed three tasks with three sampling seeds, 1,000 pool records and budgets of 20 and 40 labels per method. At budget 40, all four methods had zero held-out recall on both rare tasks across all seeds. See [the report](local-study-report.md) and [methodology](methodology.md); human review and a faithful original-LTS baseline are pending. API fees were $0; local compute and energy are not priced.

Earlier small real-LLM pilots used Qwen3-4B-Instruct-2507 (4-bit MLX), one seed, 500 pool records, four methods and budgets of 5 and 10 requests per method. The R8 pilot used 32 local inferences and 8 cache hits; Emotions used 29 inferences and 11 cache hits. No responses failed JSON parsing. These tiny pilots checked integration and are not a final comparison.

Two additional integration pilots used the OpenRouter free router with a budget of three requested labels per method, one seed, and a 500-record pool. R8 made 9 API requests and had 1 unusable response; Emotions made 7 API requests and had 7 unusable labels (including repeated cached failures). No model fees were reported. The router selected multiple underlying models; results are not a controlled model comparison. A single probe of `baidu/ernie-5.5-flash-preview:free` returned a valid label, but this is insufficient to establish its reliability or ongoing availability. The full OpenRouter configurations use that fixed free model; validate label quality and availability in a larger pilot before drawing conclusions.

The follow-up fixed-model Emotions pilot stopped with HTTP 429 during its second method. The completed labels remain cached for a later retry; the full pilot did not finish and no comparison should be inferred from it. The cache now excludes unusable responses so a later rerun can retry them.

## Dataset inventory

The files were retrieved on 2026-12-05 from public mirrors and are ignored by Git. Check the original dataset terms before redistribution. The loaders pool the provided splits, deduplicate by normalized text and create new stratified pool, validation and test splits; results therefore do not use the standard benchmark splits.

* R8: [mirror](https://github.com/Cynwell/Text-Level-GNN); train SHA-256 `f2cebcc0203f9092db55fc11b98377a5c30407121b1d633583580e36d0668ed9`, test `2cda485b855244b8995a67b81edc691470059225776627d3c45545206f61a1b2`. After cleaning: 7,595 records; earn 3,915, acq 2,285, crude 366, trade 312, money-fx 278, interest 247, ship 141, grain 51. Earn-vs-rest split: pool 5,776; validation 300; test 1,519.
* Emotions: [mirror](https://github.com/radwaelashry30-crypto/Sentio/tree/main/data); train SHA-256 `3ab03d945a6cb783d818ccd06dafd52d2ed8b4f62f0f85a09d7d11870865b190`, val `34faaa31962fe63cdf5dbf6c132ef8ab166c640254ab991af78f3aea375e79ef`, test `60f531690d20127339e7f054edc299a82c627b5ec0dd5d552d53d544e0cfcc17`. After cleaning: 19,948 records; joy 6,743, sadness 5,794, anger 2,704, fear 2,366, love 1,628, surprise 713. Surprise-vs-rest split: pool 15,658; validation 300; test 3,990.

## Remaining study work

1. Reproduce an original [VIDA-NYU/LTS](https://github.com/VIDA-NYU/LTS) example and adapt it to the same data, splits, labeler and budgets. The current `lts` differs in classifier, reward, and clustering; it cannot establish a comparison with the original implementation.
2. Expand the exploratory budgets and repeat on independent data splits, especially for rare tasks. Local MLX inference is free of API fees. The optional free OpenRouter backend needs a key and is rate limited; use one specific free model to avoid variable routing in a controlled comparison. Record refusals, usable labels, token usage, cache hits and runtime. A shared cache reduces repeated calls and makes incremental spending depend on run order.
3. Use a reviewed validation set. Check class counts and keep the held-out test set out of sampling, reward and model selection. The completed study includes common `earn` and rare `grain` and `surprise` tasks.
4. Draw and manually review a documented sample of LLM labels and model errors. Dataset labels are reference labels, not a substitute for human review. Record reviewer decisions, ambiguous cases and disagreements.
5. Revise the exploratory report and presentation after human review and original-baseline experiments. Do not treat synthetic smoke output as research findings.

The original LTS README requires its own dependencies and an OpenAI key and describes BERT fine-tuning and the wildlife examples. Its data and compute requirements have not been validated here.
