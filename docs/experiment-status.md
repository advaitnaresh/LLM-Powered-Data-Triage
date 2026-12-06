# Experiment status and protocol

The code is an LTS-inspired experiment framework, not yet the completed research study. Small real-LLM pilots ran locally on 2026-12-05 using Qwen3-4B-Instruct-2507 (4-bit MLX), one seed, 500 pool records, four methods and budgets of 5 and 10 requests per method. The R8 pilot used 32 local inferences and 8 cache hits; Emotions used 29 inferences and 11 cache hits. No responses failed JSON parsing. The surprise class was rarely sampled, and three of four methods had zero test recall at budget 10. These tiny pilots check integration and expose a rare-class challenge; they are not a defensible comparison or final research result. API fees were $0; local compute and energy are not priced.

Two additional integration pilots used the OpenRouter free router with a budget of three requested labels per method, one seed, and a 500-record pool. R8 made 9 API requests and had 1 unusable response; Emotions made 7 API requests and had 7 unusable labels (including repeated cached failures). No model fees were reported. The router selected multiple underlying models; results are not a controlled model comparison. A single probe of `baidu/ernie-5.5-flash-preview:free` returned a valid label, but this is insufficient to establish its reliability or ongoing availability. The full OpenRouter configurations use that fixed free model; validate label quality and availability in a larger pilot before drawing conclusions.

The follow-up fixed-model Emotions pilot stopped with HTTP 429 during its second method. The completed labels remain cached for a later retry; the full pilot did not finish and no comparison should be inferred from it. The cache now excludes unusable responses so a later rerun can retry them.

## Dataset inventory

The files were retrieved on 2026-12-05 from public mirrors and are ignored by Git. Check the original dataset terms before redistribution. The loaders pool the provided splits, deduplicate by normalized text and create new stratified pool, validation and test splits; results therefore do not use the standard benchmark splits.

* R8: [mirror](https://github.com/Cynwell/Text-Level-GNN); train SHA-256 `f2cebcc0203f9092db55fc11b98377a5c30407121b1d633583580e36d0668ed9`, test `2cda485b855244b8995a67b81edc691470059225776627d3c45545206f61a1b2`. After cleaning: 7,595 records; earn 3,915, acq 2,285, crude 366, trade 312, money-fx 278, interest 247, ship 141, grain 51. Earn-vs-rest split: pool 5,776; validation 300; test 1,519.
* Emotions: [mirror](https://github.com/radwaelashry30-crypto/Sentio/tree/main/data); train SHA-256 `3ab03d945a6cb783d818ccd06dafd52d2ed8b4f62f0f85a09d7d11870865b190`, val `34faaa31962fe63cdf5dbf6c132ef8ab166c640254ab991af78f3aea375e79ef`, test `60f531690d20127339e7f054edc299a82c627b5ec0dd5d552d53d544e0cfcc17`. After cleaning: 19,948 records; joy 6,743, sadness 5,794, anger 2,704, fear 2,366, love 1,628, surprise 713. Surprise-vs-rest split: pool 15,658; validation 300; test 3,990.

## Remaining study work

1. Reproduce an original [VIDA-NYU/LTS](https://github.com/VIDA-NYU/LTS) example and adapt it to the same data, splits, labeler and budgets. The current `lts` differs in classifier, reward, and clustering; it cannot establish a comparison with the original implementation.
2. Choose final budgets after a larger pilot and run multiple seeds and all four methods at the same requested-label budgets. Local MLX inference is free of API fees. The optional free OpenRouter backend needs a key and is rate limited; use one specific free model to avoid variable routing in a controlled comparison. Record refusals, usable labels, token usage, cache hits and runtime. A shared cache reduces repeated calls and makes incremental spending depend on run order.
3. Add at least one rare R8 category and corresponding precise prompt, and use a reviewed validation set. Check class counts and keep the held-out test set out of sampling, reward and model selection. The current `earn` class is common; the current `surprise` class is rare.
4. Draw and manually review a documented sample of LLM labels and model errors. Dataset labels are reference labels, not a substitute for human review. Record reviewer decisions, ambiguous cases and disagreements.
5. Generate tables and curves from real runs, report uncertainty across seeds and limitations, and prepare a final report and presentation based on observed results. Do not treat synthetic smoke output as research findings.

The original LTS README requires its own dependencies and an OpenAI key and describes BERT fine-tuning and the wildlife examples. Its data and compute requirements have not been validated here.
