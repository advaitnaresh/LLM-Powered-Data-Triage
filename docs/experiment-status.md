# Experiment status and protocol

The code is an LTS-inspired experiment framework, not yet the completed research study. The only end-to-end run so far used synthetic text and simulated labels. Those numbers are software checks, not evidence about LLM labeling or the research questions.

## Dataset inventory

The files were retrieved on 2026-12-05 from public mirrors and are ignored by Git. Check the original dataset terms before redistribution. The loaders pool the provided splits, deduplicate by normalized text and create new stratified pool, validation and test splits; results therefore do not use the standard benchmark splits.

* R8: [mirror](https://github.com/Cynwell/Text-Level-GNN); train SHA-256 `f2cebcc0203f9092db55fc11b98377a5c30407121b1d633583580e36d0668ed9`, test `2cda485b855244b8995a67b81edc691470059225776627d3c45545206f61a1b2`. After cleaning: 7,595 records; earn 3,915, acq 2,285, crude 366, trade 312, money-fx 278, interest 247, ship 141, grain 51. Earn-vs-rest split: pool 5,776; validation 300; test 1,519.
* Emotions: [mirror](https://github.com/radwaelashry30-crypto/Sentio/tree/main/data); train SHA-256 `3ab03d945a6cb783d818ccd06dafd52d2ed8b4f62f0f85a09d7d11870865b190`, val `34faaa31962fe63cdf5dbf6c132ef8ab166c640254ab991af78f3aea375e79ef`, test `60f531690d20127339e7f054edc299a82c627b5ec0dd5d552d53d544e0cfcc17`. After cleaning: 19,948 records; joy 6,743, sadness 5,794, anger 2,704, fear 2,366, love 1,628, surprise 713. Surprise-vs-rest split: pool 15,658; validation 300; test 3,990.

## Remaining study work

1. Reproduce an original [VIDA-NYU/LTS](https://github.com/VIDA-NYU/LTS) example and adapt it to the same data, splits, labeler and budgets. The current `lts` differs in classifier, reward, and clustering; it cannot establish a comparison with the original implementation.
2. Set up an accessible LLM model and API credentials, set current token prices, and run a small pilot to select budgets and estimate spending. Run multiple seeds and all four methods at the same requested-label budgets. Record refusals and usable labels, token usage, cache hits, incremental cost and runtime. A shared cache reduces repeated purchases but makes per-method incremental cost depend on run order.
3. Add at least one rare R8 category and corresponding precise prompt, and use a reviewed validation set. Check class counts and keep the held-out test set out of sampling, reward and model selection. The current `earn` class is common; the current `surprise` class is rare.
4. Draw and manually review a documented sample of LLM labels and model errors. Dataset labels are reference labels, not a substitute for human review. Record reviewer decisions, ambiguous cases and disagreements.
5. Generate tables and curves from real runs, report uncertainty across seeds and limitations, and prepare a final report and presentation based on observed results. Do not treat synthetic smoke output as research findings.

The original LTS README requires its own dependencies and an OpenAI key and describes BERT fine-tuning and the wildlife examples. Its data and compute requirements have not been validated here.
