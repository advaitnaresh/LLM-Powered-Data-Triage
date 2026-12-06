# Study methodology and original LTS comparison

## Research design

The local study configurations evaluate one-vs-rest classification for Reuters `earn` (common), Reuters `grain` (rare), and Emotions `surprise` (rare). Each uses the same fixed split, pool of 1,000 records, K-means clusters and Qwen3 local labeler across four sampling methods, with three sampling seeds and requested-label budgets of 20 and 40. The local model is `mlx-community/Qwen3-4B-Instruct-2507-4bit`, revision `50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b`. Pool reference labels are not included in LLM prompts or used to train the classifier. Validation labels determine the adaptive sampling reward; test labels are used for metrics only. The same test set is reused across methods, budgets and seeds, so the reported standard deviations describe sampling-seed variation, not independent dataset splits. Avoid selecting methods from repeated inspection of the test set.

The pool is a random subsample, not a stratified rare-class sample; very rare tasks may have very few positive pool examples. `grain` in R8 is especially small, and its preprocessed texts and task prompt may not have exactly the same semantics as its reference labels. Check actual pool prevalence, LLM-reference agreement and human review before interpreting results. Equal requested budgets do not guarantee equal usable training labels if responses fail. The figures and tables are exploratory; three seeds and a single split do not establish statistical significance.

## Fidelity to the original

The code is an LTS-inspired reimplementation, not the original end-to-end LTS code. The original [VIDA-NYU/LTS](https://github.com/VIDA-NYU/LTS) checkout inspected at commit `7dcd584a271dcde49728a16fd05732d13d395328` uses gensim LDA, Thompson sampling, batch-level BERT fine-tuning and a validation-based acceptance/rejection loop. It also has fixed wildlife-specific prompts, a ten-round main loop, a separate set of pinned dependencies, and local state files. Its published README example uses a paid model and its training code selects CUDA or CPU rather than Apple's Metal device. The LTS-inspired code here uses scikit-learn K-means in these study configs, TF-IDF/logistic regression trained on accumulated labels, and rewards changes in validation F1 without reverting rejected models. Its free local Qwen labeler differs from the original LLM.

These differences mean the study can compare the four methods **in this framework**, but cannot claim that it reproduces or outperforms original LTS. A faithful comparison would require adapting and validating the original pipeline, making its labeling configurable while preserving its training and acceptance logic, using equivalent splits and budgets, and running it under the same task and labeler. The original example was inspected but was not reproduced in this study.

## Human review

Use `scripts/create_review_sample.py` to produce blinded review records and a separately stored answer key. The sampling procedure deliberately includes disagreements with dataset labels, so its review sample cannot estimate population-wide error rate. Have a person independently mark relevant/not relevant/unclear and explain ambiguous decisions before consulting the answer key. Record reviewer identity, instructions, review date and disagreements; dataset labels alone are not manual review.
