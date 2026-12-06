"""Run the upstream LTS main loop on the Newsgroups pool, with explicit adapters.

Requires the separately installed upstream-compatible environment, pinned
upstream checkout, local BERT weights and NLTK punkt. This is an exploratory
reference run, not part of the locked sampler comparison. It preserves the
upstream LDA, Thompson sampler, BERT trainer and accept/reject loop; adapters
replace the wildlife-specific labeler and make BERT use Apple MPS when present.
It does not access held-out labels or evaluate on the held-out set.
"""
import hashlib
import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "data/raw/LTS"))
from triage.config import load_config
from triage.labeling import make_labeler
from triage.pipeline import prepare


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reduced-compute", action="store_true",
                        help="Adapt sequence length, epochs and batch sizes for a lower-memory exploratory run")
    options = parser.parse_args()
    os.chdir(ROOT)
    upstream = ROOT / "data/raw/LTS"
    source = upstream / "thompson_sampling.py"
    if hashlib.sha256(source.read_bytes()).hexdigest() != "76971d9f0ec806c5c3a98fe1e75857a5cd4113e308f26da528064d04aac8ff34":
        raise RuntimeError("Unexpected upstream sampler revision")
    work = ROOT / ("outputs/upstream_reference_reduced" if options.reduced_compute else "outputs/upstream_original_reference")
    if work.exists() and any(work.iterdir()):
        raise RuntimeError("Reference output directory is not empty; preserve the existing run")
    work.mkdir(parents=True, exist_ok=True)
    cfg = load_config(ROOT / "configs/newsgroups_space_confirmation.yaml")
    cfg.labeler.cache_path = str(ROOT / "outputs/upstream_reference_llm_cache.jsonl")
    labeler = make_labeler(cfg.labeler)
    split = prepare(cfg)

    import nltk
    nltk.data.path.insert(0, str(ROOT / "data/raw/nltk"))
    nltk.download = lambda *args, **kwargs: True  # punkt was installed explicitly
    import torch
    import main_cluster
    import fine_tune
    from LDA import LDATopicModel
    if options.reduced_compute:
        training_arguments = fine_tune.TrainingArguments
        def reduced_training_arguments(**kwargs):
            kwargs.update(num_train_epochs=2, per_device_train_batch_size=4,
                          per_device_eval_batch_size=16, max_grad_norm=0.0)
            return training_arguments(**kwargs)
        fine_tune.TrainingArguments = reduced_training_arguments

    bert_dir = ROOT / "data/raw/models/bert-base-uncased"
    tokenizer_loader = fine_tune.BertTokenizer.from_pretrained
    fine_tune.BertTokenizer.from_pretrained = lambda *args, **kwargs: tokenizer_loader(str(bert_dir), local_files_only=True)
    original_trainer = fine_tune.BertFineTuner

    class MacBertFineTuner(original_trainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.weight_decay = 0.0  # upstream sets None; current TrainingArguments requires a number
            if torch.backends.mps.is_available():
                self.device = "mps"
                self.model.to(self.device)

        def update_model(self, *args, **kwargs):
            super().update_model(*args, **kwargs)
            self.model.to(self.device)

        def create_dataset(self, train, test):
            if not options.reduced_compute:
                return super().create_dataset(train, test)
            from datasets import Dataset, DatasetDict
            def tokenize(element):
                return self.tokenizer(element["title"], padding="max_length", truncation=True, max_length=128)
            data = DatasetDict({"train": Dataset.from_pandas(train[["title", "label"]]),
                                "val": Dataset.from_pandas(test[["title", "label"]])})
            return data.map(tokenize, batched=True), fine_tune.DataCollatorWithPadding(tokenizer=self.tokenizer)

    class TaskLabeler:
        def __init__(self, label_model=None):
            pass
        def set_model(self):
            pass
        def generate_inference_data(self, frame, column):
            return pd.DataFrame({"id": frame["id"], "title": frame["title"],
                                 "training_text": frame[column], "text": frame[column]})
        def predict_animal_product(self, row):
            label = labeler.label([row["text"]])[0]
            if label is None:
                raise RuntimeError("LLM returned no usable label; upstream run stopped")
            return "relevant animal" if label == 1 else "not a relevant animal"

    # Preserve upstream code paths while replacing only environment/task adapters.
    main_cluster.BertFineTuner = MacBertFineTuner
    main_cluster.Labeling = TaskLabeler
    np.random.seed(0)
    torch.manual_seed(0)
    pool = split.pool[["id", "text"]].rename(columns={"text": "title"}).copy()
    pool["id"] = "record-" + pool["id"].astype(str)
    pool["clean_title"] = pool["title"]
    print("Creating topics with the original gensim LDA implementation", flush=True)
    pool["label_cluster"] = LDATopicModel(num_topics=8).fit_transform(pool["clean_title"].tolist())
    pool.to_csv(work / "pool_lda.csv", index=False)
    split.val[["text", "gold"]].rename(columns={"text": "title", "gold": "label"}).to_csv(work / "validation.csv", index=False)
    (work / "run_info.json").write_text(json.dumps({"budget": 200, "batch_size": 20,
        "source_commit": "7dcd584a271dcde49728a16fd05732d13d395328",
        "task_config": "configs/newsgroups_space_confirmation.yaml", "validation_rows": len(split.val),
        "filter_label": False, "seed": 0, "adaptations": ["task-specific OpenRouter labeler",
        "MPS device when available", "weight_decay=0.0", "local tokenizer and BERT weights"] +
        (["128-token input", "2 epochs", "train batch 4", "evaluation batch 16", "gradient clipping disabled"]
         if options.reduced_compute else [])}, indent=2))
    os.chdir(work)
    args = ["main_cluster.py", "-sample_size", "20", "-filename", str(work / "pool"),
            "-val_path", str(work / "validation.csv"), "-sampling", "thompson",
            "-model_finetune", str(bert_dir), "-labeling", "gpt", "-model", "text",
            "-baseline", "0.0", "-metric", "f1", "-cluster_size", "8"]
    sys.argv = args
    start = time.time()
    try:
        main_cluster.main()
    finally:
        (work / "label_stats.json").write_text(json.dumps(labeler.stats.as_dict(), indent=2))
        (work / "elapsed_seconds.txt").write_text(str(time.time() - start))


if __name__ == "__main__":
    main()
