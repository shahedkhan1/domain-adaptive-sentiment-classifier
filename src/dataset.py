"""
Multi-domain sentiment datasets.

Source domain  → IMDb movie reviews        (fine-tune here)
Target domain 1 → Rotten Tomatoes reviews  (cross-domain eval)
Target domain 2 → SST-2 (GLUE)            (cross-domain eval)
"""

from torch.utils.data import Dataset
import torch


class SentimentDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], tokenizer, max_length: int):
        self.labels = torch.tensor(labels, dtype=torch.long)
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt",
        )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels": self.labels[idx],
        }


def load_imdb(n_train: int = 2000, n_val: int = 400, n_test: int = 500, seed: int = 42):
    """IMDb movie reviews — source domain for fine-tuning."""
    from datasets import load_dataset
    raw = load_dataset("imdb")
    train = raw["train"].shuffle(seed=seed).select(range(n_train))
    test_pool = raw["test"].shuffle(seed=seed)
    val = test_pool.select(range(n_val))
    test = test_pool.select(range(n_val, n_val + n_test))
    return (
        list(train["text"]), list(train["label"]),
        list(val["text"]),   list(val["label"]),
        list(test["text"]),  list(test["label"]),
    )


def load_rotten_tomatoes(n_samples: int = 500, seed: int = 42):
    """Rotten Tomatoes reviews — target domain (different style/source)."""
    from datasets import load_dataset
    raw = load_dataset("rotten_tomatoes", split="test")
    data = raw.shuffle(seed=seed).select(range(min(n_samples, len(raw))))
    return list(data["text"]), list(data["label"])


def load_sst2(n_samples: int = 500, seed: int = 42):
    """SST-2 (GLUE) — target domain (academic, shorter texts)."""
    from datasets import load_dataset
    raw = load_dataset("glue", "sst2", split="validation")
    data = raw.shuffle(seed=seed).select(range(min(n_samples, len(raw))))
    return list(data["sentence"]), list(data["label"])
