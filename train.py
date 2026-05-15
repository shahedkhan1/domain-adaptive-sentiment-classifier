"""
train.py — fine-tune DistilBERT on IMDb then test cross-domain on Rotten Tomatoes and SST-2.

Run:
    python train.py
"""

import os
import random
import torch
import numpy as np
from torch.utils.data import DataLoader
from transformers import DistilBertTokenizerFast

from config import Config
from src.dataset import SentimentDataset, load_imdb, load_rotten_tomatoes, load_sst2
from src.model import SentimentClassifier
from src.trainer import Trainer

LABEL_NAMES = ["Negative", "Positive"]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> None:
    cfg = Config()
    set_seed(cfg.seed)
    os.makedirs(cfg.output_dir, exist_ok=True)
    device = get_device()
    print(f"Device: {device}")

    print(f"Loading tokenizer: {cfg.model_name}")
    tokenizer = DistilBertTokenizerFast.from_pretrained(cfg.model_name)

    print("\nLoading IMDb (source domain)...")
    train_x, train_y, val_x, val_y, test_x, test_y = load_imdb(
        cfg.train_samples, cfg.val_samples, cfg.test_samples, cfg.seed
    )

    def make_loader(x, y, shuffle=False):
        ds = SentimentDataset(x, y, tokenizer, cfg.max_length)
        return DataLoader(
            ds, batch_size=cfg.batch_size, shuffle=shuffle,
            num_workers=2, pin_memory=(device == "cuda")
        )

    train_loader = make_loader(train_x, train_y, shuffle=True)
    val_loader   = make_loader(val_x, val_y)
    test_loader  = make_loader(test_x, test_y)

    print(f"\nBuilding model — freezing {cfg.freeze_layers} layers")
    model = SentimentClassifier(cfg.model_name, cfg.num_labels, freeze_layers=cfg.freeze_layers)

    trainer = Trainer(model, cfg, device)
    trainer.fit(train_loader, val_loader, cfg.model_save_path)

    model.load_state_dict(torch.load(f"{cfg.model_save_path}.pt", map_location=device))
    print("\n" + "=" * 70)

    trainer.test(test_loader, LABEL_NAMES, desc="Source domain -- IMDb")

    print()
    rt_x, rt_y = load_rotten_tomatoes(cfg.test_samples, cfg.seed)
    trainer.test(make_loader(rt_x, rt_y), LABEL_NAMES, desc="Cross-domain -- Rotten Tomatoes")

    print()
    sst_x, sst_y = load_sst2(cfg.test_samples, cfg.seed)
    trainer.test(make_loader(sst_x, sst_y), LABEL_NAMES, desc="Cross-domain -- SST-2 (GLUE)")

    print("\n" + "=" * 70)
    print("Done. Run `streamlit run app.py` to use the demo.")


if __name__ == "__main__":
    main()
