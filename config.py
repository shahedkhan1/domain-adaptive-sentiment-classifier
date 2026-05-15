from dataclasses import dataclass


@dataclass
class Config:
    # ── Model ─────────────────────────────────────────────────────────────────
    model_name: str = "distilbert-base-uncased"  # swap to bert-base-uncased if GPU available
    num_labels: int = 2

    # ── Layer freezing (domain adaptation) ────────────────────────────────────
    # DistilBERT has 6 transformer layers.
    # Freezing the bottom layers preserves general language knowledge;
    # only upper layers + classifier head adapt to the target task.
    freeze_layers: int = 3

    # ── Training ──────────────────────────────────────────────────────────────
    epochs: int = 3
    batch_size: int = 16
    max_length: int = 256
    learning_rate: float = 2e-5       # backbone learning rate
    classifier_lr: float = 5e-5       # higher LR for classifier head
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0

    # ── Data ──────────────────────────────────────────────────────────────────
    train_samples: int = 2000         # subset for reasonable training time on CPU
    val_samples: int = 400
    test_samples: int = 500

    # ── Paths ─────────────────────────────────────────────────────────────────
    output_dir: str = "./outputs"
    model_save_path: str = "./outputs/best_model"

    # ── Reproducibility ───────────────────────────────────────────────────────
    seed: int = 42
