import os
import torch
import torch.nn as nn
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, classification_report
from tqdm import tqdm


class Trainer:
    """
    Custom training loop with:
      - Differential learning rates (backbone vs classifier head)
      - Linear warmup + linear decay scheduler
      - Gradient clipping
      - Best-model checkpointing by validation accuracy
    """

    def __init__(self, model: nn.Module, config, device: str):
        self.model = model.to(device)
        self.cfg = config
        self.device = device
        self.criterion = nn.CrossEntropyLoss()
        self.best_val_acc = 0.0
        self.history: dict[str, list] = {"train_loss": [], "val_loss": [], "val_acc": [], "val_f1": []}

    def _build_optimizer(self) -> AdamW:
        """Differential learning rates: higher LR for classifier head."""
        backbone_params = [
            p for n, p in self.model.named_parameters()
            if "classifier" not in n and p.requires_grad
        ]
        head_params = [
            p for n, p in self.model.named_parameters()
            if "classifier" in n and p.requires_grad
        ]
        return AdamW(
            [
                {"params": backbone_params, "lr": self.cfg.learning_rate},
                {"params": head_params, "lr": self.cfg.classifier_lr},
            ],
            weight_decay=self.cfg.weight_decay,
        )

    def _train_epoch(self, loader: DataLoader, optimizer: AdamW, scheduler) -> tuple[float, float]:
        self.model.train()
        total_loss, all_preds, all_labels = 0.0, [], []

        for batch in tqdm(loader, desc="  Train", leave=False):
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = batch["labels"].to(self.device)

            logits = self.model(input_ids, attention_mask)
            loss = self.criterion(logits, labels)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()
            all_preds.extend(logits.argmax(dim=-1).cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

        return total_loss / len(loader), accuracy_score(all_labels, all_preds)

    @torch.no_grad()
    def _evaluate(self, loader: DataLoader, desc: str = "  Eval") -> tuple:
        self.model.eval()
        total_loss, all_preds, all_labels = 0.0, [], []

        for batch in tqdm(loader, desc=desc, leave=False):
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = batch["labels"].to(self.device)

            logits = self.model(input_ids, attention_mask)
            loss = self.criterion(logits, labels)

            total_loss += loss.item()
            all_preds.extend(logits.argmax(dim=-1).cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

        acc = accuracy_score(all_labels, all_preds)
        f1 = f1_score(all_labels, all_preds, average="weighted")
        return total_loss / len(loader), acc, f1, all_preds, all_labels

    def fit(self, train_loader: DataLoader, val_loader: DataLoader, save_path: str) -> dict:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        optimizer = self._build_optimizer()
        total_steps = len(train_loader) * self.cfg.epochs
        warmup_steps = int(total_steps * self.cfg.warmup_ratio)
        scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

        print(f"\nTraining on {self.device.upper()} | {self.cfg.epochs} epochs | "
              f"batch={self.cfg.batch_size} | max_len={self.cfg.max_length}")
        print("─" * 70)

        for epoch in range(1, self.cfg.epochs + 1):
            train_loss, train_acc = self._train_epoch(train_loader, optimizer, scheduler)
            val_loss, val_acc, val_f1, _, _ = self._evaluate(val_loader)

            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["val_acc"].append(val_acc)
            self.history["val_f1"].append(val_f1)

            marker = " ✓" if val_acc > self.best_val_acc else ""
            print(
                f"Epoch {epoch}/{self.cfg.epochs}  "
                f"train_loss={train_loss:.4f}  train_acc={train_acc:.4f}  "
                f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}  val_f1={val_f1:.4f}{marker}"
            )

            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                torch.save(self.model.state_dict(), f"{save_path}.pt")

        print(f"\nBest val_acc: {self.best_val_acc:.4f} — model saved to {save_path}.pt")
        return self.history

    @torch.no_grad()
    def test(self, loader: DataLoader, label_names: list[str], desc: str = "Test") -> float:
        """Evaluate and print a full classification report."""
        self.model.eval()
        _, acc, f1, preds, labels = self._evaluate(loader, desc=f"  {desc}")
        print(f"\n── {desc} Results ──")
        print(f"  Accuracy: {acc:.4f}  |  F1: {f1:.4f}")
        print(classification_report(labels, preds, target_names=label_names))
        return acc
