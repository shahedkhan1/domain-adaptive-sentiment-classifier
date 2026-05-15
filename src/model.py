import torch
import torch.nn as nn
from transformers import DistilBertModel, DistilBertConfig


class SentimentClassifier(nn.Module):
    """
    DistilBERT fine-tuned for binary sentiment classification.

    Domain adaptation via selective layer freezing:
      - Bottom `freeze_layers` transformer layers are frozen (general language features)
      - Top layers + classifier head are trainable (task-specific adaptation)
      - Differential learning rates: classifier head uses a higher LR than backbone

    DistilBERT architecture: 6 transformer layers, 768 hidden, 12 attention heads.
    """

    def __init__(
        self,
        model_name: str = "distilbert-base-uncased",
        num_labels: int = 2,
        dropout: float = 0.1,
        freeze_layers: int = 3,
    ):
        super().__init__()
        self.bert = DistilBertModel.from_pretrained(model_name)
        hidden_size = self.bert.config.dim

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, num_labels),
        )

        self._apply_layer_freezing(freeze_layers)

    def _apply_layer_freezing(self, n_freeze: int) -> None:
        """
        Freeze embeddings and the bottom n_freeze transformer layers.
        Preserves general linguistic features captured during pre-training.
        """
        # Always freeze embedding layer
        for param in self.bert.embeddings.parameters():
            param.requires_grad = False

        # Freeze bottom n_freeze transformer layers
        for i, layer in enumerate(self.bert.transformer.layer):
            if i < n_freeze:
                for param in layer.parameters():
                    param.requires_grad = False

        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen = total - trainable
        print(
            f"Layer freezing applied ({n_freeze} layers frozen)\n"
            f"  Total params:     {total:>12,}\n"
            f"  Trainable params: {trainable:>12,} ({100*trainable/total:.1f}%)\n"
            f"  Frozen params:    {frozen:>12,} ({100*frozen/total:.1f}%)"
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        # [CLS] token — first token of last hidden state
        cls_output = outputs.last_hidden_state[:, 0, :]
        return self.classifier(cls_output)

    def unfreeze_all(self) -> None:
        """Unfreeze all layers for optional second-phase full fine-tuning."""
        for param in self.parameters():
            param.requires_grad = True
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"All layers unfrozen. Trainable params: {trainable:,}")
