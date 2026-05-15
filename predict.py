"""
CLI inference script.

Usage:
    python predict.py --text "This film was absolutely brilliant."
    python predict.py --text "Terrible. Waste of time." --model_path outputs/best_model.pt
"""

import argparse
import torch
from transformers import DistilBertTokenizerFast
from config import Config
from src.model import SentimentClassifier


def predict(text: str, model: SentimentClassifier, tokenizer, device: str, max_length: int) -> dict:
    encoding = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=max_length,
        return_tensors="pt",
    )
    with torch.no_grad():
        logits = model(
            encoding["input_ids"].to(device),
            encoding["attention_mask"].to(device),
        )
        probs = torch.softmax(logits, dim=-1)[0]
        pred = logits.argmax(dim=-1).item()

    return {
        "label": "Positive" if pred == 1 else "Negative",
        "confidence": float(probs[pred]),
        "scores": {"Negative": float(probs[0]), "Positive": float(probs[1])},
    }


def load_model(model_path: str, cfg: Config, device: str) -> SentimentClassifier:
    model = SentimentClassifier(cfg.model_name, cfg.num_labels)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device).eval()
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Sentiment prediction")
    parser.add_argument("--text", type=str, required=True, help="Text to classify")
    parser.add_argument("--model_path", type=str, default="outputs/best_model.pt")
    args = parser.parse_args()

    cfg = Config()
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    tokenizer = DistilBertTokenizerFast.from_pretrained(cfg.model_name)
    model = load_model(args.model_path, cfg, device)

    result = predict(args.text, model, tokenizer, device, cfg.max_length)

    snippet = args.text[:120] + ("..." if len(args.text) > 120 else "")
    print(f'\nText       : "{snippet}"')
    print(f"Sentiment  : {result['label']}")
    print(f"Confidence : {result['confidence']:.2%}")
    print(f"Neg score  : {result['scores']['Negative']:.4f}")
    print(f"Pos score  : {result['scores']['Positive']:.4f}")


if __name__ == "__main__":
    main()
