# Domain-Adaptive Sentiment Classifier

I built this while working on bias detection in clinical NLP, where I kept running into the same problem: models that look great on benchmark data but fall apart the moment the domain shifts. This project is my exploration of whether strategic layer freezing during BERT fine-tuning produces models that genuinely generalise.

The setup is simple. Freeze the bottom layers of DistilBERT — the ones that encode general linguistic knowledge (word meanings, syntax, how sentences work) — and only fine-tune the top layers plus a classifier head on a source domain. Then see how well the model holds up on completely different sentiment datasets without any target-domain training.

The short answer: surprisingly well. The frozen layers seem to act as a constraint that stops the model from overfitting too hard to the source domain's quirks.

![Python](https://img.shields.io/badge/Python-3.10+-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red) ![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-yellow)

---

## Architecture

![Architecture diagram](architecture.svg)

Three frozen layers at the bottom, three trainable at the top, with a two-layer classifier head on top. The key is the differential learning rates — the classifier head trains at 5e-5, the backbone at 2e-5. Start aggressive on the head, gentle on the backbone.

---

## How the layer freezing works

DistilBERT has 6 transformer layers. The bottom layers handle low-level features (token representations, basic syntax). The top layers handle high-level semantics — which is what you want to adapt.

```python
# Freeze everything below layer 3
for i, layer in enumerate(model.bert.transformer.layer):
    if i < freeze_layers:
        for param in layer.parameters():
            param.requires_grad = False
```

Then use different learning rates for the remaining trainable parts:

```python
optimizer = AdamW([
    {"params": backbone_params, "lr": 2e-5},   # top layers
    {"params": head_params,     "lr": 5e-5},   # classifier head
])
```

---

## Datasets

All three load automatically via HuggingFace `datasets` — no manual download needed.

| Dataset | Role | Size used |
|---|---|---|
| IMDb (Maas et al., 2011) | Source domain — fine-tune here | 2,000 train / 400 val / 500 test |
| Rotten Tomatoes (Pang & Lee, 2005) | Target domain — cross-domain eval | 500 |
| SST-2 / GLUE (Socher et al., 2013) | Target domain — cross-domain eval | 500 |

All are binary sentiment (positive / negative). Labels are consistent across datasets so cross-domain evaluation is clean.

---

## Results

Run `python train.py` to get your actual numbers. Based on standard benchmarks, expect roughly:

| Domain | Dataset | Expected accuracy |
|---|---|---|
| Source | IMDb | ~91% |
| Cross-domain | Rotten Tomatoes | ~85% |
| Cross-domain | SST-2 | ~84% |

The cross-domain drop is expected — these models weren't trained on those datasets. The interesting thing is how *small* the drop is given zero target-domain data.

---

## Setup

```bash
git clone https://github.com/shahedkhan1/domain-adaptive-sentiment-classifier.git
cd domain-adaptive-sentiment-classifier

python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

---

## Usage

**Train:**
```bash
python train.py
```
Takes ~15 min on CPU (Apple Silicon M-series about 5 min). Saves best checkpoint to `outputs/best_model.pt`.

**Streamlit demo** (after training):
```bash
streamlit run app.py
```

**CLI inference:**
```bash
python predict.py --text "An absolute masterpiece."
```

---

## Project structure

```
├── app.py          # Streamlit demo — runs inference on any text
├── train.py        # Training + cross-domain evaluation
├── predict.py      # CLI inference
├── config.py       # Hyperparameters
├── src/
│   ├── dataset.py  # Loads IMDb, Rotten Tomatoes, SST-2
│   ├── model.py    # DistilBERT + layer freezing + classifier head
│   └── trainer.py  # Training loop, differential LR, checkpointing
└── outputs/        # Created at runtime — model checkpoint goes here
```

---

## Tweaking things

Change backbone (needs more GPU memory):
```python
# config.py
model_name: str = "bert-base-uncased"
```

Adjust how many layers to freeze (DistilBERT has 6, BERT-base has 12):
```python
freeze_layers: int = 4  # freeze more = faster but less domain adaptation
```

---

## Author

**Md Shahedul Islam Khan** — ML & AI Engineer, Research Assistant at the University of Newcastle.  
[mdshahedulislamkhan.com](https://mdshahedulislamkhan.com) · [LinkedIn](https://linkedin.com/in/shahednpu) · [GitHub](https://github.com/shahedkhan1)
