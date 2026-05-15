"""
Streamlit demo — Domain-Adaptive Sentiment Classifier.
Run: streamlit run app.py
Requires a trained model at outputs/best_model.pt (run train.py first).
"""

import os
import torch
import streamlit as st
from transformers import DistilBertTokenizerFast

from config import Config
from src.model import SentimentClassifier
from predict import predict

st.set_page_config(page_title="Sentiment Classifier", page_icon="🎭", layout="centered")

st.markdown("""
<style>
    .block-container { padding-top: 2rem; max-width: 780px; }
    .result-box { border-radius: 10px; padding: 1.2rem 1.5rem; margin-top: 1rem; }
    .pos { background: rgba(16,185,129,0.1); border: 1px solid rgba(16,185,129,0.3); }
    .neg { background: rgba(244,63,94,0.1);  border: 1px solid rgba(244,63,94,0.3); }
</style>
""", unsafe_allow_html=True)

MODEL_PATH = "outputs/best_model.pt"
cfg = Config()


@st.cache_resource(show_spinner="Loading model...")
def load():
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = DistilBertTokenizerFast.from_pretrained(cfg.model_name)
    model = SentimentClassifier(cfg.model_name, cfg.num_labels)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device).eval()
    return model, tokenizer, device


# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("## 🎭 Domain-Adaptive Sentiment Classifier")
st.markdown(
    "Fine-tuned **DistilBERT** with targeted layer freezing and transfer learning. "
    "Trained on IMDb — generalises to Rotten Tomatoes, SST-2, and beyond."
)
st.divider()

if not os.path.exists(MODEL_PATH):
    st.warning(
        f"**No trained model found at `{MODEL_PATH}`.**\n\n"
        "Run `python train.py` first to fine-tune the model, then relaunch this app."
    )
    st.stop()

model, tokenizer, device = load()

# ── Input ─────────────────────────────────────────────────────────────────────
examples = [
    "An absolute masterpiece. The performances were breathtaking and the story deeply moving.",
    "Completely unwatchable. Boring, predictable, and a waste of everyone's time.",
    "A decent effort with strong visuals, though the script could have used another pass.",
    "One of the best films I've seen this decade — emotional, funny, and brilliantly acted.",
    "The film had potential but squandered it with a rushed ending and weak character development.",
]

col1, col2 = st.columns([3, 1])
with col1:
    st.markdown("**Enter text to classify:**")
with col2:
    if st.button("📋 Load example", use_container_width=True):
        import random
        st.session_state["demo_text"] = random.choice(examples)

user_text = st.text_area(
    label="text_input",
    label_visibility="collapsed",
    placeholder="Type or paste any text here — movie review, product review, or general opinion...",
    height=120,
    value=st.session_state.get("demo_text", ""),
    key="input_text",
)

col_a, col_b = st.columns([1, 3])
with col_a:
    run = st.button("Analyse →", type="primary", use_container_width=True)
with col_b:
    st.caption(f"Model: `{cfg.model_name}` · Device: `{device}` · Max tokens: {cfg.max_length}")

# ── Prediction ────────────────────────────────────────────────────────────────
if run:
    text = user_text.strip()
    if not text:
        st.warning("Please enter some text first.")
    else:
        with st.spinner("Classifying..."):
            result = predict(text, model, tokenizer, device, cfg.max_length)

        label = result["label"]
        conf = result["confidence"]
        neg_score = result["scores"]["Negative"]
        pos_score = result["scores"]["Positive"]

        css_class = "pos" if label == "Positive" else "neg"
        emoji = "😊" if label == "Positive" else "😞"

        st.markdown(
            f'<div class="result-box {css_class}">'
            f'<strong style="font-size:1.2rem">{emoji} {label}</strong>'
            f'<span style="float:right;font-size:1.1rem">{conf:.1%} confidence</span>'
            f"</div>",
            unsafe_allow_html=True,
        )

        st.markdown("**Score breakdown**")
        st.progress(neg_score, text=f"Negative — {neg_score:.4f}")
        st.progress(pos_score, text=f"Positive — {pos_score:.4f}")

# ── Architecture info ─────────────────────────────────────────────────────────
st.divider()
with st.expander("🔬 How it works", expanded=False):
    st.markdown("""
**Architecture:** DistilBERT + 2-layer classification head (Linear → GELU → Linear)

**Layer freezing strategy:**
- Embedding layer + bottom 3 transformer layers → frozen (preserve general language features)
- Top 3 transformer layers + classifier head → trainable (domain-specific adaptation)
- Differential learning rates: backbone `2e-5`, classifier head `5e-5`

**Training:**
- Source domain: IMDb movie reviews (2,000 samples, 3 epochs)
- Optimiser: AdamW with linear warmup + linear decay
- Gradient clipping at 1.0

**Cross-domain generalisation evaluated on:**
- Rotten Tomatoes reviews (different source, similar domain)
- SST-2 / GLUE (academic sentiment, shorter texts)
""")

with st.expander("📦 Project structure", expanded=False):
    st.code("""
domain-adaptive-sentiment-classifier/
├── app.py          # This Streamlit demo
├── train.py        # Fine-tuning script
├── predict.py      # CLI inference
├── config.py       # Hyperparameters
├── src/
│   ├── dataset.py  # Multi-domain data loaders
│   ├── model.py    # DistilBERT + layer freezing
│   └── trainer.py  # Training loop + evaluation
└── outputs/
    └── best_model.pt
""", language="text")
