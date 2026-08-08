"""
Consumer Complaint Classifier
==============================
Production-ready Streamlit app that classifies consumer complaints into
5 categories using a trained GRU (Keras 3 / TensorFlow 2.20) model.

Files expected in the SAME directory as this script:
    - model_gru.keras
    - tokenizer.pkl

Run locally:
    streamlit run app.py
"""

import os
import re
import json
import string
import pickle
import shutil
import zipfile
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import nltk
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import pad_sequences


# =========================================================
# CONFIG
# =========================================================
APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "model_gru.keras"
TOKENIZER_PATH = APP_DIR / "tokenizer.pkl"

# Label order MUST match the LabelEncoder fit order used during training
# (alphabetical order of the original class names).
CLASS_NAMES = [
    "credit_card",
    "credit_reporting",
    "debt_collection",
    "mortgages_and_loans",
    "retail_banking",
]

CLASS_META = {
    "credit_card": {"emoji": "💳", "label": "Credit Card", "color": "#4C6EF5"},
    "credit_reporting": {"emoji": "📊", "label": "Credit Reporting", "color": "#12B886"},
    "debt_collection": {"emoji": "💰", "label": "Debt Collection", "color": "#F59F00"},
    "mortgages_and_loans": {"emoji": "🏠", "label": "Mortgages & Loans", "color": "#E8590C"},
    "retail_banking": {"emoji": "🏦", "label": "Retail Banking", "color": "#7048E8"},
}

EXAMPLE_COMPLAINTS = {
    "credit_card": (
        "I was charged twice for the same purchase on my credit card statement "
        "and the annual fee was applied even though it was supposed to be waived. "
        "I called customer service three times but the duplicate charge was never "
        "refunded."
    ),
    "credit_reporting": (
        "There is an incorrect late payment listed on my credit report that does "
        "not belong to me. I have disputed it with the credit bureau twice but it "
        "keeps reappearing and it is damaging my credit score."
    ),
    "debt_collection": (
        "A debt collection agency keeps calling me multiple times a day about a "
        "debt I already paid off two years ago. They refuse to send me written "
        "proof of the debt and threaten to sue me if I do not pay again."
    ),
    "mortgages_and_loans": (
        "My mortgage servicer increased my monthly payment without any prior "
        "notice and I was never told about the escrow shortage. I am worried I "
        "will go into default because of this sudden change to my loan terms."
    ),
    "retail_banking": (
        "My checking account was frozen without any explanation and I could not "
        "access my funds for over a week. The bank charged me an overdraft fee "
        "during that time even though the freeze was their own error."
    ),
}


# =========================================================
# NLTK SETUP (cached so it only runs once per session)
# =========================================================
@st.cache_resource(show_spinner=False)
def setup_nltk():
    """Download all NLTK resources required for preprocessing."""
    resources = [
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("taggers/averaged_perceptron_tagger", "averaged_perceptron_tagger"),
        ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
    ]
    for path, pkg_id in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            try:
                nltk.download(pkg_id, quiet=True)
            except Exception:
                pass
    return True


def _strip_unsupported_keys(obj, keys=("quantization_config",)):
    """Recursively remove config keys that the installed Keras version
    does not recognize yet (e.g. 'quantization_config' added by newer
    Keras releases than the one currently installed)."""
    if isinstance(obj, dict):
        for k in keys:
            obj.pop(k, None)
        for v in obj.values():
            _strip_unsupported_keys(v, keys)
    elif isinstance(obj, list):
        for v in obj:
            _strip_unsupported_keys(v, keys)
    return obj


def _load_model_with_repair(model_path: Path):
    """Load a .keras model, auto-repairing version-skew issues where the
    file was saved with a newer Keras than what's installed (extra config
    keys like 'quantization_config' cause a hard TypeError on load)."""
    try:
        return load_model(model_path)
    except TypeError as e:
        if "quantization_config" not in str(e) and "Unrecognized keyword" not in str(e):
            raise  # different error, don't mask it

        # Repair: unzip the .keras archive, strip unsupported keys from
        # config.json, rezip, and retry loading from the patched copy.
        tmp_dir = tempfile.mkdtemp(prefix="keras_repair_")
        try:
            with zipfile.ZipFile(model_path, "r") as zin:
                zin.extractall(tmp_dir)

            config_path = os.path.join(tmp_dir, "config.json")
            with open(config_path, "r", encoding="utf-8") as f:
                config = json.load(f)
            _strip_unsupported_keys(config)
            with open(config_path, "w", encoding="utf-8") as f:
                json.dump(config, f)

            patched_path = os.path.join(tmp_dir, "_patched_model.keras")
            with zipfile.ZipFile(patched_path, "w", zipfile.ZIP_DEFLATED) as zout:
                for root, _, files in os.walk(tmp_dir):
                    for name in files:
                        full_path = os.path.join(root, name)
                        if full_path == patched_path:
                            continue
                        arcname = os.path.relpath(full_path, tmp_dir)
                        zout.write(full_path, arcname)

            return load_model(patched_path, compile=False)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


# =========================================================
# LOAD MODEL & TOKENIZER (cached resources)
# =========================================================
@st.cache_resource(show_spinner=False)
def load_artifacts():
    """Load the trained Keras model and the fitted tokenizer."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: '{MODEL_PATH.name}'. "
            "Place it in the same folder as app.py."
        )
    if not TOKENIZER_PATH.exists():
        raise FileNotFoundError(
            f"Tokenizer file not found: '{TOKENIZER_PATH.name}'. "
            "Place it in the same folder as app.py."
        )

    model = _load_model_with_repair(MODEL_PATH)

    with open(TOKENIZER_PATH, "rb") as f:
        tokenizer = pickle.load(f)

    # Recover the max sequence length the model was trained on directly
    # from the model's own input shape -> no hardcoding needed.
    maxlen = model.input_shape[1]
    if maxlen is None:
        # Fallback: infer from the Embedding layer if input shape is dynamic
        maxlen = model.layers[0].input_shape[0][1]

    return model, tokenizer, maxlen


# =========================================================
# PREPROCESSING (identical pipeline to training notebook)
# =========================================================
_STOPWORDS = None
_LEMMATIZER = None


def _get_stopwords():
    global _STOPWORDS
    if _STOPWORDS is None:
        _STOPWORDS = set(stopwords.words("english"))
    return _STOPWORDS


def _get_lemmatizer():
    global _LEMMATIZER
    if _LEMMATIZER is None:
        _LEMMATIZER = WordNetLemmatizer()
    return _LEMMATIZER


def clean_text(text: str) -> str:
    """Step 1: lowercase, remove punctuation/numbers/extra spaces, remove stopwords."""
    text = text.lower()
    text = re.sub(f"[{re.escape(string.punctuation)}]", "", text)
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"\s+", " ", text).strip()

    sw = _get_stopwords()
    words = text.split()
    words = [w for w in words if w not in sw]
    return " ".join(words)


def _get_wordnet_pos(tag: str):
    if tag.startswith("J"):
        return wordnet.ADJ
    elif tag.startswith("V"):
        return wordnet.VERB
    elif tag.startswith("N"):
        return wordnet.NOUN
    elif tag.startswith("R"):
        return wordnet.ADV
    else:
        return wordnet.NOUN


def lemmatize_text_pos(text: str) -> str:
    """Step 2: POS-aware lemmatization, matching training exactly."""
    lemmatizer = _get_lemmatizer()
    words = word_tokenize(text)
    pos_tags = nltk.pos_tag(words)
    lemmatized = [
        lemmatizer.lemmatize(word, _get_wordnet_pos(pos)) for word, pos in pos_tags
    ]
    return " ".join(lemmatized)


def preprocess_text(raw_text: str) -> str:
    """Full preprocessing pipeline: clean_text -> lemmatize_text_pos."""
    cleaned = clean_text(raw_text)
    lemmatized = lemmatize_text_pos(cleaned)
    return lemmatized


# =========================================================
# PREDICTION
# =========================================================
def predict_complaint(raw_text: str, model, tokenizer, maxlen: int):
    """Runs the full pipeline and returns (predicted_label, confidence, probs_dict)."""
    processed = preprocess_text(raw_text)

    sequence = tokenizer.texts_to_sequences([processed])
    padded = pad_sequences(sequence, maxlen=maxlen, padding="pre", truncating="pre")

    probs = model.predict(padded, verbose=0)[0]

    pred_idx = int(np.argmax(probs))
    pred_label = CLASS_NAMES[pred_idx]
    confidence = float(probs[pred_idx])
    probs_dict = {CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))}

    return pred_label, confidence, probs_dict, processed


# =========================================================
# STREAMLIT PAGE CONFIG
# =========================================================
st.set_page_config(
    page_title="Consumer Complaint Classifier",
    page_icon="📮",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
    .main-title {
        font-size: 2.4rem;
        font-weight: 800;
        margin-bottom: 0;
    }
    .subtitle {
        font-size: 1.05rem;
        color: #6c757d;
        margin-top: 0.2rem;
        margin-bottom: 1.5rem;
    }
    .example-card {
        border-radius: 10px;
        padding: 0.6rem 0.9rem;
        border: 1px solid #e9ecef;
        margin-bottom: 0.5rem;
    }
    .result-box {
        border-radius: 14px;
        padding: 1.4rem 1.6rem;
        border: 2px solid;
        margin-top: 0.5rem;
    }
    .result-label {
        font-size: 1.6rem;
        font-weight: 800;
        margin-bottom: 0.2rem;
    }
    .result-confidence {
        font-size: 1.0rem;
        opacity: 0.85;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.4rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# =========================================================
# INIT (nltk + model) with error handling
# =========================================================
with st.spinner("🔧 Preparing NLP resources..."):
    setup_nltk()

try:
    model, tokenizer, MAXLEN = load_artifacts()
    ARTIFACTS_READY = True
except Exception as e:
    ARTIFACTS_READY = False
    LOAD_ERROR = str(e)


# =========================================================
# SESSION STATE
# =========================================================
if "complaint_text" not in st.session_state:
    st.session_state.complaint_text = ""


def set_example(text: str):
    st.session_state.complaint_text = text


def clear_text():
    st.session_state.complaint_text = ""


# =========================================================
# HEADER
# =========================================================
st.markdown('<p class="main-title">📮 Consumer Complaint Classifier</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">AI-powered classification of consumer complaints into '
    "5 financial categories using a GRU deep learning model 🧠</p>",
    unsafe_allow_html=True,
)

if not ARTIFACTS_READY:
    st.error(
        f"⚠️ Could not load model/tokenizer files.\n\n**Details:** {LOAD_ERROR}\n\n"
        "Make sure `model_gru.keras` and `tokenizer.pkl` are in the same folder as `app.py`."
    )
    st.stop()

st.divider()


# =========================================================
# LAYOUT: INPUT (left) | EXAMPLES (right)
# =========================================================
col_input, col_examples = st.columns([2, 1], gap="large")

with col_input:
    st.subheader("✍️ Enter a Complaint")
    st.text_area(
        "Complaint text",
        key="complaint_text",
        height=220,
        placeholder="Type or paste a consumer complaint here... e.g. 'My credit card "
        "was charged twice for a purchase I never made...'",
        label_visibility="collapsed",
    )

    btn_col1, btn_col2 = st.columns([1, 1])
    with btn_col1:
        predict_clicked = st.button("🔮 Predict Category", type="primary", use_container_width=True)
    with btn_col2:
        st.button("🧹 Clear Text", on_click=clear_text, use_container_width=True)

with col_examples:
    st.subheader("💡 Try an Example")
    st.caption("Click a category to auto-fill a sample complaint")
    for cls in CLASS_NAMES:
        meta = CLASS_META[cls]
        with st.container(border=True):
            st.markdown(f"**{meta['emoji']} {meta['label']}**")
            st.button(
                "Use this example",
                key=f"example_{cls}",
                on_click=set_example,
                args=(EXAMPLE_COMPLAINTS[cls],),
                use_container_width=True,
            )

st.divider()

# =========================================================
# PREDICTION OUTPUT
# =========================================================
st.subheader("🎯 Prediction Result")

if predict_clicked:
    text_to_predict = st.session_state.complaint_text.strip()

    if not text_to_predict:
        st.warning("⚠️ Please enter a complaint or click an example before predicting.", icon="⚠️")
    else:
        with st.spinner("🤖 Analyzing complaint and predicting category..."):
            pred_label, confidence, probs_dict, processed_text = predict_complaint(
                text_to_predict, model, tokenizer, MAXLEN
            )

        meta = CLASS_META[pred_label]
        st.success("✅ Prediction complete!", icon="✅")

        result_col, chart_col = st.columns([1, 1.4], gap="large")

        with result_col:
            st.markdown(
                f"""
                <div class="result-box" style="border-color:{meta['color']};
                     background-color:{meta['color']}15;">
                    <div class="result-label" style="color:{meta['color']};">
                        {meta['emoji']} {meta['label']}
                    </div>
                    <div class="result-confidence">Confidence: <b>{confidence:.1%}</b></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.metric("Confidence Score", f"{confidence:.1%}")

            with st.expander("🔍 View preprocessed text sent to the model"):
                st.code(processed_text if processed_text else "(empty after preprocessing)")

        with chart_col:
            probs_df = pd.DataFrame(
                {
                    "Category": [CLASS_META[c]["label"] for c in CLASS_NAMES],
                    "Probability": [probs_dict[c] for c in CLASS_NAMES],
                }
            ).set_index("Category")
            st.bar_chart(probs_df, height=320)

            st.caption("Probability breakdown across all 5 categories")
            for c in CLASS_NAMES:
                m = CLASS_META[c]
                is_pred = c == pred_label
                prefix = "**➡️ " if is_pred else "&nbsp;&nbsp;&nbsp;"
                suffix = "**" if is_pred else ""
                st.markdown(
                    f"{prefix}{m['emoji']} {m['label']}: {probs_dict[c]:.1%}{suffix}",
                    unsafe_allow_html=True,
                )
else:
    st.info("👆 Enter a complaint above (or pick an example) and click **Predict Category**.", icon="ℹ️")


# =========================================================
# FOOTER
# =========================================================
st.divider()
st.caption(
    "Built with Streamlit · TensorFlow/Keras GRU model · "
    "Preprocessing: lowercase → remove punctuation/numbers → remove stopwords → POS-aware lemmatization"
)