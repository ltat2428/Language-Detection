"""Streamlit demo for six-class sentence-level language identification."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
import platform

import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader

from preprocess import clean_text
from train_bilstm import (
    LABEL_LIST,
    BiLSTMLanguageClassifier,
    FastTextVectorizer,
    LanguageDataset,
    collate_batch,
    tokenize_text,
)

if platform.system() == "Darwin":
    torch.backends.mkldnn.enabled = False

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"
BATCH_SIZE = 64

LABEL_DESCRIPTIONS = {
    "vi": "Standard Vietnamese",
    "en": "Standard English",
    "fr": "Standard French",
    "es": "Standard Spanish",
    "de": "Standard German",
    "vi_nonstandard": "Non-standard and code-mixed Vietnamese",
}
EMPTY_MESSAGE = "The text contains no valid content for language identification after preprocessing."

PRESETS = {
    "Very short": "cảm ơn bạn",
    "Teencode": "hnay mk ko đi hc dc r",
    "No accent": "toi dang hoc xu ly ngon ngu tu nhien",
    "Typo": "hoom nay trowfi ddepj quas",
    "Vi-En mixed": "mai mình có deadline nên phải chạy task gấp",
    "English": "Where is the nearest train station?",
    "French": "Je voudrais un café, s'il vous plaît.",
    "Spanish": "¿Dónde está la biblioteca?",
    "German": "Ich habe heute keine Zeit.",
}


@st.cache_resource(show_spinner="Loading models...")
def load_models():
    """Load the FastText vectorizer and the Bi-LSTM checkpoint once per server process."""
    checkpoint = torch.load(MODEL_DIR / "bilstm_best.pt", map_location="cpu")
    config = checkpoint["config"]
    model = BiLSTMLanguageClassifier(
        input_dim=config["input_dim"],
        hidden_dim=config["hidden_dim"],
        num_layers=config["num_layers"],
        num_classes=config["num_classes"],
        dropout=config["dropout"],
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    id2label = {int(k): v for k, v in checkpoint["id2label"].items()}
    labels = [id2label[i] for i in range(len(id2label))]
    vectorizer = FastTextVectorizer(MODEL_DIR / "custom_fasttext.model")
    return vectorizer, model, labels, config["max_len"]


def predict_probabilities(cleaned_texts):
    """Return a DataFrame of softmax probabilities, one row per cleaned text."""
    vectorizer, model, labels, max_len = load_models()
    dataset = LanguageDataset(cleaned_texts, [0] * len(cleaned_texts), vectorizer, max_len)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, collate_fn=collate_batch)
    rows = []
    with torch.no_grad():
        for inputs, lengths, _ in loader:
            rows.extend(torch.softmax(model(inputs, lengths), dim=1).tolist())
    return pd.DataFrame(rows, columns=labels)


@st.cache_data(show_spinner="Running predictions...")
def predict_batch(texts):
    """Clean and classify a list of texts; rows without valid content stay unlabelled."""
    result = pd.DataFrame({"text": texts, "cleaned_text": [clean_text(t) for t in texts]})
    result["predicted_label"] = ""
    result["confidence"] = float("nan")
    valid = result["cleaned_text"] != ""
    if valid.any():
        probs = predict_probabilities(result.loc[valid, "cleaned_text"].tolist())
        result.loc[valid, "predicted_label"] = probs.idxmax(axis=1).to_numpy()
        result.loc[valid, "confidence"] = (probs.max(axis=1) * 100).to_numpy()
    return result


def render_single_tab():
    """Render single-sentence prediction with preset examples."""
    columns = st.columns(5)
    for index, (name, sample) in enumerate(PRESETS.items()):
        columns[index % 5].button(
            name,
            on_click=st.session_state.update,
            kwargs={"input_text": sample},
        )
    max_len = load_models()[3]
    st.caption(
        "The model is designed for sentence- or phrase-level input "
        f"and considers only the first {max_len} tokens."
    )
    text = st.text_area("Input text", key="input_text", height=120)
    # The text area reruns the script on blur, which keeps the counter current.
    cleaned = clean_text(text)
    tokens = tokenize_text(cleaned) if cleaned else []
    st.caption(f"{len(tokens)} / {max_len} tokens")

    clicked = st.button("Identify language", type="primary")
    # A preset fills the input, so its prediction is shown without a second click.
    if not (clicked or text in PRESETS.values()):
        return

    if not cleaned:
        st.warning(EMPTY_MESSAGE)
        return

    probs = predict_probabilities([cleaned]).iloc[0].sort_values(ascending=False)
    label = probs.index[0]
    if len(tokens) > max_len:
        st.warning(
            f"The input has {len(tokens)} tokens. "
            f"Only the first {max_len} tokens are used by the model."
        )
    left, right = st.columns([2, 1])
    left.metric("Predicted label", label)
    left.caption(LABEL_DESCRIPTIONS[label])
    right.metric("Confidence", f"{probs.iloc[0]:.2%}")

    table = pd.DataFrame(
        {
            "Label": probs.index,
            "Description": [LABEL_DESCRIPTIONS[name] for name in probs.index],
            "Probability (%)": probs.to_numpy() * 100,
        }
    )
    st.dataframe(
        table,
        hide_index=True,
        column_config={
            "Probability (%)": st.column_config.ProgressColumn(
                min_value=0, max_value=100, format="%.2f"
            )
        },
    )
    st.subheader("Preprocessing")
    st.text("Cleaned text")
    st.code(cleaned, language=None)
    st.text(f"Tokens ({len(tokens)})")
    st.code(str(tokens), language=None)


def read_upload(upload):
    """Parse an uploaded CSV or line-based TXT file into a DataFrame of strings."""
    if upload.name.lower().endswith(".txt"):
        lines = upload.getvalue().decode("utf-8-sig").splitlines()
        return pd.DataFrame({"text": [line for line in lines if line.strip()]})
    upload.seek(0)
    return pd.read_csv(upload, encoding="utf-8-sig", dtype=str, keep_default_na=False)


def render_metrics(result):
    """Show evaluation metrics, the confusion matrix and misclassified samples."""
    scored = result[(result["true_label"] != "") & (result["predicted_label"] != "")]
    unknown = sorted(set(scored["true_label"]) - set(LABEL_LIST))
    if unknown:
        st.warning(f"Unsupported values in the label column: {unknown[:10]}")
        return
    if scored.empty:
        st.warning("No labelled rows are available for evaluation.")
        return

    y_true, y_pred = scored["true_label"], scored["predicted_label"]
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    values = {
        "Accuracy": f"{accuracy_score(y_true, y_pred):.2%}",
        "Macro Precision": f"{precision:.4f}",
        "Macro Recall": f"{recall:.4f}",
        "Macro F1": f"{f1:.4f}",
    }
    for column, (name, value) in zip(st.columns(4), values.items()):
        column.metric(name, value)
    st.caption(f"Evaluated rows: {len(scored)} of {len(result)}")

    figure, axis = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(
        confusion_matrix(y_true, y_pred, labels=LABEL_LIST),
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=LABEL_LIST,
        yticklabels=LABEL_LIST,
        ax=axis,
    )
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("True label")
    figure.tight_layout()
    st.pyplot(figure)
    plt.close(figure)

    errors = scored[y_true != y_pred]
    st.subheader(f"Misclassified samples ({len(errors)})")
    selected = st.multiselect("Filter by true label", LABEL_LIST)
    if selected:
        errors = errors[errors["true_label"].isin(selected)]
    st.dataframe(
        errors[["text", "true_label", "predicted_label", "confidence"]],
        hide_index=True,
    )


def render_batch_tab():
    """Render file upload, batch prediction and optional evaluation."""
    upload = st.file_uploader("Test set (.csv, or .txt with one sentence per line)", type=["csv", "txt"])
    if upload is None:
        return
    try:
        data = read_upload(upload)
    except (UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError):
        st.warning("The file could not be read. Upload a valid UTF-8 CSV or TXT file.")
        return
    if data.empty:
        st.warning("The uploaded file contains no data rows.")
        return

    columns = list(data.columns)
    text_column = st.selectbox(
        "Text column", columns, index=columns.index("text") if "text" in columns else None
    )
    if text_column is None:
        st.warning("Column 'text' was not found. Select the column that contains the sentences.")
        return
    options = ["(none)"] + columns
    label_column = st.selectbox(
        "Label column (optional)", options, index=options.index("label") if "label" in options else 0
    )

    result = predict_batch(data[text_column].tolist())
    if label_column != "(none)":
        result["true_label"] = data[label_column].str.strip().to_numpy()

    skipped = int((result["predicted_label"] == "").sum())
    if skipped:
        st.warning(f"{skipped} row(s): {EMPTY_MESSAGE}")
    st.download_button(
        "Download predictions (.csv)",
        result.to_csv(index=False).encode("utf-8-sig"),
        file_name="predictions.csv",
        mime="text/csv",
    )
    if label_column == "(none)":
        st.dataframe(result, hide_index=True)
    else:
        render_metrics(result)


def main():
    """Configure the page and render both tabs."""
    st.set_page_config(page_title="Language Identification", layout="centered")
    st.title("Language Identification")
    st.caption("Text cleaning, custom FastText embeddings and a Bi-LSTM classifier over six labels")
    try:
        load_models()
    except FileNotFoundError as error:
        st.error(f"Model file not found: {error.filename}")
        st.stop()
    single_tab, batch_tab = st.tabs(["Single text", "Batch evaluation"])
    with single_tab:
        render_single_tab()
    with batch_tab:
        render_batch_tab()


main()
