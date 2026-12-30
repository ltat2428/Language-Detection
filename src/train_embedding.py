from collections import Counter
from pathlib import Path
import re
import pandas as pd


def resolve_project_root() -> Path:
    """Locate the repository root containing the dataset directory."""
    for candidate in [Path.cwd(), *Path.cwd().parents]:
        if (candidate / "dataset").is_dir():
            return candidate
    raise FileNotFoundError(
        "Could not locate the repository root containing the 'dataset' directory."
    )


PROJECT_ROOT = resolve_project_root()
TRAIN_PATH = PROJECT_ROOT / "dataset" / "processed" / "train.csv"

if not TRAIN_PATH.exists():
    raise FileNotFoundError(f"Training dataset not found at: {TRAIN_PATH}")

# Load only the training split to prevent data leakage from test sets
train_df = pd.read_csv(TRAIN_PATH, encoding="utf-8-sig")
train_df = train_df.dropna(subset=["text"]).copy()
train_df["text"] = train_df["text"].astype(str).str.strip()
train_df = train_df[train_df["text"] != ""].reset_index(drop=True)

print(f"Loaded {len(train_df):,} training samples from '{TRAIN_PATH}'.")
print(f"Available columns: {train_df.columns.tolist()}")

# Match Unicode letters/digits and preserve internal apostrophes or hyphens (e.g., j'aime, don't)
TOKEN_PATTERN = re.compile(r"[^\W_]+(?:['’-][^\W_]+)*", flags=re.UNICODE)


def tokenize_text(text: str) -> list[str]:
    """Split cleaned text into lowercase word tokens while preserving Unicode diacritics."""
    return TOKEN_PATTERN.findall(str(text).lower())


train_df["tokens"] = train_df["text"].apply(tokenize_text)
train_df = train_df[train_df["tokens"].map(len) > 0].reset_index(drop=True)

sentences = train_df["tokens"].tolist()

all_tokens = [token for sentence in sentences for token in sentence]
vocab_counts = Counter(all_tokens)

print(f"Total tokenized sentences: {len(sentences):,}")
print(f"Total tokens: {len(all_tokens):,}")
print(f"Vocabulary size (unique tokens): {len(vocab_counts):,}")

if "label" in train_df.columns:
    print("\nSample tokenized records by label:")
    for label, group in train_df.groupby("label"):
        sample = group.iloc[0]
        print(f"[{label}] text: {sample['text']}")
        print(f"[{label}] tokens: {sample['tokens']}")

import os
import time
from gensim.models import FastText

MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODEL_DIR / "custom_fasttext.model"

EMBEDDING_CONFIG = {
    "vector_size": 100,
    "window": 5,
    "min_count": 2,
    "min_n": 2,
    "max_n": 5,
    "sg": 1,
    "epochs": 10,
    "workers": max(1, (os.cpu_count() or 2) - 1),
    "seed": 42,
}

start_time = time.perf_counter()

model = FastText(
    sentences=sentences,
    **EMBEDDING_CONFIG,
)

elapsed_seconds = time.perf_counter() - start_time
model.save(str(MODEL_PATH))

print(f"FastText training completed in {elapsed_seconds:.2f}s.")
print(f"Trained vocabulary size: {len(model.wv):,}")
print(f"Saved embedding model to '{MODEL_PATH}'.")

from gensim.models import FastText

loaded_model = FastText.load(str(MODEL_PATH))

PROBE_WORDS = {
    "vietnamese_accented": ["học", "ngôn", "đẹp"],
    "vietnamese_no_accent": ["hoc", "ngon", "dep"],
    "vietnamese_teencode": ["ko", "mik", "dc"],
    "english": ["language", "learning", "good"],
    "french": ["bonjour", "langue", "très"],
    "spanish": ["hola", "idioma", "mañana"],
    "german": ["sprache", "schön", "lernen"],
}

LOG_PATH = MODEL_DIR / "embedding_similarity_log.txt"
log_lines = [
    f"Model path: {MODEL_PATH}",
    f"Vocabulary size: {len(loaded_model.wv):,}",
    f"Parameters: {EMBEDDING_CONFIG}",
    "",
]

for category, words in PROBE_WORDS.items():
    log_lines.append(f"[{category}]")
    for word in words:
        try:
            neighbors = loaded_model.wv.most_similar(word, topn=5)
            formatted = ", ".join(f"{tok} ({score:.4f})" for tok, score in neighbors)
            log_lines.append(f"  {word} -> {formatted}")
        except KeyError:
            log_lines.append(f"  {word} -> out-of-vocabulary (no matching n-grams)")
    log_lines.append("")

log_output = "\n".join(log_lines)
LOG_PATH.write_text(log_output, encoding="utf-8")

print(log_output)
print(f"Saved similarity evaluation log to '{LOG_PATH}'.")