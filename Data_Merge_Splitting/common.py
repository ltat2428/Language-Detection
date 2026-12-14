"""CSV contract, shared cleaning and audit tables."""

import csv
import html
import re
import unicodedata
from collections import Counter, defaultdict

import emoji
import pandas as pd
from bs4 import BeautifulSoup

INPUT_COLUMNS = (
    "sample_id",
    "text",
    "label",
    "source",
    "data_type",
    "noise_type",
    "length_type",
    "origin_id",
    "source_id",
    "group_id",
)
LABELS = ("vi", "en", "de", "fr", "es")
MERGED = "full_dataset_cleaned.csv"
DUPLICATES = "duplicate_review.csv"
BALANCE = "dataset_balance.csv"
DUPLICATE_COLUMNS = (
    "text_key",
    "sample_count",
    "labels",
    "label_conflict",
    "group_count",
    "group_ids",
    "sample_ids",
)
BALANCE_COLUMNS = (
    "label",
    "sample_count",
    "share_pct",
    "monolingual_count",
    "vi_noisy_count",
    "vi_noisy_share_within_label_pct",
)


def text_key(text):
    normalized = unicodedata.normalize("NFC", text)
    return unicodedata.normalize("NFC", " ".join(normalized.split()).casefold())


def read_csv(path, columns):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if tuple(reader.fieldnames or ()) != columns:
            raise ValueError(f"Unexpected header: {path}")
        rows = list(reader)
    if any(None in row or None in row.values() for row in rows):
        raise ValueError(f"Incorrect field count: {path}")
    return rows


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        writer.writerows(rows)


def audit(rows):
    by_key = defaultdict(list)
    by_label_and_type = Counter()
    for row in rows:
        key = row["text_key"]
        if not key or not row["group_id"]:
            raise ValueError(f"Text or group ID is missing for {row['sample_id']}")
        by_key[key].append(row)
        by_label_and_type[row["label"], row["data_type"]] += 1

    duplicate_rows = []
    for key, members in sorted(by_key.items()):
        if len(members) == 1:
            continue
        labels = sorted({row["label"] for row in members})
        groups = sorted({row["group_id"] for row in members})
        duplicate_rows.append(
            {
                "text_key": key,
                "sample_count": str(len(members)),
                "labels": "|".join(labels),
                "label_conflict": "yes" if len(labels) > 1 else "no",
                "group_count": str(len(groups)),
                "group_ids": "|".join(groups),
                "sample_ids": "|".join(row["sample_id"] for row in members),
            }
        )

    balance = []
    for label in LABELS:
        mono = by_label_and_type[label, "monolingual"]
        noisy = by_label_and_type[label, "vi_noisy"]
        total = mono + noisy
        balance.append(
            {
                "label": label,
                "sample_count": str(total),
                "share_pct": f"{100 * total / len(rows):.2f}",
                "monolingual_count": str(mono),
                "vi_noisy_count": str(noisy),
                "vi_noisy_share_within_label_pct": f"{100 * noisy / total:.2f}",
            }
        )
    assert sum(int(row["sample_count"]) for row in balance) == len(rows)
    return duplicate_rows, balance


URL_PATTERN = re.compile(r"(?i)\b(?:https?://|www\.)[^\s<>\"']+")
WHITESPACE_PATTERN = re.compile(r"\s+")
TRAILING_URL_PUNCTUATION = ".,!?;:)]}"


def remove_url(text: str) -> str:
    """Remove URLs but keep punctuation immediately after a URL."""

    def replace_url(match):
        url = match.group(0)
        trailing = ""
        while url and url[-1] in TRAILING_URL_PUNCTUATION:
            trailing = url[-1] + trailing
            url = url[:-1]
        return " " + trailing

    return URL_PATTERN.sub(replace_url, text)


def clean_text(text) -> str:
    """Clean one text sample without deleting language-identifying features."""
    if text is None or pd.isna(text):
        return ""

    # Existing group style: convert to string before text operations.
    text = str(text)

    # Added: decode HTML entities and remove HTML tags, retaining visible text.
    text = html.unescape(text)
    text = BeautifulSoup(text, "html.parser").get_text(separator=" ")

    # Added: remove web links.
    text = remove_url(text)

    # Added: remove emoji. Install with: pip install emoji
    text = emoji.replace_emoji(text, replace=" ")

    # Remove invisible variation selectors often left behind by emoji sequences.
    text = re.sub(r"[\uFE00-\uFE0F\U000E0100-\U000E01EF]", "", text)

    # Keep Unicode letters (L), combining marks (M), numbers (N),
    # punctuation (P), and whitespace. Remove other symbols/control chars.
    # This preserves Vietnamese/French/Spanish/German characters and punctuation.
    kept_chars = []
    for char in text:
        category = unicodedata.category(char)[0]
        if category in {"L", "M", "N", "P"}:
            kept_chars.append(char)
        elif char.isspace():
            kept_chars.append(" ")

    text = "".join(kept_chars)

    # Existing group style: lowercase + collapse whitespace + strip.
    text = text.lower()
    text = WHITESPACE_PATTERN.sub(" ", text).strip()

    return text
