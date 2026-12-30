"""Text cleaning module adapted from the group's existing preprocessing code.

Reuses the group's existing operations:
- str.strip() from data_loading.py / text_segmentation.py
- re.sub(r"\\s+", " ", ...).strip() from generate_noisy_data.py
- .str.lower() already used for ViLexNorm comparison in generate_noisy_data.py

Adds only the missing requested operations: URL, HTML and emoji/symbol removal,
while preserving Unicode letters/diacritics, punctuation, stop words and teencode.
"""

import html
import re
import unicodedata

import pandas as pd
from bs4 import BeautifulSoup

try:
    import emoji
except ImportError:  # clear message if the optional package was not installed
    emoji = None


URL_PATTERN = re.compile(r"(?i)\b(?:https?://|www\.)[^\s<>\"']+")
WHITESPACE_PATTERN = re.compile(r"\s+")
TRAILING_URL_PUNCTUATION = ".,!?;:)]}"

EMOTICON_PATTERN = re.compile(
    r"[:;=xX8][-~^']?[)(DPpOo/\\><*]+|"
    r"=+[)(]+|"
    r"[-^T_oO][._-][-^T_oO]"
)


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
    if emoji is not None:
        text = emoji.replace_emoji(text, replace=" ")

    # Remove invisible variation selectors often left behind by emoji sequences.
    text = re.sub(r"[\uFE00-\uFE0F\U000E0100-\U000E01EF]", "", text)

    # Keep Unicode letters (L), combining marks (M), numbers (N),
    # punctuation (P), and whitespace. Remove other symbols/control chars.
    # This preserves Vietnamese/French/Spanish/German characters and punctuation.
    text = EMOTICON_PATTERN.sub(" ", text)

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


def clean_dataframe(dataframe, text_column="text", deduplicate_by=None):
    """Apply clean_text, remove empty rows and duplicates; retain all other columns."""
    if text_column not in dataframe.columns:
        raise ValueError(f"Missing required column: {text_column}")

    result = dataframe.copy()
    result[text_column] = result[text_column].apply(clean_text)
    result = result[result[text_column] != ""].copy()

    if deduplicate_by is None:
        result = result.drop_duplicates()
    else:
        missing = [col for col in deduplicate_by if col not in result.columns]
        if missing:
            raise ValueError(f"Missing deduplication columns: {missing}")
        result = result.drop_duplicates(subset=deduplicate_by)

    return result.reset_index(drop=True)


def clean_csv(input_path, output_path, deduplicate_by):
    """Read CSV, clean text, remove empty/duplicate records and export UTF-8 CSV."""
    source = pd.read_csv(input_path, encoding="utf-8-sig")
    cleaned = clean_dataframe(source, deduplicate_by=deduplicate_by)
    cleaned.to_csv(output_path, index=False, encoding="utf-8-sig")

    stats = {
        "rows_before": len(source),
        "rows_after": len(cleaned),
        "rows_removed": len(source) - len(cleaned),
    }
    return cleaned, stats
