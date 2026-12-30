"""Extract and format VietMix (Vietnamese-English) samples for language detection."""

import json
import random
import re
import unicodedata
from pathlib import Path

import pandas as pd
from unidecode import unidecode
from wordfreq import zipf_frequency

random.seed(42)

ROOT_DIR = next(
    p
    for p in [Path.cwd(), *Path.cwd().parents, *Path(__file__).resolve().parents]
    if (p / "dataset").is_dir()
)
RAW_DIR = ROOT_DIR / "dataset" / "prepared" / "code_switching"
OUT_PATH = ROOT_DIR / "dataset" / "processed" / "codeswitching.csv"
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# ==============================================================================
# Text cleaning and length bucketing utilities
# ==============================================================================
NOISE_TOKENS = {"<punct>", "RT", "$newline$", "<EOS>"}
EDGE_PUNCT = re.compile(r"^[^\w]+|[^\w]+$")
CLITICS = ("n't", "'s", "'re", "'ve", "'ll", "'d", "'m")
EMOTICON = re.compile(r"(?<!\d):-?[3vVDP]+(?!\w)")


def is_mixed(tags):
    """Return True when the segment contains both Vietnamese and English tokens."""
    mix = {t[0] for t in tags}
    return "A" in mix and "B" in mix


def has_vowel(tok):
    """Return True if the normalized token contains at least one Latin vowel."""
    base = unicodedata.normalize("NFD", tok).lower()
    return any(c in "aeiouy" for c in base)


def is_noise(tok):
    """Return True if the token is a mention, hashtag, URL, or gibberish string."""
    if tok in NOISE_TOKENS:
        return True
    t = tok.strip()
    if t.startswith(("@", "#", "http", "www")):
        return True
    core = EDGE_PUNCT.sub("", t)
    # Punctuation-only token
    if not core or not any(c.isalnum() for c in core):
        return True
    # Single character repeated 5 or more times
    if re.search(r"(.)\1{4,}", core):
        return True
    # Long alphabetic string without vowels
    if core.isalpha() and len(core) >= 5 and not has_vowel(core):
        return True
    # Alphanumeric handle pattern (e.g., Affiliate66)
    if re.fullmatch(r"[A-Za-z]{5,}\d{2,}", core):
        return True
    return False


def clean_tokens(tokens, tags):
    """Remove noise tokens across the full sentence while keeping tags aligned."""
    out_t, out_g = [], []
    for tok, tag in zip(tokens, tags):
        if tag is None or is_noise(tok):
            continue
        core = EDGE_PUNCT.sub("", EMOTICON.sub("", tok.strip()))
        # Merge English clitic contractions (e.g., "do" + "n't") into the preceding token
        if out_t and core.lower() in CLITICS:
            out_t[-1] += core
            continue
        # Split tokens containing internal whitespace so each entry maps to one word
        for w in core.split():
            w = EDGE_PUNCT.sub("", w)
            if w and not is_noise(w):
                out_t.append(w)
                out_g.append(tag)
    return out_t, out_g


def bucket(n_words):
    """Assign length category based on word count after cleaning."""
    if n_words >= 7:
        return "full"
    if 4 <= n_words <= 6:
        return "short"
    if 2 <= n_words <= 3:
        return "very_short"
    return None


def build_samples(tokens, tags, require_mixed=True):
    """Extract up to 3 mixed-language segments per source sentence."""
    tokens, tags = clean_tokens(tokens, tags)
    n = len(tokens)
    out = []

    def sample(s, e, name):
        return (" ".join(tokens[s:e]), name)

    full_type = bucket(n)
    if full_type and (not require_mixed or is_mixed(tags)):
        out.append(sample(0, n, full_type))

    for lo, hi, name in [(2, 3, "very_short"), (4, 6, "short")]:
        cands = []
        for length in range(lo, hi + 1):
            if length >= n:
                continue
            for s in range(n - length + 1):
                if is_mixed(tags[s : s + length]):
                    cands.append(sample(s, s + length, name))
        if cands:
            out.append(random.choice(cands))
    return out


records = []


def add(samples, label, origin_id):
    """Append extracted segments with their label and source origin ID."""
    for text, ltype in samples:
        records.append(
            {
                "text": text,
                "label": label,
                "length_type": ltype,
                "origin_id": origin_id,
            }
        )


# ==============================================================================
# VietMix (Vietnamese - English) extraction
# ==============================================================================

EN_MIN_ZIPF = 2.0

# Common laughter/interjections shared by both languages
INTERJ = {
    "hehe",
    "hihi",
    "haha",
    "hahaha",
    "huhu",
    "hix",
    "kaka",
    "kkk",
    "hmm",
    "awww",
    "awwww",
    "huh",
    "ah",
    "oh",
    "hai",
    "hue",
}

# Words that are valid English but also common unaccented Vietnamese or teencode
AMBIGUOUS = {"an", "to", "do", "can", "me", "ban", "con", "tin", "mn", "ko", "wean"}


def is_real_english(w):
    """Return True if the token is a valid English word without Vietnamese diacritics."""
    if w != unidecode(w):
        return False
    if w in INTERJ or w in AMBIGUOUS or not w.replace("'", "").isalpha():
        return False
    return zipf_frequency(w, "en") >= EN_MIN_ZIPF


with open(RAW_DIR / "vietmix_test_set.jsonl", "r", encoding="utf-8") as f:
    for line_idx, line in enumerate(f, 1):
        if not line.strip():
            continue
        item = json.loads(line)
        vi_text = re.sub(r"\s+", " ", str(item.get("vi", "")).strip())
        en_text = str(item.get("en", "")).replace("’", "'")
        en_words = set()
        for raw in en_text.split():
            w = EDGE_PUNCT.sub("", raw.lower())
            if len(w) >= 2 and is_real_english(w):
                en_words.add(w)

        tokens = vi_text.split()
        tags = []
        for t in tokens:
            core = EDGE_PUNCT.sub("", EMOTICON.sub("", t).lower())
            core = unicodedata.normalize("NFC", core)
            if core in en_words:
                tags.append(("B", "en"))
            elif core in INTERJ or core == "wean" or not core.isalpha():
                tags.append(("O", "other"))
            elif core != unidecode(core):
                tags.append(("A", "vi"))
            else:
                tags.append(("O", "vi"))

        add(build_samples(tokens, tags), "vi_nonstandard", f"vietmix_{line_idx}")


# ==============================================================================
# Dataset validation and CSV export
# ==============================================================================
df_final = pd.DataFrame(records, columns=["text", "label", "length_type", "origin_id"])
df_final = df_final.dropna(subset=["text"])
df_final = df_final[df_final["text"].str.strip() != ""]
df_final = df_final.drop_duplicates(subset=["text", "length_type"]).reset_index(
    drop=True
)
df_final["n_words"] = df_final["text"].str.split().str.len()

MAX_WORDS = 100
before = len(df_final)
df_final = df_final[df_final["n_words"] <= MAX_WORDS].reset_index(drop=True)
print(f"Removed {before - len(df_final)} samples longer than {MAX_WORDS} words.")

RANGES = {"very_short": (2, 3), "short": (4, 6), "full": (7, MAX_WORDS)}
for ltype, (lo, hi) in RANGES.items():
    m = df_final["length_type"] == ltype
    bad = df_final[m & ~df_final["n_words"].between(lo, hi)]
    if len(bad):
        print(f"WARNING {ltype}: {len(bad)} samples out of length range")
        print(bad[["text", "n_words"]].head(10).to_string())
    assert bad.empty, f"Invalid word count range for: {ltype}"

print("--- VIETMIX DATASET SUMMARY (codeswitching.csv) ---")
print(df_final["length_type"].value_counts())
print("\n--- Word count statistics by length_type ---")
print(df_final.groupby("length_type")["n_words"].describe()[["count", "min", "max"]])

df_final.drop(columns="n_words").to_csv(OUT_PATH, index=False, encoding="utf-8-sig")
print(f"\nExported dataset to: {OUT_PATH}")