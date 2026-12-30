"""Generate synthetic and real-world noisy Vietnamese text samples
(no_accent, Telex typos, and social-media teencode/abbreviations).
"""

from difflib import SequenceMatcher
import random
import re
from pathlib import Path
import pandas as pd
from unidecode import unidecode

RANDOM_SEED = 42
random.seed(RANDOM_SEED)

# ==============================================================================
# Configuration
# ==============================================================================
ROOT_DIR = Path(__file__).resolve().parent.parent

CANDIDATE_MONO_PATHS = [
    ROOT_DIR / "dataset/processed/monolingual_multilength_with_origin.csv",
    ROOT_DIR / "dataset/monolingual_multilength_with_origin.csv",
]
CANDIDATE_VILEXNORM_PATHS = [
    ROOT_DIR / "dataset/prepared/vilexnorm.csv",
]

N_NO_ACCENT_SAMPLES = 900
N_TYPO_SAMPLES = 600
N_TEENCODE_SAMPLES = 600

TYPO_WORD_PROB = 0.30
TELEX_KEYSTROKE_PROB = 0.70
MIN_TEENCODE_WORDS = 3

# Character-level mapping from Vietnamese diacritics to raw Telex keystrokes
TELEX_MAP = {
    "đ": "dd", "Đ": "Dd",
    "ê": "ee", "Ê": "Ee", "ô": "oo", "Ô": "Oo", "â": "aa", "Â": "Aa",
    "ă": "aw", "Ă": "Aw", "ơ": "ow", "Ơ": "Ow", "ư": "uw", "Ư": "Uw",
    "á": "as", "à": "af", "ả": "ar", "ã": "ax", "ạ": "aj",
    "é": "es", "è": "ef", "ẻ": "er", "ẽ": "ex", "ẹ": "ej",
    "í": "is", "ì": "if", "ỉ": "ir", "ĩ": "ix", "ị": "ij",
    "ó": "os", "ò": "of", "ỏ": "or", "õ": "ox", "ọ": "oj",
    "ú": "us", "ù": "uf", "ủ": "ur", "ũ": "ux", "ụ": "uj",
    "ý": "ys", "ỳ": "yf", "ỷ": "yr", "ỹ": "yx", "ỵ": "yj",
    "ấ": "aas", "ầ": "aaf", "ẩ": "aar", "ẫ": "aax", "ậ": "aaj",
    "ắ": "aws", "ằ": "awf", "ẳ": "awr", "ẵ": "awx", "ặ": "awj",
    "ế": "ees", "ề": "eef", "ể": "eer", "ễ": "eex", "ệ": "eej",
    "ố": "oos", "ồ": "oof", "ổ": "oor", "ỗ": "oox", "ộ": "ooj",
    "ớ": "ows", "ờ": "owf", "ở": "owr", "ỡ": "owx", "ợ": "owj",
    "ứ": "uws", "ừ": "uwf", "ử": "uwr", "ữ": "uwx", "ự": "uwj",
}


def resolve_input_path(candidate_paths: list[Path], file_desc: str) -> Path:
    """Resolve the first existing path from a list of candidate locations."""
    input_path = next((p for p in candidate_paths if p.exists()), None)
    if input_path is None:
        searched = ", ".join(str(p) for p in candidate_paths)
        raise FileNotFoundError(f"Could not locate {file_desc}. Searched: {searched}")
    return input_path


def load_vietnamese_corpus(candidate_paths: list[Path]) -> pd.DataFrame:
    """Load accented Vietnamese records with origin tracking from the segmented corpus."""
    input_path = resolve_input_path(candidate_paths, "monolingual corpus")
    df = pd.read_csv(input_path, dtype={"origin_id": str})
    vi_df = df[df["label"] == "vi"].dropna(subset=["text"]).copy()
    vi_df = vi_df[
        vi_df["text"].astype(str).apply(lambda s: s != unidecode(s))
    ].copy()
    print(f"Loaded {len(vi_df)} accented Vietnamese samples from '{input_path}'.")
    return vi_df


def generate_no_accent_samples(vi_df: pd.DataFrame, n_samples: int) -> pd.DataFrame:
    """Strip Vietnamese diacritics using unidecode to simulate accentless text."""
    actual_n = min(n_samples, len(vi_df))
    no_accent_df = vi_df.sample(n=actual_n, random_state=RANDOM_SEED).copy()
    no_accent_df["text"] = no_accent_df["text"].astype(str).apply(unidecode)
    no_accent_df["label"] = "vi_nonstandard"
    no_accent_df["noise_type"] = "no_accent"
    return no_accent_df


def simulate_telex_typo(
    text: str,
    word_prob: float = TYPO_WORD_PROB,
    telex_prob: float = TELEX_KEYSTROKE_PROB,
) -> str:
    """Inject Telex input-method typos or dropped diacritics into a subset of accented words."""
    words = str(text).split()
    corrupted_words = []
    modified = False

    for word in words:
        has_diacritics = word != unidecode(word)
        if has_diacritics and random.random() < word_prob:
            if random.random() < telex_prob:
                corrupted = "".join(TELEX_MAP.get(ch, ch) for ch in word)
            else:
                corrupted = unidecode(word)
            corrupted_words.append(corrupted)
            modified = True
        else:
            corrupted_words.append(word)

    # Guarantee at least one corrupted word if the input contains Vietnamese diacritics
    if not modified:
        accented_indices = [i for i, w in enumerate(words) if w != unidecode(w)]
        if accented_indices:
            idx = random.choice(accented_indices)
            corrupted_words[idx] = "".join(TELEX_MAP.get(ch, ch) for ch in words[idx])

    return " ".join(corrupted_words)


def generate_typo_samples(
    vi_df: pd.DataFrame,
    exclude_indices: pd.Index,
    n_samples: int,
) -> pd.DataFrame:
    """Sample disjoint Vietnamese sentences and apply synthetic Telex typing errors."""
    remaining_df = vi_df.drop(exclude_indices)
    source_df = remaining_df if len(remaining_df) >= n_samples else vi_df
    actual_n = min(n_samples, len(source_df))
    typo_df = source_df.sample(n=actual_n, random_state=RANDOM_SEED).copy()
    original_texts = typo_df["text"].astype(str).copy()
    typo_df["text"] = original_texts.apply(simulate_telex_typo)
    typo_df = typo_df[typo_df["text"] != original_texts].copy()
    typo_df["label"] = "vi_nonstandard"
    typo_df["noise_type"] = "typo"
    return typo_df


def analyze_teencode_pair(
    original: str,
    normalized: str,
    min_words: int = MIN_TEENCODE_WORDS,
) -> tuple[bool, bool]:
    """Check for genuine lexical changes via word alignment and flag unaccented teencode."""
    orig_tokens = re.sub(r"[^\w\s]", "", str(original).lower()).split()
    norm_tokens = re.sub(r"[^\w\s]", "", str(normalized).lower()).split()

    if len(orig_tokens) < min_words:
        return False, False

    matcher = SequenceMatcher(None, orig_tokens, norm_tokens)
    changed_orig_tokens = []
    has_diff = False

    for tag, i1, i2, _, _ in matcher.get_opcodes():
        if tag != "equal":
            has_diff = True
            if tag in ("replace", "delete"):
                changed_orig_tokens.extend(orig_tokens[i1:i2])

    if not has_diff:
        return False, False

    has_unaccented = any(
        tok == unidecode(tok) and bool(re.search(r"[a-z0-9]", tok))
        for tok in changed_orig_tokens
    )
    return True, has_unaccented


def extract_teencode_samples(
    candidate_paths: list[Path],
    n_samples: int,
    min_words: int = MIN_TEENCODE_WORDS,
) -> pd.DataFrame:
    """Extract real-world teencode pairs using punctuation-free word alignment."""
    input_path = resolve_input_path(candidate_paths, "ViLexNorm dataset")
    raw_df = pd.read_csv(input_path).dropna(subset=["original", "normalized"]).copy()

    analysis = [
        analyze_teencode_pair(orig, norm, min_words=min_words)
        for orig, norm in zip(raw_df["original"], raw_df["normalized"])
    ]
    is_valid = [item[0] for item in analysis]
    has_unaccented = [item[1] for item in analysis]

    filtered_df = raw_df[is_valid].copy()
    filtered_df["has_unaccented_teencode"] = [
        flag for valid, flag in zip(is_valid, has_unaccented) if valid
    ]

    print(
        f"Loaded {len(raw_df)} ViLexNorm rows from '{input_path}'; "
        f"{len(filtered_df)} valid teencode candidates after word-level filtering."
    )

    actual_n = min(n_samples, len(filtered_df))
    sampled_df = filtered_df.sample(n=actual_n, random_state=RANDOM_SEED).copy()

    id_col = "Unnamed: 0" if "Unnamed: 0" in sampled_df.columns else None
    if id_col is not None:
        origin_ids = [f"vilexnorm_{val}" for val in sampled_df[id_col]]
    else:
        origin_ids = [f"vilexnorm_{idx}" for idx in sampled_df.index]

    return pd.DataFrame({
        "text": sampled_df["original"].astype(str).values,
        "label": "vi_nonstandard",
        "noise_type": "teencode",
        "origin_id": origin_ids,
        "has_unaccented_teencode": sampled_df["has_unaccented_teencode"].values,
    })


def main() -> None:
    vi_df = load_vietnamese_corpus(CANDIDATE_MONO_PATHS)

    no_accent_df = generate_no_accent_samples(vi_df, N_NO_ACCENT_SAMPLES)
    typo_df = generate_typo_samples(vi_df, no_accent_df.index, N_TYPO_SAMPLES)
    teencode_df = extract_teencode_samples(CANDIDATE_VILEXNORM_PATHS, N_TEENCODE_SAMPLES)

    base_cols = ["text", "label", "noise_type", "origin_id"]
    no_accent_df["has_unaccented_teencode"] = pd.NA
    typo_df["has_unaccented_teencode"] = pd.NA
    export_cols = base_cols + ["has_unaccented_teencode"]

    noisy_df = pd.concat(
        [
            no_accent_df[export_cols],
            typo_df[export_cols],
            teencode_df[export_cols],
        ],
        ignore_index=True,
    )

    # Normalize whitespace, drop empty strings, and deduplicate
    noisy_df["text"] = (
        noisy_df["text"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    )
    noisy_df = noisy_df[noisy_df["text"] != ""]
    noisy_df = noisy_df.drop_duplicates(
        subset=["text", "label", "noise_type"]
    ).reset_index(drop=True)

    print("\nNoise type distribution:")
    print(noisy_df["noise_type"].value_counts().to_string())

    print("\nSample preview:")
    for noise_type in noisy_df["noise_type"].unique():
        samples = noisy_df[noisy_df["noise_type"] == noise_type]["text"].head(3).tolist()
        print(f"  [{noise_type}] {samples}")

    # Export standardized 3-column dataset and origin-tracked dataset
    output_dir = ROOT_DIR / "dataset/processed"
    output_dir.mkdir(parents=True, exist_ok=True)

    noisy_path = output_dir / "noisy_vi.csv"
    noisy_origin_path = output_dir / "noisy_vi_with_origin.csv"

    # Export standardized 3-column dataset and 4-column origin-tracked dataset
    noisy_df[["text", "label", "noise_type"]].to_csv(
        noisy_path, index=False, encoding="utf-8-sig"
    )
    noisy_df.to_csv(
        noisy_origin_path, index=False, encoding="utf-8-sig"
    )
    print(f"\nExported {len(noisy_df)} rows to '{noisy_path}' and '{noisy_origin_path}'.")


if __name__ == "__main__":
    main()