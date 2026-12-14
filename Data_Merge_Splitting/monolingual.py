"""Sampling, synthetic noise, origin recovery and grouping. Seed 42."""

import random
from collections import defaultdict

import pandas as pd
from common import clean_text, text_key
from sources import load_sources
from unidecode import unidecode

RANDOM_SEED = 42
N_NO_ACCENT_SAMPLES = 2200
N_TYPO_SAMPLES = 800
N_TEENCODE_SAMPLES = 1000

TYPO_WORD_PROB = 0.30
TELEX_KEYSTROKE_PROB = 0.70
MIN_TEENCODE_WORDS = 3

# Character-level mapping from Vietnamese diacritics to raw Telex keystrokes
TELEX_MAP = {
    "đ": "dd",
    "Đ": "Dd",
    "ê": "ee",
    "Ê": "Ee",
    "ô": "oo",
    "Ô": "Oo",
    "â": "aa",
    "Â": "Aa",
    "ă": "aw",
    "Ă": "Aw",
    "ơ": "ow",
    "Ơ": "Ow",
    "ư": "uw",
    "Ư": "Uw",
    "á": "as",
    "à": "af",
    "ả": "ar",
    "ã": "ax",
    "ạ": "aj",
    "é": "es",
    "è": "ef",
    "ẻ": "er",
    "ẽ": "ex",
    "ẹ": "ej",
    "í": "is",
    "ì": "if",
    "ỉ": "ir",
    "ĩ": "ix",
    "ị": "ij",
    "ó": "os",
    "ò": "of",
    "ỏ": "or",
    "õ": "ox",
    "ọ": "oj",
    "ú": "us",
    "ù": "uf",
    "ủ": "ur",
    "ũ": "ux",
    "ụ": "uj",
    "ý": "ys",
    "ỳ": "yf",
    "ỷ": "yr",
    "ỹ": "yx",
    "ỵ": "yj",
    "ấ": "aas",
    "ầ": "aaf",
    "ẩ": "aar",
    "ẫ": "aax",
    "ậ": "aaj",
    "ắ": "aws",
    "ằ": "awf",
    "ẳ": "awr",
    "ẵ": "awx",
    "ặ": "awj",
    "ế": "ees",
    "ề": "eef",
    "ể": "eer",
    "ễ": "eex",
    "ệ": "eej",
    "ố": "oos",
    "ồ": "oof",
    "ổ": "oor",
    "ỗ": "oox",
    "ộ": "ooj",
    "ớ": "ows",
    "ờ": "owf",
    "ở": "owr",
    "ỡ": "owx",
    "ợ": "owj",
    "ứ": "uws",
    "ừ": "uwf",
    "ử": "uwr",
    "ữ": "uwx",
    "ự": "uwj",
}


def generate_no_accent_samples(vi_df: pd.DataFrame, n_samples: int) -> pd.DataFrame:
    """Strip Vietnamese diacritics using unidecode to simulate accentless text."""
    actual_n = min(n_samples, len(vi_df))
    no_accent_df = vi_df.sample(n=actual_n, random_state=RANDOM_SEED).copy()
    no_accent_df["text"] = no_accent_df["text"].astype(str).apply(unidecode)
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
    typo_df["text"] = typo_df["text"].apply(simulate_telex_typo)
    typo_df["noise_type"] = "typo"
    return typo_df


def segment(sources):
    rng = random.Random(RANDOM_SEED)
    segments = []
    for i, (_, text, label, src) in enumerate(sources):
        words = text.split()
        for a, b, kind in [(2, 3, "very_short"), (4, 6, "short")]:
            if len(words) >= a:
                n = rng.randint(a, min(b, len(words)))
                start = rng.randint(0, len(words) - n)
                segments.append(
                    (" ".join(words[start : start + n]), label, src, kind, i)
                )
        if len(words) >= 7:
            segments.append((text, label, src, "full", i))
    df = pd.DataFrame(
        segments, columns=["text", "label", "source", "length_type", "origin_id"]
    )
    return (
        df.groupby(["label", "length_type"], group_keys=False)
        .sample(n=1000, random_state=RANDOM_SEED)
        .reset_index(drop=True)
    )


def noisy_samples(mono, base):
    vi = mono[mono.label == "vi"]
    accent = generate_no_accent_samples(vi, N_NO_ACCENT_SAMPLES)
    typo = generate_typo_samples(vi, accent.index, N_TYPO_SAMPLES)
    vn = pd.read_csv(
        base / "prepared/vilexnorm/train.csv", encoding="utf-8-sig"
    ).dropna(subset=["original", "normalized"])

    def norm(col):
        return (
            col.astype(str).str.replace(r"\s+", " ", regex=True).str.strip().str.lower()
        )

    subset = vn[
        (norm(vn.original) != norm(vn.normalized))
        & (vn.original.str.count(r"\w+") >= MIN_TEENCODE_WORDS)
    ]
    take = subset.sample(n=N_TEENCODE_SAMPLES, random_state=RANDOM_SEED)
    ids = take.get("source_row", take.get("Unnamed: 0", take.index))
    teen = pd.DataFrame(
        dict(
            text=take.original.to_list(),
            origin_id=[f"vilexnorm_{x}" for x in ids],
            noise_type="teencode",
        )
    )
    df = pd.concat(
        [a[["text", "origin_id", "noise_type"]] for a in (accent, typo, teen)],
        ignore_index=True,
    )
    df["text"] = df.text.str.replace(r"\s+", " ", regex=True).str.strip()
    df = df[df.text != ""].drop_duplicates(["text", "noise_type"]).copy()
    df["text"] = df.text.map(clean_text)
    return df[df.text != ""]


def monolingual(base, prepared):
    random.seed(RANDOM_SEED)
    sources = load_sources(base, prepared)
    mono = segment(sources)
    noise = noisy_samples(mono, base)
    mono["text"] = mono.text.map(clean_text)
    mono = mono[mono.text != ""].drop_duplicates()

    def source_id(origin):
        v = str(origin)
        if v.startswith("vilexnorm_"):
            return v.replace("vilexnorm_", "vilexnorm:", 1)
        return sources[int(v)][0]

    # Retain bridges across origins even when cleaning merges noisy variants.
    links = defaultdict(set)
    for r in noise.itertuples():
        links[r.text, r.noise_type].add("vi:" + source_id(r.origin_id))
    parents = {}

    def find(k):
        while k in parents:
            k = parents[k]
        return k

    for ids in links.values():
        roots = sorted(set(map(find, ids)))
        for g in roots[1:]:
            parents[g] = roots[0]
    rows = []
    for prefix, df in [
        ("mono", mono),
        ("vi-noisy", noise.drop_duplicates(["text", "noise_type"])),
    ]:
        for i, r in enumerate(df.itertuples(), 1):
            label = getattr(r, "label", "vi")
            sid = source_id(r.origin_id)
            rows.append(
                dict(
                    sample_id=f"{prefix}-{i:06d}",
                    text=r.text,
                    label=label,
                    source=getattr(r, "source", "noisy_vi.csv"),
                    data_type="monolingual" if prefix == "mono" else "vi_noisy",
                    noise_type=getattr(r, "noise_type", ""),
                    length_type=getattr(r, "length_type", ""),
                    origin_id=str(r.origin_id),
                    source_id=sid,
                    group_id=find(label + ":" + sid),
                    text_key=text_key(r.text),
                )
            )
    return rows
