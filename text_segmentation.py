
"""
Preprocess multilingual text and generate a balanced dataset.
"""

import pandas as pd
import random
import re
from pathlib import Path


LANGUAGES = ["en", "de", "es", "fr", "vi"]
LENGTH_TYPES = ["very_short", "short", "full"]
SAMPLES_PER_GROUP = 1000
RANDOM_STATE = 42

random.seed(RANDOM_STATE)

PROJECT_ROOT = Path(__file__).resolve().parent

data_files = list(
    PROJECT_ROOT.rglob("combined_dataset.csv")
)

if len(data_files) != 1:
    raise FileNotFoundError(
        "Expected exactly one combined_dataset.csv file."
    )

INPUT_PATH = data_files[0]
OUTPUT_DIR = INPUT_PATH.parent / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


VIETNAMESE_PATTERN = re.compile(
    r"[ăâđêôơưáàảãạấầẩẫậắằẳẵặ"
    r"éèẻẽẹếềểễệíìỉĩị"
    r"óòỏõọốồổỗộớờởỡợ"
    r"úùủũụứừửữựýỳỷỹỵ"
    r"ĂÂĐÊÔƠƯÁÀẢÃẠẤẦẨẪẬẮẰẲẴẶ"
    r"ÉÈẺẼẸẾỀỂỄỆÍÌỈĨỊ"
    r"ÓÒỎÕỌỐỒỔỖỘỚỜỞỠỢ"
    r"ÚÙỦŨỤỨỪỬỮỰÝỲỶỸỴ]"
)

PUNCTUATION = ".,!?;:\"'()[]„“”«»¿¡ "


def split_sentences(text):
    text = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", str(text))
    text = re.sub(r"\s+", " ", text).strip()

    return [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", text)
        if sentence.strip()
    ]


def is_title_case(text):
    words = re.findall(r"[^\W\d_]+", text, flags=re.UNICODE)

    return (
        len(words) >= 2
        and all(word[0].isupper() for word in words)
    )


def cut_sentence(sentence):
    words = sentence.split()
    count = len(words)
    segments = []

    for category, minimum, maximum in [
        ("very_short", 2, 3),
        ("short", 4, 6)
    ]:
        if count < minimum:
            continue

        size = random.randint(minimum, min(maximum, count))
        start = random.randint(0, count - size)

        segment = " ".join(words[start:start + size])
        segment = segment.strip(PUNCTUATION)

        if len(segment.split()) >= minimum:
            segments.append((segment, category))

    if count >= 7:
        segments.append((sentence.strip(), "full"))

    return segments


def load_dataset():
    if not INPUT_PATH.is_file():
        raise FileNotFoundError(
            f"Input dataset not found: {INPUT_PATH}"
        )

    data = pd.read_csv(INPUT_PATH, encoding="utf-8-sig")

    required = {"text", "label", "source"}

    if not required.issubset(data.columns):
        raise ValueError("Missing required input columns.")

    data = data.dropna(subset=list(required)).copy()
    data["text"] = data["text"].astype(str).str.strip()
    data["label"] = data["label"].astype(str).str.lower().str.strip()
    data["source"] = data["source"].astype(str).str.lower().str.strip()

    data = data[data["text"] != ""].reset_index(drop=True)

    if set(data["label"].unique()) != set(LANGUAGES):
        raise ValueError("Invalid language labels.")

    data["origin_id"] = data.index

    return data


def generate_segments(data):
    records = []

    for row in data.itertuples(index=False):
        for sentence in split_sentences(row.text):
            for segment, category in cut_sentence(sentence):

                if category != "full" and is_title_case(segment):
                    continue

                if (
                    row.label == "vi"
                    and not VIETNAMESE_PATTERN.search(segment)
                ):
                    continue

                records.append({
                    "text": segment,
                    "label": row.label,
                    "source": row.source,
                    "length_type": category,
                    "origin_id": row.origin_id
                })

    result = pd.DataFrame(records)

    if result.empty:
        raise ValueError("No valid text segments were generated.")

    return result


def balance_dataset(data):
    groups = []

    for language in LANGUAGES:
        for category in LENGTH_TYPES:
            group = data[
                (data["label"] == language)
                & (data["length_type"] == category)
            ].copy()

            if category == "very_short":
                preferred = group[group["source"] == "tatoeba"]
                other = group[group["source"] != "tatoeba"]

                if len(preferred) >= SAMPLES_PER_GROUP:
                    selected = preferred.sample(
                        n=SAMPLES_PER_GROUP,
                        random_state=RANDOM_STATE
                    )
                else:
                    needed = SAMPLES_PER_GROUP - len(preferred)

                    if len(other) < needed:
                        raise ValueError(
                            f"Insufficient samples: {language}, {category}"
                        )

                    selected = pd.concat([
                        preferred,
                        other.sample(
                            n=needed,
                            random_state=RANDOM_STATE
                        )
                    ])
            else:
                if len(group) < SAMPLES_PER_GROUP:
                    raise ValueError(
                        f"Insufficient samples: {language}, {category}"
                    )

                selected = group.sample(
                    n=SAMPLES_PER_GROUP,
                    random_state=RANDOM_STATE
                )

            groups.append(selected)

    return (
        pd.concat(groups)
        .sample(frac=1, random_state=RANDOM_STATE)
        .reset_index(drop=True)
    )


def main():
    data = load_dataset()
    segmented = generate_segments(data)

    initial_count = len(segmented)

    # Retain Tatoeba records when duplicate short segments occur.
    segmented["_source_priority"] = (
        segmented["source"] != "tatoeba"
    ).astype(int)

    segmented = (
        segmented.sort_values("_source_priority")
        .drop_duplicates(
            subset=["text", "label", "length_type"]
        )
        .drop(columns="_source_priority")
        .reset_index(drop=True)
    )

    print(f"Generated segments: {initial_count}")
    print(f"Unique segments: {len(segmented)}")
    print(f"Removed duplicates: {initial_count - len(segmented)}")

    segmented_path = OUTPUT_DIR / "segmented_dataset.csv"
    segmented.to_csv(
        segmented_path,
        index=False,
        encoding="utf-8-sig"
    )

    balanced = balance_dataset(segmented)

    check = (
        balanced.groupby(["label", "length_type"])
        .size()
        .unstack(fill_value=0)
        .reindex(
            index=LANGUAGES,
            columns=LENGTH_TYPES,
            fill_value=0
        )
    )

    print("\nBalanced dataset distribution:")
    print(check)
    print(f"\nTotal samples: {len(balanced)}")
    print(f"Unique original records: {balanced['origin_id'].nunique()}")

    balanced_path = OUTPUT_DIR / "balanced_dataset.csv"
    balanced.to_csv(
        balanced_path,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"\nSegmented dataset saved: {segmented_path}")
    print(f"Balanced dataset saved: {balanced_path}")


if __name__ == "__main__":
    main()
