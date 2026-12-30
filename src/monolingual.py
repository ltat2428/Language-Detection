"""Match cleaned rows to all candidate origins without changing model inputs."""

import json
from collections import defaultdict
from pathlib import Path

from common import read_rows, text_key
from preprocess import clean_text as preprocess_clean_text

LANGUAGES = {"vi", "en", "de", "fr", "es"}


def mono_path(data_dir: Path) -> Path:
    paths = [
        data_dir / name
        for name in ("monolingual_cleaned.csv", "monolingual_multilength_cleaned.csv")
    ]
    found = [p for p in paths if p.is_file()]
    if len(found) != 1:
        raise ValueError(
            "Provide exactly one cleaned monolingual CSV: "
            + " or ".join(p.name for p in paths)
        )
    return found[0]


def count_words(text: str) -> int:
    return sum(any(c.isalnum() for c in word) for word in text.split())


def load_samples(clean: Path, origins: Path, noisy: bool):
    attribute = "noise_type" if noisy else "length_type"
    fields = {"text", "label", attribute}
    candidates = defaultdict(set)
    flags = defaultdict(set)

    for row in read_rows(origins, fields | {"origin_id"}):
        key = (preprocess_clean_text(row["text"]), row["label"], row[attribute])
        origin = row["origin_id"].strip()
        if not origin:
            raise ValueError(f"Empty origin ID in {origins.name}")
        candidates[key].add(origin)
        if row.get("has_unaccented_teencode"):
            flags[key].add(row["has_unaccented_teencode"])

    prefix = "vi-noisy" if noisy else "mono"
    for i, row in enumerate(read_rows(clean, fields), 1):
        text, label = row["text"], row["label"]
        sample = f"{prefix}-{i:06d}"
        valid_label = (label == "vi_nonstandard") if noisy else (label in LANGUAGES)
        if not text.strip() or not row[attribute].strip() or not valid_label:
            raise ValueError(f"Invalid cleaned sample {sample}")
        if count_words(text) < 2:
            continue

        key = (text, label, row[attribute])
        ids = sorted(candidates.get(key, ()))
        if not ids:
            raise ValueError(f"No matching origin for {sample} in {origins.name}")

        yield dict(
            sample_id=sample,
            text=text,
            label=label,
            source=clean.name,
            data_type="vi_noisy" if noisy else "monolingual",
            noise_type=row.get("noise_type", "") if noisy else "",
            length_type="" if noisy else row["length_type"],
            has_unaccented_teencode="|".join(sorted(flags[key])),
            origin_id=ids[0],
            origin_ids=json.dumps(ids),
            source_id=f"origin:{ids[0]}",
            group_id=f"{label}:{ids[0]}",
            text_key=text_key(text),
        )


def monolingual(data_dir: Path) -> list[dict]:
    mono = list(
        load_samples(
            mono_path(data_dir),
            data_dir / "monolingual_multilength_with_origin.csv",
            False,
        )
    )
    noisy = list(
        load_samples(
            data_dir / "noisy_vi_cleaned.csv",
            data_dir / "noisy_vi_with_origin.csv",
            True,
        )
    )
    if (
        {r["label"] for r in mono} != LANGUAGES
        or {r["label"] for r in noisy} != {"vi_nonstandard"}
    ):
        raise ValueError(
            "Expected five standard languages and vi_nonstandard noisy samples"
        )
    return mono + noisy