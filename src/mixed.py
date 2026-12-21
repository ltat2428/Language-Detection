"""Filter cleaned code-switching samples and preserve token annotations."""

import json
from pathlib import Path

from common import read_rows, text_key

PAIRS = {"vi-en", "es-en", "de-en"}


def sequence(value: str):
    value = value.strip()
    if value.startswith("["):
        try:
            values = json.loads(value)
        except json.JSONDecodeError:
            if value.startswith('["'):
                raise
        else:
            if not isinstance(values, list) or not all(
                isinstance(x, str) and x.strip() for x in values
            ):
                raise ValueError("Expected an array of non-empty strings")
            return values
    return value.split()


def validate_tokens(row):
    tokens = json.loads(row["tokens"])
    labels = json.loads(row["token_labels"])
    source = json.loads(row["source_labels"]) if row["source_labels"] else None
    if (
        not tokens
        or len(tokens) != len(labels)
        or (source is not None and len(source) != len(tokens))
    ):
        raise ValueError(f"Misaligned token annotations in {row['sample_id']}")
    if "".join(tokens) != "".join(row["text"].split()):
        raise ValueError(f"Token text mismatch in {row['sample_id']}")
    if row["label"] not in PAIRS or not set(labels) <= set(row["label"].split("-")) | {
        "other"
    }:
        raise ValueError(f"Unexpected language in {row['sample_id']}")


def codeswitch(train, test, data_dir: Path, audit=None):
    path = data_dir / "codeswitching_cleaned.csv"
    seen = {r["text_key"]: r["sample_id"] for r in train + test}
    selected = []
    for i, raw in enumerate(read_rows(path, {"text", "label", "token_labels"}), 1):
        text = raw["text"]
        key = text_key(text)
        sample = f"cs-{i:06d}"
        if not key or key in seen:
            if audit is not None:
                audit.append(
                    dict(
                        sample_id=sample,
                        related_id=seen.get(key, ""),
                        action="excluded_duplicate" if key else "excluded_empty",
                    )
                )
            continue
        seen[key] = sample
        tokens = (
            sequence(raw.get("tokens", ""))
            if raw.get("tokens", "").strip()
            else text.split()
        )
        labels = sequence(raw["token_labels"])
        source = raw.get("source_labels", "").strip()
        row = dict(
            sample_id=sample,
            text=text,
            label=raw["label"],
            source=path.name,
            source_id=raw.get("source_id") or f"cs:{i}",
            length_type=raw.get("length_type", ""),
            tokens=json.dumps(tokens, ensure_ascii=False),
            token_labels=json.dumps(labels, ensure_ascii=False),
            source_labels=json.dumps(sequence(source), ensure_ascii=False)
            if source
            else "",
            text_key=key,
            both_languages_present=set(raw["label"].split("-")) <= set(labels),
        )
        validate_tokens(row)
        selected.append(row)
    return selected
