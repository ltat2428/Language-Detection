"""Filter, origin-match, and stratified-sample VietMix data as vi_nonstandard."""

import json
import random
from collections import defaultdict
from pathlib import Path

from common import read_rows, text_key
from preprocess import clean_text as preprocess_clean_text

TARGET_VIETMIX_SAMPLES = 900
LENGTH_TYPES = ("very_short", "short", "full")
SEED = 42


def count_words(text: str) -> int:
    """Count tokens containing at least one alphanumeric character."""
    return sum(any(c.isalnum() for c in word) for word in text.split())


def load_origin_candidates(origin_path: Path) -> dict:
    """Build lookup from cleaned (text, label, length_type) to origin IDs."""
    candidates = defaultdict(set)
    for row in read_rows(origin_path, {"text", "label", "length_type", "origin_id"}):
        key = (
            preprocess_clean_text(row["text"]),
            row["label"],
            row["length_type"],
        )
        origin = row["origin_id"].strip()
        if not origin:
            raise ValueError(f"Empty origin ID in {origin_path.name}")
        candidates[key].add(origin)
    return candidates


def stratified_sample(rows: list[dict], target: int, seed: int = SEED) -> list[dict]:
    """Sample rows evenly across length_type buckets up to target count."""
    if len(rows) <= target:
        return rows
    rng = random.Random(seed)
    by_length = defaultdict(list)
    for row in rows:
        by_length[row["length_type"]].append(row)

    per_bucket = target // len(LENGTH_TYPES)
    selected = []
    leftover = []
    for ltype in LENGTH_TYPES:
        pool = by_length.get(ltype, [])[:]
        rng.shuffle(pool)
        selected.extend(pool[:per_bucket])
        leftover.extend(pool[per_bucket:])

    remaining = target - len(selected)
    if remaining > 0 and leftover:
        rng.shuffle(leftover)
        selected.extend(leftover[:remaining])
    return selected


def codeswitch(existing_rows: list[dict], data_dir: Path, target: int = TARGET_VIETMIX_SAMPLES) -> list[dict]:
    """Load cleaned VietMix rows, deduplicate against existing rows, and sample."""
    clean_path = data_dir / "codeswitching_cleaned.csv"
    origin_path = data_dir / "codeswitching.csv"
    candidates = load_origin_candidates(origin_path)

    seen = {r["text_key"] for r in existing_rows}
    pool = []
    for i, raw in enumerate(
        read_rows(clean_path, {"text", "label", "length_type"}), 1
    ):
        text = raw["text"]
        label = raw["label"]
        ltype = raw["length_type"].strip()
        key = text_key(text)
        if not key or key in seen or count_words(text) < 2:
            continue
        if label != "vi_nonstandard" or ltype not in LENGTH_TYPES:
            raise ValueError(f"Invalid VietMix sample at row {i}: {label}, {ltype}")

        lookup_key = (text, label, ltype)
        ids = sorted(candidates.get(lookup_key, ()))
        if not ids and raw.get("origin_id", "").strip():
            ids = [raw["origin_id"].strip()]
        if not ids:
            raise ValueError(f"No matching origin for VietMix row {i} in {origin_path.name}")

        seen.add(key)
        pool.append(
            dict(
                sample_id=f"vi-mix-{i:06d}",
                text=text,
                label="vi_nonstandard",
                source=clean_path.name,
                data_type="vi_codeswitch",
                noise_type="codeswitch",
                length_type=ltype,
                has_unaccented_teencode="",
                origin_id=ids[0],
                origin_ids=json.dumps(ids),
                source_id=f"origin:{ids[0]}",
                group_id=f"vi_nonstandard:{ids[0]}",
                text_key=key,
            )
        )
    return stratified_sample(pool, target)