"""CSV and text utilities for dataset splitting."""

import csv
import unicodedata
from pathlib import Path


def text_key(text: str) -> str:
    """Normalize only comparison keys, preserving accents and punctuation."""
    return unicodedata.normalize("NFC", " ".join(text.split()).casefold())


def read_rows(path: Path, required: set[str]):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        fields = reader.fieldnames or []
        if len(set(fields)) != len(fields) or not required.issubset(fields):
            raise ValueError(f"Invalid columns in {path.name}: {fields}")
        for i, row in enumerate(reader, 1):
            if None in row or None in row.values():
                raise ValueError(f"Malformed record in {path.name} at row {i}")
            yield row


def write_rows(path: Path, rows, fields=None):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
