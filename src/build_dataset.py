"""Build training and evaluation files from cleaned project inputs."""

import argparse
import re
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from common import text_key, write_rows
from mixed import codeswitch
from monolingual import monolingual
from partition import split, validate

DEFAULT_DIR = Path(__file__).resolve().parents[1] / "dataset" / "processed"


def balance(train, test):
    records = []

    def append(dimension, name, a, b, total, count):
        records.append(
            dict(
                dimension=dimension,
                category=name,
                total=count,
                train=a,
                test=b,
                share_percent=round(100 * count / total, 4),
                test_percent=round(100 * b / count, 4),
            )
        )

    for fields in (
        (),
        ("label",),
        ("data_type",),
        ("noise_type",),
        ("length_bin",),
        ("label", "length_bin"),
        ("label", "data_type", "noise_type", "length_bin"),
    ):
        def counts(rows):
            return Counter("|".join(r[f] or "-" for f in fields) or "all" for r in rows)

        a, b = counts(train), counts(test)
        for name, count in sorted((a + b).items()):
            append(
                "|".join(fields) or "split",
                name,
                a[name],
                b[name],
                len(train) + len(test),
                count,
            )
    return records


def redact_mobile_numbers(rows):
    """Mask contiguous Vietnamese mobile numbers after matching source IDs."""
    phone = re.compile(r"(?<!\d)(?:0|\+?84)[35789]\d{8}(?!\d)")
    for row in rows:
        if row["label"] in {"vi", "vi_nonstandard"}:
            row["text"] = phone.sub("[PHONE]", row["text"])
            row["text_key"] = text_key(row["text"])


def build(data_dir=DEFAULT_DIR, out=DEFAULT_DIR):
    required = [
        "noisy_vi_cleaned.csv",
        "codeswitching_cleaned.csv",
        "monolingual_multilength_with_origin.csv",
        "noisy_vi_with_origin.csv",
        "codeswitching.csv",
    ]
    missing = [p for p in required if not (data_dir / p).is_file()]
    if missing:
        raise FileNotFoundError("Missing inputs: " + ", ".join(missing))

    mono_rows = monolingual(data_dir)
    cs_rows = codeswitch(mono_rows, data_dir)
    rows = mono_rows + cs_rows
    redact_mobile_numbers(rows)
    train, test = split(rows)

    seen = {}
    audit = []
    for row in rows:
        sample = row["sample_id"]
        original = seen.setdefault(row["text_key"], sample)
        if original != sample:
            audit.append(
                dict(sample_id=sample, related_id=original, action="kept_in_same_split")
            )

    validate(train, test, rows)

    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as folder:
        stage = Path(folder)
        write_rows(stage / "full_dataset_cleaned.csv", rows)
        write_rows(stage / "train.csv", train)
        write_rows(stage / "test.csv", test)
        write_rows(stage / "balance.csv", balance(train, test))
        write_rows(
            stage / "duplicates.csv", audit, ["sample_id", "related_id", "action"]
        )
        for path in stage.iterdir():
            path.replace(out / path.name)

    print(f"Train: {len(train)}, test: {len(test)}, total: {len(rows)}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DIR,
        help="Cleaned CSV files and origin tables",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_DIR,
        help="Destination for validated CSV files",
    )
    args = parser.parse_args()
    build(args.data, args.out)
