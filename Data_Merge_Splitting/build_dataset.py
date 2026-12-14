"""Create local-only CSVs for the language detection project, without downloading data."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from common import (
    BALANCE,
    BALANCE_COLUMNS,
    DUPLICATE_COLUMNS,
    DUPLICATES,
    INPUT_COLUMNS,
    MERGED,
    audit,
    read_csv,
    write_csv,
)
from mixed import codeswitch
from monolingual import monolingual
from partition import split, validate

CORE = INPUT_COLUMNS + ("text_key",)
SPLIT = CORE + ("word_count", "length_bin", "split_group_id")
MIXED = (
    "sample_id",
    "text",
    "label",
    "source",
    "source_id",
    "length_type",
    "tokens",
    "token_labels",
    "source_labels",
    "text_key",
)
HERE = Path(__file__).resolve().parent


def build(base, out, prepared=False, mode="full", check=False):
    if not __debug__:
        raise RuntimeError("Không dùng python -O vì các phép kiểm tra cần assert.")
    if out.exists():
        raise FileExistsError(f"Chọn thư mục đầu ra mới: {out}")
    if base == out or out in base.parents:
        raise ValueError("Kiểm tra thư mục đầu ra.")
    cs_dir = base / "raw/code_switching"
    vm = cs_dir / "vietmix_test_set.jsonl" if mode == "full" else None
    required = [base / "prepared/vilexnorm/train.csv"]
    if mode != "mono":
        required.extend([cs_dir / "Manu_corpus.csv.zip", cs_dir / "lid_spaeng.csv"])
    if vm:
        required.append(vm)
    if prepared:
        required.extend(
            base / "prepared" / s / (label_code + ".csv")
            for s in ["wili", "tatoeba"]
            for label_code in ["en", "de", "es", "fr", "vi"]
        )
    else:
        required.append(base / "raw/wili/wili-2018.zip")
        required.extend(
            base / "raw/tatoeba" / f"{code}_sentences_detailed.tsv.bz2"
            for code in ["eng", "deu", "spa", "fra", "vie"]
        )
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError("Thiếu đầu vào. Xem DOWNLOAD.md\n" + "\n".join(missing))
    rows = monolingual(base, prepared)
    duplicates, balance = audit(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".private-") as temp:
        stage = Path(temp) / "results"
        stage.mkdir()
        write_csv(stage / MERGED, CORE, rows)
        write_csv(stage / DUPLICATES, DUPLICATE_COLUMNS, duplicates)
        write_csv(stage / BALANCE, BALANCE_COLUMNS, balance)
        train, test = split(rows)
        write_csv(stage / "train.csv", SPLIT, train)
        write_csv(stage / "test.csv", SPLIT, test)
        mixed = []
        if mode != "mono":
            samples = codeswitch(train, test, cs_dir, vm)
            target = stage / "test_codeswitching.csv"
            write_csv(target, MIXED, samples)
            mixed = read_csv(target, MIXED)
        validate(
            read_csv(stage / "train.csv", SPLIT),
            read_csv(stage / "test.csv", SPLIT),
            mixed,
            read_csv(stage / MERGED, CORE),
        )
        assert duplicates == read_csv(stage / DUPLICATES, DUPLICATE_COLUMNS)
        assert balance == read_csv(stage / BALANCE, BALANCE_COLUMNS)
        reference = json.loads((HERE / "reference.json").read_text(encoding="utf-8"))
        if mode == "mono":
            reference.pop("test_codeswitching.csv")
        elif mode == "without-vietmix":
            reference["test_codeswitching.csv"] = reference["without_vietmix"]
        reference.pop("without_vietmix")
        mismatch = [
            name
            for name, h in reference.items()
            if hashlib.sha256((stage / name).read_bytes()).hexdigest() != h
        ]
        if mismatch:
            print("Khác bản ngày 14/12/2026:", ", ".join(mismatch))
            if check:
                raise ValueError(
                    "Đã dừng trước khi ghi kết quả vì SHA-256 khác bản đối chiếu."
                )
        else:
            print(f"{len(reference)}/{len(reference)} tệp khớp SHA-256.")
        if out.exists():
            raise FileExistsError(out)
        stage.rename(out)
    print("Dữ liệu cục bộ, không đưa lên Git:", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("private_data"),
        help="Thư mục chứa raw và prepared",
    )
    parser.add_argument(
        "--out", type=Path, default=Path("local_results"), help="Thư mục kết quả mới"
    )
    parser.add_argument(
        "--prepared",
        action="store_true",
        help="Dùng 10 CSV đã trích thay cho tệp WiLI và Tatoeba gốc",
    )
    parser.add_argument(
        "--mode", choices=["full", "without-vietmix", "mono"], default="full"
    )
    parser.add_argument(
        "--check-reference", action="store_true", help="Không xuất nếu lệch SHA-256"
    )
    args = parser.parse_args()
    build(
        args.data.resolve(),
        args.out.resolve(),
        args.prepared,
        args.mode,
        args.check_reference,
    )
