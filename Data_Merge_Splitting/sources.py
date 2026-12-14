"""Recreate the team's 55,000-record sample from raw files or prepared snapshots."""

import bz2
import random
import re
import unicodedata
import zipfile
from itertools import islice

import pandas as pd

CODES = {"en": "eng", "de": "deu", "es": "spa", "fr": "fra", "vi": "vie"}
# Original survey used complete rows in downloaded prefixes for these three languages.
LIMIT = {"en": 192079, "de": 92341, "fr": 178051}
MOJIBAKE = re.compile(r"Ã[\x80-\xbf]|Â[\x80-\xbf]|â€|ðŸ|ï»¿")
END_CLOSERS = "»”’\"')]}"
LINK = re.compile(r"\b(?:https?://|www\.)", re.I)
REVIEWED_EXCLUSIONS = {"1274183"}


def normalized_key(text):
    return unicodedata.normalize("NFC", " ".join(text.split()).casefold())


def count_units(text):
    return sum(any(character.isalnum() for character in word) for word in text.split())


def exclusion(text, length):
    if not text.strip():
        return "empty_text"
    if (
        "\ufffd" in text
        or MOJIBAKE.search(text)
        or any(unicodedata.category(c) == "Cc" for c in text)
    ):
        return "broken_character"
    if any(unicodedata.category(c) == "Cf" for c in text):
        return "format_character_review"
    if length < 2:
        return "under_2_units"
    tail = text.rstrip().rstrip(END_CLOSERS).rstrip()
    if not tail or tail[-1] not in ".!?" or tail.endswith("..."):
        return "unfinished_ending"
    if any(text.count(a) != text.count(b) for a, b in ("()", "[]", "{}")) or any(
        text.count(a) > text.count(b) for a, b in ("¿?", "¡!")
    ):
        return "unbalanced_delimiter"
    if LINK.search(text):
        return "link_review"
    return None


def wili(path):
    records = {code: [] for code in CODES.values()}
    with zipfile.ZipFile(path) as archive:
        for split in ("train", "test"):
            with (
                archive.open(f"x_{split}.txt") as x,
                archive.open(f"y_{split}.txt") as y,
            ):
                for i, (t, label_code) in enumerate(zip(x, y, strict=True), 1):
                    code = label_code.decode("utf-8-sig").strip()
                    if code in records:
                        records[code].append(
                            (f"wili:{split}:{i}", t.decode("utf-8-sig").strip())
                        )
    return records


def tatoeba(path, lang, code, seen):
    rng = random.Random(42)
    pool = []
    accepted = 0
    with bz2.open(path, "rt", encoding="utf-8-sig", newline="") as f:
        for i, line in enumerate(islice(f, LIMIT.get(lang)), 1):
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) != 6 or parts[1] != code:
                continue
            sid, _, text = parts[:3]
            n = count_units(text)
            if lang == "es":
                if (
                    not sid.isdecimal()
                    or sid in REVIEWED_EXCLUSIONS
                    or exclusion(text, n)
                ):
                    continue
                k = normalized_key(text)
                if k in seen:
                    continue
                seen.add(k)
            elif (
                n < 2
                or "\ufffd" in text
                or any(ord(c) < 32 and c not in "\r\n\t" for c in text)
            ):
                continue
            accepted += 1
            j = accepted - 1 if accepted <= 10000 else rng.randrange(accepted)
            record = (i, int(sid), text)
            if len(pool) < 10000:
                pool.append(record)
            elif j < 10000:
                pool[j] = record
    pool.sort(key=lambda item: item[0 if lang == "es" else 1])
    return [("tatoeba:" + str(sid), t.strip()) for _, sid, t in pool]


def load_sources(base, prepared):
    if not prepared:
        wiki = wili(base / "raw/wili/wili-2018.zip")
    rows = []
    for source in ("wili", "tatoeba"):
        for lang, code in CODES.items():
            if prepared:
                df = pd.read_csv(
                    base / "prepared" / source / (lang + ".csv"),
                    encoding="utf-8-sig",
                    dtype=str,
                    keep_default_na=False,
                )
                if not df.label.eq(lang).all():
                    raise ValueError(f"Sai nhãn {source}/{lang}")
                data = list(zip(df.source_id, df.text.str.strip()))
            elif source == "wili":
                data = wiki[code]
            else:
                seen = (
                    {normalized_key(s) for _, s in wiki[code]}
                    if lang == "es"
                    else set()
                )
                data = tatoeba(
                    base / "raw/tatoeba" / f"{code}_sentences_detailed.tsv.bz2",
                    lang,
                    code,
                    seen,
                )
            if len(data) != (1000 if source == "wili" else 10000) or any(
                not t or not k.startswith(source + ":") for k, t in data
            ):
                raise ValueError(
                    f"Kiểm tra lại ID, số dòng hoặc văn bản của {source}/{lang}"
                )
            rows.extend((k, t, lang, source) for k, t in data)
    return rows
