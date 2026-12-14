"""Restore token annotations and replay the locked selection without embedding text."""

import ast
import csv
import hashlib
import json
import random
import re
import warnings
import zipfile
from collections import Counter
from functools import lru_cache
from pathlib import Path

import pandas as pd
from bs4 import MarkupResemblesLocatorWarning
from common import clean_text, text_key

LINCE_TAGS = {
    "lang1": "en",
    "lang2": "es",
    "mixed": "mixed",
    "ambiguous": "ambiguous",
    "fw": "other_language",
    "ne": "named_entity",
    "other": "other",
    "unk": "unknown",
}
DENG_TAG_GROUPS = {
    "en": {"1", "4b-E", "4d-E"},
    "de": {"2", "4b-D", "4d-D"},
    "mixed": {"3c", "3c-C", "3c-M", "3c-EC", "3c-EM"},
    "shared_en": {"3a-E", "3a-AE", "3-E", "4e-E"},
    "shared_de": {"3a-D", "3a-AD", "3-D"},
    "shared_other": {"3", "3a", "3b", "3-O", "4a", "4d"},
    "other": {"4", "4b", "4c", "<punct>", "<url>"},
    "unknown": {"<EOP>"},
}
DENG_TAGS = {tag: label for label, tags in DENG_TAG_GROUPS.items() for tag in tags}


PLAN = json.loads(
    Path(__file__).with_name("selection.json").read_text(encoding="utf-8")
)


def check_order(records, field):
    data = json.dumps(list(records), ensure_ascii=False, separators=(",", ":")).encode()
    if hashlib.sha256(data).hexdigest() != PLAN[field]:
        raise ValueError(
            "Nguồn hoặc thứ tự mẫu đã thay đổi. Dừng để tránh ghép nhãn sai: " + field
        )


warnings.filterwarnings("ignore", category=MarkupResemblesLocatorWarning)
clean = lru_cache(None)(clean_text)


def read(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, strict=True))


def sources(folder):
    with zipfile.ZipFile(folder / "Manu_corpus.csv.zip") as z:
        with z.open("Manu_corpus.csv") as fp:
            df = pd.read_csv(fp)
    df = df[
        (df.categ != "<EOS>") & df.token.notna() & (df.token.astype(str) != "$newline$")
    ]
    for key, g in df.groupby(["source", "sen_id", "sen_num"], sort=False):
        yield (
            "de-en",
            "Denglisch",
            "/".join(map(str, key)),
            g.token.astype(str).to_list(),
            g.categ.astype(str).to_list(),
            "1",
            "2",
        )
    for r in read(folder / "lid_spaeng.csv"):
        yield (
            "es-en",
            "LinCE",
            r["index"],
            ast.literal_eval(r["tokens"]),
            ast.literal_eval(r["answer"]),
            "lang1",
            "lang2",
        )


def sentence(ts):
    t = " ".join(ts).replace("$newline$", " ")
    t = re.sub(r'\s+([.,!?;:%\)\]\}”"])', r"\1", t)
    t = re.sub(r'([\(\[\{„“"])\s+', r"\1", t)
    return " ".join(t.split())


edges = ".,!?;:„“\"'()[] "
skip = set("<punct> RT $newline$ “ ” „ \" ' ( ) [ ] : ; -".split())


def replay(folder, vietmix):
    rng = random.Random(42)
    records = {}
    for pair, src, sid, ts, ls, a, b in sources(folder):
        assert len(ts) == len(ls)
        if not {a, b} <= set(ls):
            continue
        s = sentence(ts)
        if len(s.split()) >= 2:
            records.setdefault((s, "full"), (pair, src, sid, ts, ls))
        if len(ts) < 4:
            continue
        options = []
        for n in [2, 3, 4]:
            for i in range(len(ts) - n + 1):
                tok, lab = ts[i : i + n], ls[i : i + n]
                if any(t.startswith(("@", "#", "http")) or t in skip for t in tok):
                    continue
                if not {a, b} <= set(lab):
                    continue
                phrase = sentence(tok).strip(edges)
                if len(phrase.split()) >= 2:
                    options.append((phrase, tok, lab))
        if options:
            phrase, tok, lab = rng.choice(options)
            records.setdefault((phrase, "very_short"), (pair, src, sid, tok, lab))
    check_order(records, "de_es_sha256")
    if vietmix is not None:
        # Only 'vi' is needed. Frozen offsets replace the original translation-based window sampling.
        with vietmix.open(encoding="utf-8-sig") as stream:
            lines = (json.loads(line) for line in stream if line.strip())
            for obj, span in zip(lines, PLAN["slices"], strict=True):
                t = " ".join(obj["vi"].split())
                parts = [(t, "full")]
                if span is not None:
                    start, n = span
                    parts.append((t[start : start + n], "very_short"))
                for key in parts:
                    records[key] = (
                        "vi-en",
                        "VietMix",
                        f"codeswitching.csv#{len(records) + 1}",
                        [],
                        [],
                    )
        check_order(records, "full_sha256")
    norm = {}
    for (s, kind), meta in records.items():
        t = clean(s)
        if t:
            norm.setdefault((t, kind), meta)
    if vietmix is not None:
        check_order(norm, "clean_sha256")
    return norm


def aligned(t, kind, ts, ls, pair):
    # Apply the notebook's edge stripping to fragments before cleaning each annotated token.
    ts = [x.replace("$newline$", " ") for x in ts]
    if kind == "very_short":
        for i in range(len(ts)):
            ts[i] = ts[i].lstrip(edges)
            if ts[i]:
                break
        for i in range(len(ts) - 1, -1, -1):
            ts[i] = ts[i].rstrip(edges)
            if ts[i]:
                break
    tokens = []
    tags = []
    for x, label_code in zip(ts, ls, strict=True):
        for word in clean(x).split():
            tokens.append(word)
            tags.append(label_code)
    # In four tweets, the URL cleaner consumed the adjacent closing quote.
    if "".join(tokens) != "".join(t.split()):
        i = next(
            i
            for i, word in enumerate(tokens)
            if word == "”"
            and "".join(tokens[:i] + tokens[i + 1 :]) == "".join(t.split())
        )
        assert tags[i] == "other"
        tokens.pop(i)
        tags.pop(i)
    mapping = DENG_TAGS if pair == "de-en" else LINCE_TAGS
    labels = [mapping[label_code] for label_code in tags]
    return tokens, labels, tags


def codeswitch(train, test, folder, vietmix):
    norm = replay(folder, vietmix)
    exclude = set(PLAN["excluded_positions"])
    keys = {r["text_key"] for r in train}
    seen = {}
    selected = []
    review = []
    for i, ((t, kind), (p, src, sid, ts, ls)) in enumerate(norm.items(), 1):
        k = text_key(t)
        item = dict(
            sample_id=f"cs-{i:06d}",
            text=t,
            label=p,
            source=src,
            source_id=sid,
            length_type=kind,
            tokens="",
            token_labels="",
            source_labels="",
            text_key=k,
        )
        reason = ""
        if ts:
            tokens, labels, tags = aligned(t, kind, ts, ls, p)
            assert len(tokens) == len(labels) == len(tags) and "".join(
                tokens
            ) == "".join(t.split())
            if not set(p.split("-")) <= {
                label_code
                for w, label_code in zip(tokens, labels)
                if any(c.isalpha() for c in w)
            }:
                reason = "missing_language"
            for f, vec in zip(
                ("tokens", "token_labels", "source_labels"), (tokens, labels, tags)
            ):
                item[f] = json.dumps(vec, ensure_ascii=False, separators=(",", ":"))
        elif i in exclude:
            reason = "uncertain_pair"
        if k in keys:
            reason = "overlap_train"
        elif k in seen:
            assert seen[k]["label"] == p
            reason = "duplicate_text"
        if reason:
            review.append(dict(label=p, reason=reason))
        else:
            selected.append(item)
            seen[k] = item
    assert len(review) + len(selected) == len(norm)
    print("excluded", Counter((r["label"], r["reason"]) for r in review))
    print("cs counts", Counter(r["label"] for r in selected))
    print("cs/test overlap", len({r["text_key"] for r in test} & seen.keys()))
    return selected
