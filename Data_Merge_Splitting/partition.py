"""Stratified assignment of connected groups, with row-count constraints."""

import json
import random
from collections import Counter, defaultdict

import numpy as np
from common import text_key
from scipy.optimize import Bounds, LinearConstraint, milp
from sklearn.model_selection import train_test_split

SEED = 42


def prepare(rows):
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    seen = {}
    for r in rows:
        assert text_key(r["text"]) == r["text_key"] and r["text_key"]
        g = r["group_id"]
        assert g and r["source_id"]
        for field in ("text_key", "source_id"):
            a, b = find(g), find(seen.setdefault((field, r[field]), g))
            parent[max(a, b)] = min(a, b)
        n = sum(any(c.isalnum() for c in w) for w in r["text"].split())
        r["word_count"] = str(n)
        r["length_bin"] = (
            "lt2" if n < 2 else "2-3" if n <= 3 else "4-6" if n <= 6 else "7+"
        )
    groups = defaultdict(list)
    for r in rows:
        r["split_group_id"] = find(r["group_id"])
        groups[r["split_group_id"]].append(r)
    return groups


def cell(r):
    return (r["label"], r["noise_type"] or r["data_type"], r["length_bin"])


def split(rows):
    groups = prepare(rows)
    rng = random.Random(SEED)
    # Stratify whole components on language, form, length and multiplicity.
    bins = defaultdict(list)
    for g, members in sorted(groups.items()):
        bins[tuple(sorted(map(cell, members)))].append(g)
    sigs = sorted(bins)
    common = [
        (g, j) for j, sig in enumerate(sigs) if len(bins[sig]) >= 5 for g in bins[sig]
    ]
    _, initial = train_test_split(
        [g for g, _ in common],
        test_size=0.2,
        random_state=SEED,
        stratify=[j for _, j in common],
    )
    held = set(initial)
    for sig in sigs:
        if len(bins[sig]) < 5:
            held.update(g for g in bins[sig] if rng.random() < 0.2)
    # Minimize changes to the seeded assignment subject to rounded quotas on actual ROWS.
    # Each integer is the number of groups with a given composition assigned to test.
    n = len(sigs)
    base = np.array([sum(g in held for g in bins[s]) for s in sigs])
    caps = np.array([len(bins[s]) for s in sigs])
    eye = np.eye(n)
    cons = [
        LinearConstraint(
            np.block([[eye, -eye], [-eye, -eye]]), -np.inf, np.r_[base, -base]
        )
    ]
    for key in [
        lambda c: c,
        lambda c: c[:2],
        lambda c: (c[0], c[2]),
        lambda c: c[0],
        lambda c: c[2],
        lambda c: "total",
    ]:
        tags = sorted(set(key(c) for sig in sigs for c in sig))
        a = np.array(
            [[sum(key(c) == tag for c in sig) for sig in sigs] for tag in tags]
        )
        q = a @ caps / 5
        lo, hi = (
            (np.round(q), np.round(q))
            if len(tags) in [1, 5]
            else (np.floor(q), np.ceil(q))
        )
        cons.append(LinearConstraint(np.c_[a, np.zeros_like(a)], lo, hi))
    res = milp(
        np.r_[np.zeros(n), np.ones(n)],
        integrality=np.r_[np.ones(n), np.zeros(n)],
        bounds=Bounds(0, np.r_[caps, caps]),
        constraints=cons,
    )
    assert res.success, res.message
    test_groups = set()
    for sig, amount in zip(sigs, np.rint(res.x[:n]).astype(int)):
        pool = bins[sig][:]
        rng.shuffle(pool)
        pool.sort(key=lambda g: g not in held)
        test_groups.update(pool[:amount])
    print("components, compositions, moved", len(groups), n, len(held ^ test_groups))
    train = [r for r in rows if r["split_group_id"] not in test_groups]
    test = [r for r in rows if r["split_group_id"] in test_groups]
    rng.shuffle(train)
    rng.shuffle(test)

    return train, test


def validate(train, test, cs, raw):
    def sig(r):
        return tuple(r[k] for k in raw[0])

    assert Counter(map(sig, raw)) == Counter(map(sig, train + test))
    assert (
        len(train) + len(test)
        == len(set(r["sample_id"] for r in train + test))
        == len(raw)
    )
    assert len(test) == round(len(raw) * 0.2)
    for field in ("group_id", "source_id", "split_group_id", "text_key"):
        overlap = {r[field] for r in train} & {r[field] for r in test}
        assert not overlap, (field, len(overlap))
    for r in train + test + cs:
        assert (
            r["text_key"] == text_key(r["text"])
            and r["text_key"]
            and r["sample_id"]
            and r["source"]
        )
    assert not {r["text_key"] for r in train + test} & {r["text_key"] for r in cs}
    assert len(cs) == len(set(r["text_key"] for r in cs))
    assert len(train + test + cs) == len(set(r["sample_id"] for r in train + test + cs))
    for r in cs:
        if r["label"] == "vi-en":
            assert not (r["tokens"] or r["token_labels"] or r["source_labels"])
        else:
            tok, labs, orig = [
                json.loads(r[f]) for f in ("tokens", "token_labels", "source_labels")
            ]
            assert len(tok) == len(labs) == len(orig) > 0
            assert "".join(tok) == "".join(r["text"].split())
            assert set(r["label"].split("-")) <= set(labs)
    print(
        "train/test",
        len(train),
        len(test),
        Counter(r["label"] for r in train),
        Counter(r["label"] for r in test),
    )
    for part in (train, test):
        print(
            "length",
            Counter(r["length_bin"] for r in part),
            "noise",
            Counter(r["noise_type"] for r in part),
        )
    print("checked all intersections and counts")
