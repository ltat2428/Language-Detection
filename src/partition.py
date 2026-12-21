"""Seeded, stratified splitting of connected components with row quotas."""

import json
import random
from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from sklearn.model_selection import train_test_split

from common import text_key
from mixed import PAIRS, validate_tokens

SEED = 42


def prepare(rows):
    """Join overlapping origin candidates and normalized text transitively."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    seen = {}
    for r in rows:
        g = r["group_id"]
        links = [("text", r["text_key"]), ("source", r["source_id"])]
        links.extend(("origin", oid) for oid in json.loads(r["origin_ids"]))
        for link in links:
            a, b = find(g), find(seen.setdefault(link, g))
            parent[max(a, b)] = min(a, b)
        n = sum(any(c.isalnum() for c in word) for word in r["text"].split())
        r["word_count"] = n
        r["length_bin"] = (
            "lt2" if n < 2 else "2-3" if n <= 3 else "4-6" if n <= 6 else "7+"
        )
    groups = defaultdict(list)
    for r in rows:
        r["split_group_id"] = find(r["group_id"])
        groups[r["split_group_id"]].append(r)
    return groups


def cell(row):
    return (row["label"], row["noise_type"] or row["data_type"], row["length_bin"])


def solve_split(sigs, caps, base, slack=0):
    """Minimize the number of components moved from the seeded assignment."""
    n = len(sigs)
    eye = np.eye(n)
    constraints = [
        LinearConstraint(
            np.block([[eye, -eye], [-eye, -eye]]), -np.inf, np.r_[base, -base]
        )
    ]
    for key, exact in (
        (lambda c: c, False),
        (lambda c: c[:2], False),
        (lambda c: (c[0], c[2]), False),
        (lambda c: c[0], True),
        (lambda c: c[2], False),
        (lambda c: "total", True),
    ):
        counts = [Counter(map(key, sig)) for sig in sigs]
        tags = sorted(set().union(*counts))
        a = np.array([[count[tag] for count in counts] for tag in tags])
        q = a @ caps / 5
        if exact and not slack:
            lo = hi = np.round(q)
        else:
            lo, hi = np.maximum(0, np.floor(q) - slack), np.ceil(q) + slack
        constraints.append(LinearConstraint(np.c_[a, np.zeros_like(a)], lo, hi))
    return milp(
        np.r_[np.zeros(n), np.ones(n)],
        integrality=np.r_[np.ones(n), np.zeros(n)],
        bounds=Bounds(0, np.r_[caps, caps]),
        constraints=constraints,
    )


def split(rows):
    groups = prepare(rows)
    rng = random.Random(SEED)
    bins = defaultdict(list)
    for group, members in sorted(groups.items()):
        bins[tuple(sorted(map(cell, members)))].append(group)
    sigs = sorted(bins)
    common = [
        (g, j) for j, sig in enumerate(sigs) if len(bins[sig]) >= 5 for g in bins[sig]
    ]
    held = set()
    if common:
        _, initial = train_test_split(
            [g for g, _ in common],
            test_size=0.2,
            random_state=SEED,
            stratify=[j for _, j in common],
        )
        held.update(initial)
    for sig in sigs:
        if len(bins[sig]) < 5:
            held.update(g for g in bins[sig] if rng.random() < 0.2)
    base = np.array([sum(g in held for g in bins[s]) for s in sigs])
    caps = np.array([len(bins[s]) for s in sigs])
    result = solve_split(sigs, caps, base)
    if not result.success:
        print("Retrying with a two-row quota tolerance")
        result = solve_split(sigs, caps, base, slack=2)
    if not result.success:
        raise RuntimeError(result.message)
    selected = set()
    for sig, amount in zip(sigs, np.rint(result.x[: len(sigs)]).astype(int)):
        pool = bins[sig][:]
        rng.shuffle(pool)
        pool.sort(key=lambda g: g not in held)
        selected.update(pool[:amount])
    print(
        f"Connected components: {len(groups)}, compositions: {len(sigs)}, moved: {len(held ^ selected)}"
    )
    train = [r for r in rows if r["split_group_id"] not in selected]
    test = [r for r in rows if r["split_group_id"] in selected]
    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


def validate(train, test, cs, raw):
    rows = train + test
    if not train or not test or abs(len(test) - round(len(raw) * 0.2)) > 5:
        raise ValueError("Invalid test size")
    if Counter(r["sample_id"] for r in raw) != Counter(r["sample_id"] for r in rows):
        raise ValueError("Missing or duplicated input rows")
    for field in ("group_id", "source_id", "split_group_id", "text_key"):
        if {r[field] for r in train} & {r[field] for r in test}:
            raise ValueError(f"Train and test share {field}")

    def origins(records):
        return {oid for r in records for oid in json.loads(r["origin_ids"])}

    if origins(train) & origins(test):
        raise ValueError("Train and test share candidate origins")
    all_rows = rows + (cs or [])
    if len({r["sample_id"] for r in all_rows}) != len(all_rows):
        raise ValueError("Duplicate sample ID")
    for r in all_rows:
        if (
            not r["sample_id"]
            or not r["source"]
            or not r["text_key"]
            or text_key(r["text"]) != r["text_key"]
        ):
            raise ValueError("Empty or inconsistent sample")
    if cs is not None:
        keys = {r["text_key"] for r in cs}
        if keys & {r["text_key"] for r in rows} or len(keys) != len(cs):
            raise ValueError("Code-switching text overlap")
        if {r["label"] for r in cs} != PAIRS:
            raise ValueError("Missing code-switching pairs")
        for row in cs:
            validate_tokens(row)
    print("checked all intersections and counts")
