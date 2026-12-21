"""Regression tests for group links, quotas and token annotations."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from build_dataset import redact_mobile_numbers
from common import text_key, write_rows
from mixed import codeswitch, validate_tokens
from monolingual import load_samples, mono_path
from partition import prepare, solve_split, validate


class DatasetTests(unittest.TestCase):
    def test_transitive_origins(self):
        with TemporaryDirectory() as folder:
            d = Path(folder)
            orig = d / "origin.csv"
            clean = d / "monolingual_cleaned.csv"
            samples = [
                dict(text=t, label="vi", length_type="short")
                for t in ("hôm nay", "nay đi", "đi đâu")
            ]
            write_rows(clean, samples)
            write_rows(
                orig,
                [
                    dict(samples[i], origin_id=oid)
                    for i, oid in ((0, "01"), (0, "02"), (1, "02"), (2, "03"))
                ],
            )
            rows = list(load_samples(mono_path(d), orig, False))
            self.assertEqual(json.loads(rows[0]["origin_ids"]), ["01", "02"])
            rows[2].update(text="NAY  ĐI", text_key=text_key("NAY  ĐI"))
            self.assertEqual(len(prepare(rows)), 1)
            write_rows(orig, [dict(samples[0], origin_id="01")])
            with self.assertRaisesRegex(ValueError, "No matching origin"):
                list(load_samples(clean, orig, False))

    def test_mixed_overlap_and_labels(self):
        with TemporaryDirectory() as folder:
            d = Path(folder)
            rows = [
                dict(text=t, label="vi-en", token_labels="vi en")
                for t in ("to\u0302i run", "ai wins", "mình book", "MÌNH  BOOK")
            ]
            write_rows(d / "codeswitching_cleaned.csv", rows)
            kept = codeswitch(
                [dict(text_key="tôi run", sample_id="a")],
                [dict(text_key="ai wins", sample_id="b")],
                d,
            )
            self.assertEqual(len(kept), 1)
            self.assertEqual(json.loads(kept[0]["token_labels"]), ["vi", "en"])
            with self.assertRaisesRegex(ValueError, "Misaligned"):
                validate_tokens(dict(kept[0], token_labels='["en"]'))

    def test_relaxed_quota(self):
        sigs = [(("vi", "typo", "2-3"),) * 3]
        caps, base = np.array([5]), np.array([1])
        self.assertTrue(solve_split(sigs, caps, base).success)
        caps = np.array([7])
        self.assertFalse(solve_split(sigs, caps, base).success)
        self.assertTrue(solve_split(sigs, caps, base, 2).success)

    def test_secondary_origin_overlap(self):
        rows = [
            dict.fromkeys(
                ("group_id", "source_id", "split_group_id", "sample_id", "text_key"), x
            )
            for x in ("a", "b")
        ]
        rows[0]["origin_ids"] = '["1","2"]'
        rows[1]["origin_ids"] = '["2"]'
        with self.assertRaisesRegex(ValueError, "candidate origins"):
            validate(rows[:1], rows[1:], None, rows)

    def test_masked_text_key(self):
        row = dict(text="Gọi 09" + "0" * 8, label="vi")
        redact_mobile_numbers([row])
        self.assertEqual(row["text"], "Gọi [PHONE]")
        self.assertEqual(row["text_key"], "gọi [phone]")


if __name__ == "__main__":
    unittest.main()
