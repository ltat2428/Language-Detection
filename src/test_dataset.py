"""Regression tests for group links, quotas, sampling, and label validation."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_dataset import redact_mobile_numbers
from common import text_key, write_rows
from mixed import codeswitch
from monolingual import load_samples, mono_path
from partition import prepare, solve_split, validate

ALL_LABELS = ("vi", "en", "fr", "es", "de", "vi_nonstandard")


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
            rows[2].update(text="NAY ĐI", text_key=text_key("NAY ĐI"))
            self.assertEqual(len(prepare(rows)), 1)

            write_rows(orig, [dict(samples[0], origin_id="01")])
            with self.assertRaisesRegex(ValueError, "No matching origin"):
                list(load_samples(clean, orig, False))

    def test_mixed_sampling_and_overlap(self):
        with TemporaryDirectory() as folder:
            d = Path(folder)
            rows = [
                dict(
                    text=t,
                    label="vi_nonstandard",
                    length_type="very_short",
                    origin_id=f"vm_{i}",
                )
                for i, t in enumerate(
                    ("to\u0302i run", "ai wins", "ok", "mình book", "MÌNH BOOK"), 1
                )
            ]
            write_rows(d / "codeswitching.csv", rows)
            write_rows(d / "codeswitching_cleaned.csv", rows)

            kept = codeswitch(
                [dict(text_key="tôi run"), dict(text_key="ai wins")],
                d,
                target=10,
            )
            self.assertEqual(len(kept), 1)
            self.assertEqual(kept[0]["label"], "vi_nonstandard")
            self.assertEqual(kept[0]["text"], "mình book")
            self.assertEqual(json.loads(kept[0]["origin_ids"]), ["vm_4", "vm_5"])

    def test_relaxed_quota(self):
        sigs = [(("vi", "typo", "2-3"),) * 3]
        caps, base = np.array([5]), np.array([1])
        self.assertTrue(solve_split(sigs, caps, base).success)
        caps = np.array([7])
        self.assertFalse(solve_split(sigs, caps, base).success)
        self.assertTrue(solve_split(sigs, caps, base, 2).success)

    def test_secondary_origin_overlap(self):
        def make_row(idx, label, origin_ids):
            text = f"sample {idx} {label}"
            return dict(
                group_id=f"g_{idx}",
                source_id=f"s_{idx}",
                split_group_id=f"sg_{idx}",
                sample_id=f"id_{idx}",
                source="test.csv",
                label=label,
                text=text,
                text_key=text_key(text),
                origin_ids=json.dumps(origin_ids),
            )

        train = [make_row(i, lbl, [f"tr_{i}"]) for i, lbl in enumerate(ALL_LABELS)]
        test = [make_row(100 + i, lbl, [f"te_{i}"]) for i, lbl in enumerate(ALL_LABELS)]
        train_full = train * 4  # 24 rows; test is 6 rows (round(30 * 0.2) == 6)
        for j, r in enumerate(train_full):
            train_full[j] = dict(
                r,
                sample_id=f"id_tr_{j}",
                text=f"sample tr {j}",
                text_key=text_key(f"sample tr {j}"),
            )
        train_full[0]["origin_ids"] = json.dumps(["tr_0", "shared_origin"])
        test[0]["origin_ids"] = json.dumps(["shared_origin"])

        with self.assertRaisesRegex(ValueError, "candidate origins"):
            validate(train_full, test, train_full + test)

    def test_masked_text_key(self):
        rows = [
            dict(text="Gọi 09" + "0" * 8, label="vi"),
            dict(text="Goi 09" + "1" * 8, label="vi_nonstandard"),
        ]
        redact_mobile_numbers(rows)
        self.assertEqual(rows[0]["text"], "Gọi [PHONE]")
        self.assertEqual(rows[1]["text"], "Goi [PHONE]")
        self.assertEqual(rows[0]["text_key"], "gọi [phone]")
        self.assertEqual(rows[1]["text_key"], "goi [phone]")


if __name__ == "__main__":
    unittest.main()
