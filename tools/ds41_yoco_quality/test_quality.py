import unittest
from quality import diff, grade, trace_stats


class Cases(unittest.TestCase):
    def test_mrcr_prefix(self):
        item = dict(kind="mrcr", truth=dict(prefix="123", answer="123hello"))
        self.assertEqual(grade(item, "123hello"), 1.0)
        self.assertEqual(grade(item, "hello"), 0.0)

    def test_ruler(self):
        item = dict(kind="ruler-vt", truth=["abc", "def"])
        self.assertEqual(grade(item, "ABC"), 0.5)
        self.assertEqual(grade(dict(item, kind="ruler-qa_1"), "ABC"), 1.0)

    def test_diff(self):
        self.assertEqual(diff([1, 2], [1, 3]), 1)
        self.assertEqual(diff([1], [1, 2]), 1)
        self.assertIsNone(diff([1], [1]))

    def test_execution(self):
        h = "a" * 64
        lines = [
            f"[d7-input] 1 0 6784 0 true true {h}",
            "[d7-chunk] 1 0 0 4096 21 2688 false false false false",
            "[d7-chunk] 1 0 4096 2688 40 2688 false false false false",
            f"[proof] 1 0 6784 0 10 0 0 1 2 9 8 {h}",
        ]
        self.assertEqual(trace_stats(lines, False, True)["chunks"], 1)
        with self.assertRaises(ValueError):
            trace_stats(lines, True, True)
        with self.assertRaises(ValueError):
            trace_stats(lines[0:1] + lines[2:], False, True)
        with self.assertRaises(ValueError):
            trace_stats(lines[:-1], False, True)
