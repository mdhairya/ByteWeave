import unittest
import codec_bench as m


class Tests(unittest.TestCase):
    def test_density(self):
        text = "\x00\u0301\U0001f600"*10
        for steps in (0, 5):
            stats = m.measure(m.BPE.train(text, steps), text)
            self.assertEqual(stats["bytes_per_token"] > 1, bool(steps))

    def test_empty(self):
        with self.assertRaises(ValueError):
            m.measure(m.BPE([]), "")
