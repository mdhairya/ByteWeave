import unittest
import normalization as m


class Tests(unittest.TestCase):
    def test_canonical(self):
        enc = m.Policy().train("e\u0301"*4, 2)
        self.assertEqual(enc.encode("\xe9"), enc.encode("e\u0301"))
        text = "\u0915\u4e00\U0001f642"
        self.assertEqual(enc.model.decode(enc.encode(text)), text)

    def test_compatibility(self):
        self.assertEqual(m.Policy("NFKC", True).apply("\uff21\xdf"), "ass")
        with self.assertRaises(ValueError):
            m.Policy("bad").apply("")
