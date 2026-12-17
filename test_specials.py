import unittest
import specials as m


class Tests(unittest.TestCase):
    def test_literal(self):
        v = m.Vocabulary(m.BPE.train("aaaa", 2), ["EOS", "PAD"])
        w = m.Vocabulary.loads(v.dumps())
        ids = v.model.encode("EOS") + [v.control("PAD")]
        self.assertEqual(w.unpack(ids), ["EOS", ("PAD",)])
        self.assertEqual(w.control("EOS"), 257)

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            m.Vocabulary(m.BPE([]), ["a", "a"])
