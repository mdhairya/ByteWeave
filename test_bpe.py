import unittest

from bpe import BPE


class TokenTests(unittest.TestCase):
    def test_overlap_and_transfer(self):
        model = BPE.loads(BPE.train('aaaaa', 1).dumps())
        self.assertEqual(model.encode('aaaaa'), [256, 256, 97])
        for text in ['', 'aaaaa', 'aa\U0001f642\x00']:
            self.assertEqual(model.decode(model.encode(text)), text)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            BPE.loads('[[256,1]]')
        with self.assertRaises(ValueError):
            BPE([]).decode([-1])
