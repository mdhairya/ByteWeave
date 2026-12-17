import unittest
import wordpiece as m


class Tests(unittest.TestCase):
    def test_greedy(self):
        vocab = {"[UNK]", "p", "play", "##ing"}
        self.assertEqual(m.segment("playing", vocab), ["play", "##ing"])
        self.assertEqual(m.segment("playx", vocab), ["[UNK]"])
        self.assertEqual(m.segment("play", vocab, 3), ["[UNK]"])

    def test_required_marker(self):
        with self.assertRaises(ValueError):
            m.segment("a", set())
