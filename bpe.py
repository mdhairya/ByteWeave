"""Greedy byte pair encoding with implicit IDs 0 through 255."""
from collections import Counter
from itertools import pairwise
import json

Pair = tuple[int, int]


def merge(ids: list[int], pair: Pair, token: int) -> list[int]:
    """Replace disjoint matches from left to right."""
    result = []
    i = 0
    while i < len(ids):
        if ids[i] == pair[0] and i + 1 < len(ids) and ids[i+1] == pair[1]:
            result.append(token)
            i += 2
        else:
            result.append(ids[i])
            i += 1
    return result


class BPE:
    """Store a ranked list of merges as the entire model."""

    def __init__(self, pairs: list[Pair]):
        self.pairs = tuple(map(tuple, pairs))
        for limit, pair in enumerate(self.pairs, 256):
            if len(pair) != 2 or any(type(x) != int or not 0 <= x < limit for x in pair):
                raise ValueError("Invalid merge reference")

    @classmethod
    def train(cls, text: str, steps: int) -> "BPE":
        """Break frequency ties by first occurrence."""
        if steps < 0:
            raise ValueError("Negative merge budget")
        ids = list(text.encode())
        pairs = []
        for token in range(256, 256 + steps):
            counts = Counter(pairwise(ids))
            if not counts:
                break
            pair, count = counts.most_common(1)[0]
            if count < 2:
                break
            pairs.append(pair)
            ids = merge(ids, pair, token)
        return cls(pairs)

    def encode(self, text: str) -> list[int]:
        """Replay training ranks on UTF-8 bytes."""
        ids = list(text.encode())
        for token, pair in enumerate(self.pairs, 256):
            ids = merge(ids, pair, token)
        return ids

    def decode(self, ids: list[int]) -> str:
        """Expand the merge tree without recursive calls."""
        stack = ids[::-1]
        data = bytearray()
        while stack:
            x = stack.pop()
            if not 0 <= x < 256 + len(self.pairs):
                raise ValueError("Unknown token")
            if x < 256:
                data.append(x)
            else:
                stack.extend(reversed(self.pairs[x - 256]))
        return data.decode()

    def dumps(self) -> str:
        """Serialize merge ranks as JSON."""
        return json.dumps(self.pairs)

    @classmethod
    def loads(cls, data: str) -> "BPE":
        """Restore a trusted model."""
        return cls(json.loads(data))
