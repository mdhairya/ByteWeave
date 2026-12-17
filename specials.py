"""Separate literal BPE input from control signals."""
import json

from bpe import BPE


class Vocabulary:
    """Attach a stable ordered control namespace to a BPE."""

    def __init__(self, model: BPE, names: list[str]):
        if not isinstance(names, list) or not all(isinstance(n, str) and n for n in names):
            raise ValueError("Expected nonempty control names")
        if len(set(names)) != len(names):
            raise ValueError("Duplicate control")
        self.model = model
        self.names = tuple(names)
        self.offset = 256 + len(model.pairs)

    def control(self, name: str) -> int:
        """Look up a reserved ID."""
        return self.offset + self.names.index(name)

    def unpack(self, ids: list[int]) -> list[str | tuple[str]]:
        """Represent controls as tuples and literal spans as strings."""
        result = []
        span = []
        for token in ids:
            if token < self.offset:
                span.append(token)
                continue
            if token >= self.offset + len(self.names):
                raise ValueError("Unknown control")
            if span:
                result.append(self.model.decode(span))
                span.clear()
            result.append((self.names[token - self.offset],))
        if span:
            result.append(self.model.decode(span))
        return result

    def dumps(self) -> str:
        """Serialize ranks and controls together."""
        return json.dumps([self.model.pairs, self.names])

    @classmethod
    def loads(cls, data: str) -> "Vocabulary":
        """Restore a trusted vocabulary."""
        pairs, names = json.loads(data)
        return cls(BPE(pairs), names)
