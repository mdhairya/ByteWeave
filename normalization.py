"""Opt-in Unicode preprocessing without changing raw BPE."""
from dataclasses import dataclass
from unicodedata import normalize

from bpe import BPE


@dataclass(frozen=True)
class Policy:
    """Use NFC for canonical or NFKC for compatibility equivalence."""
    form: str = "NFC"
    fold: bool = False

    def apply(self, text: str) -> str:
        """Normalize before encoding UTF-8."""
        if self.form not in ("NFC", "NFKC"):
            raise ValueError("Expected NFC or NFKC")
        text = normalize(self.form, text)
        return normalize(self.form, text.casefold()) if self.fold else text

    def train(self, text: str, steps: int) -> "Encoder":
        """Retain the exact training policy for inference."""
        return Encoder(self, BPE.train(self.apply(text), steps))


@dataclass(frozen=True)
class Encoder:
    policy: Policy
    model: BPE

    def encode(self, text: str) -> list[int]:
        """Encode under the training policy."""
        return self.model.encode(self.policy.apply(text))
