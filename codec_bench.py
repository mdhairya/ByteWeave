"""Run python codec_bench.py for a local CPU comparison."""
from time import perf_counter

from bpe import BPE


def measure(model: BPE, text: str, repeats: int = 10) -> dict[str, float]:
    """Report UTF-8 input bytes per second and bytes per token."""
    if not text or repeats < 1:
        raise ValueError("Provide text and a positive repeat count")
    size = len(text.encode())
    encode = decode = 0.0
    for _ in range(repeats):
        start = perf_counter()
        ids = model.encode(text)
        middle = perf_counter()
        restored = model.decode(ids)
        end = perf_counter()
        if restored != text:
            raise ValueError("Lossy codec")
        encode += middle - start
        decode += end - middle
    return {"encode_Bps": size * repeats / encode,
            "decode_Bps": size * repeats / decode,
            "bytes_per_token": size / len(ids)}


if __name__ == "__main__":
    sample = "banana \u03bb\n" * 100
    for budget in (0, 4, 8):
        print(budget, measure(BPE.train(sample, budget), sample))
