"""Vocabulary-driven WordPiece inference."""


def segment(word: str, vocab: set[str], limit: int = 100) -> list[str]:
    """Return one unknown marker if any suffix cannot be covered."""
    if limit < 1 or "[UNK]" not in vocab:
        raise ValueError("Provide a positive length cap and [UNK]")
    if len(word) > limit:
        return ["[UNK]"]
    pieces = []
    start = 0
    while start < len(word):
        prefix = "##" if start else ""
        for end in range(len(word), start, -1):
            candidate = prefix + word[start:end]
            if candidate in vocab:
                pieces.append(candidate)
                start = end
                break
        else:
            return ["[UNK]"]
    return pieces
