DEFAULT_SEPARATORS = ("\n\n", "\n", ". ", " ", "")


def fixed_size_chunks(tokens: list, chunk_size: int, overlap: int) -> list[list]:
    """Fixed-size windows of `chunk_size` tokens; each starts `chunk_size - overlap`
    after the previous one, so neighbours share `overlap` tokens."""
    stride = chunk_size - overlap
    chunks = []
    for start in range(0, len(tokens), stride):
        chunks.append(tokens[start : start + chunk_size])
        if start + chunk_size >= len(tokens):  # this chunk reached the end, stop
            break
    return chunks


def _split_keep_separator(text: str, sep: str) -> list[str]:
    """Split on `sep`, keeping it at the END of each piece so "".join(pieces) == text."""
    if sep == "":
        return list(text)  # split into characters
    parts = text.split(sep)
    pieces = [p + sep for p in parts[:-1]]
    if parts[-1]:  # text ending with sep leaves an empty last part, drop it e.g ["chunk",""], drop the empty part
        pieces.append(parts[-1])
    return pieces


def recursive_split(
    text: str, chunk_size: int, separators: tuple[str, ...] = DEFAULT_SEPARATORS
) -> list[str]:
    """Recursive character splitting (no overlap): split on the coarsest separator
    present, greedily merge pieces up to `chunk_size`, and re-split any single piece
    that is still too long using the remaining (finer) separators."""
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    # first separator that actually occurs in the text ("" always matches)
    for idx, sep in enumerate(separators):
        if sep == "" or sep in text:
            break
    else:
        # no separator applies at all: hard cut every chunk_size characters
        # fallback for cases where text has unrecognized separators
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

    remaining = separators[idx + 1 :]
    pieces = _split_keep_separator(text, sep)

    chunks = []
    current = ""
    for piece in pieces:
        if len(piece) > chunk_size:
            # too long even on its own: flush what we have, then recurse on this piece
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(recursive_split(piece, chunk_size, remaining))
        elif len(current) + len(piece) <= chunk_size:
            current += piece  # still fits, keep merging
        else:
            chunks.append(current)
            current = piece
    if current:
        chunks.append(current)
    return chunks
