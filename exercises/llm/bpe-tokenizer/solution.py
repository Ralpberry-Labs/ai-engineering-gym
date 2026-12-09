from collections import Counter


def _merge(ids, pair, new_id):
    """Replace every non-overlapping occurrence of `pair`, scanning left to right."""
    a, b = pair
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and ids[i] == a and ids[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def train_bpe(text, num_merges):
    """Learn up to `num_merges` byte-pair merges from `text`.

    Returns a list of (left_id, right_id) pairs. Merge k creates token id 256 + k.
    """
    ids = list(text.encode("utf-8"))
    merges = []
    for k in range(num_merges):
        counts = Counter(zip(ids, ids[1:]))
        if not counts:
            break
        # Highest count wins; on a tie, the smallest pair wins.
        pair = min(counts, key=lambda p: (-counts[p], p))
        if counts[pair] < 2:
            break
        merges.append(pair)
        ids = _merge(ids, pair, 256 + k)
    return merges


def encode(text, merges):
    """Token ids for `text`: UTF-8 bytes, then every merge applied in the order learned."""
    ids = list(text.encode("utf-8"))
    for k, pair in enumerate(merges):
        ids = _merge(ids, pair, 256 + k)
    return ids


def decode(ids, merges):
    """Text for token ids. Invalid UTF-8 becomes U+FFFD instead of raising."""
    vocab = {i: bytes([i]) for i in range(256)}
    for k, (a, b) in enumerate(merges):
        vocab[256 + k] = vocab[a] + vocab[b]
    return b"".join(vocab[i] for i in ids).decode("utf-8", errors="replace")
