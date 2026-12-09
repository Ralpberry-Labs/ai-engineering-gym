def train_bpe(text, num_merges):
    """Learn up to `num_merges` byte-pair merges from `text`.

    Returns a list of (left_id, right_id) pairs. Merge k creates token id 256 + k.
    """
    raise NotImplementedError


def encode(text, merges):
    """Token ids for `text`: UTF-8 bytes, then every merge applied in the order learned."""
    raise NotImplementedError


def decode(ids, merges):
    """Text for token ids. Invalid UTF-8 becomes U+FFFD instead of raising."""
    raise NotImplementedError
