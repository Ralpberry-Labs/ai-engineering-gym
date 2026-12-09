import numpy as np


def softmax(x, axis=-1):
    """Probabilities along `axis`. Same shape as x. Never overflows."""
    raise NotImplementedError


def log_softmax(x, axis=-1):
    """log(softmax(x)) along `axis`, finite even when a probability underflows."""
    raise NotImplementedError
