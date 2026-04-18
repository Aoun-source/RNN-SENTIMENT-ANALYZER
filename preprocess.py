"""
RNN Sentiment Analysis - Data Preprocessing
Author: Syed Aoun Haider
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences


VOCAB_SIZE = 20000
MAX_LEN    = 300
PAD_TYPE   = 'post'
TRUNC_TYPE = 'post'


def load_and_preprocess(vocab_size: int = VOCAB_SIZE, max_len: int = MAX_LEN):
    """
    Load IMDB dataset and pad sequences to fixed length.

    Args:
        vocab_size (int): Number of most-frequent words to keep.
        max_len    (int): Max sequence length (pad/truncate to this).

    Returns:
        Tuple of (X_train, y_train, X_test, y_test, word_index)
    """
    print(f"Loading IMDB dataset (vocab_size={vocab_size}, max_len={max_len})...")
    (X_train, y_train), (X_test, y_test) = imdb.load_data(num_words=vocab_size)

    print(f"  Train samples : {len(X_train)}")
    print(f"  Test  samples : {len(X_test)}")
    print(f"  Avg review len: {np.mean([len(x) for x in X_train]):.0f} tokens")

    X_train = pad_sequences(X_train, maxlen=max_len,
                             padding=PAD_TYPE, truncating=TRUNC_TYPE)
    X_test  = pad_sequences(X_test,  maxlen=max_len,
                             padding=PAD_TYPE, truncating=TRUNC_TYPE)

    y_train = np.array(y_train, dtype='float32')
    y_test  = np.array(y_test,  dtype='float32')

    print(f"  X_train shape : {X_train.shape}")
    print(f"  X_test  shape : {X_test.shape}")

    word_index = imdb.get_word_index()
    return X_train, y_train, X_test, y_test, word_index


def decode_review(sequence, word_index: dict) -> str:
    """
    Decode a tokenized review sequence back to human-readable text.

    Args:
        sequence   : List of token indices.
        word_index : IMDB word-to-index mapping.

    Returns:
        str: Decoded review text.
    """
    reverse_index = {v + 3: k for k, v in word_index.items()}
    reverse_index[0] = '<PAD>'
    reverse_index[1] = '<START>'
    reverse_index[2] = '<UNK>'
    return ' '.join([reverse_index.get(i, '<UNK>') for i in sequence if i != 0])


def encode_custom_review(text: str, word_index: dict, max_len: int = MAX_LEN):
    """
    Tokenize and pad a raw user-provided review string.

    Args:
        text       : Raw review text.
        word_index : IMDB word-to-index mapping.
        max_len    : Sequence length for padding.

    Returns:
        np.ndarray: Padded token array of shape (1, max_len).
    """
    tokens = [word_index.get(w.lower(), 2) + 3 for w in text.split()]
    tokens = [min(t, VOCAB_SIZE - 1) for t in tokens]  # clip OOV indices
    padded = pad_sequences([tokens], maxlen=max_len,
                            padding=PAD_TYPE, truncating=TRUNC_TYPE)
    return padded
