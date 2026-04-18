"""
Unit Tests - RNN Sentiment Analysis
Author: Syed Aoun Haider
Run: pytest tests/test_model.py -v
"""

import pytest
import numpy as np
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from model import build_rnn_model, compile_model
from preprocess import encode_custom_review, decode_review


VOCAB_SIZE = 20000
MAX_LEN    = 300


class TestRNNModel:

    def test_output_shape(self):
        """Model output should be (batch, 1) for binary classification."""
        model = build_rnn_model(vocab_size=VOCAB_SIZE, max_len=MAX_LEN)
        dummy = np.random.randint(0, VOCAB_SIZE, size=(4, MAX_LEN))
        output = model.predict(dummy, verbose=0)
        assert output.shape == (4, 1), f"Expected (4,1), got {output.shape}"

    def test_output_range_sigmoid(self):
        """Sigmoid output should be in [0, 1]."""
        model = build_rnn_model(vocab_size=VOCAB_SIZE, max_len=MAX_LEN)
        dummy = np.random.randint(0, VOCAB_SIZE, size=(8, MAX_LEN))
        output = model.predict(dummy, verbose=0)
        assert (output >= 0).all() and (output <= 1).all()

    def test_compile_without_error(self):
        """Model should compile without exceptions."""
        model  = build_rnn_model(vocab_size=VOCAB_SIZE, max_len=MAX_LEN)
        compiled = compile_model(model)
        assert compiled.optimizer is not None

    def test_no_nan_output(self):
        """Model output must not contain NaN values."""
        model = build_rnn_model(vocab_size=VOCAB_SIZE, max_len=MAX_LEN)
        dummy = np.random.randint(0, VOCAB_SIZE, size=(4, MAX_LEN))
        output = model.predict(dummy, verbose=0)
        assert not np.isnan(output).any()

    def test_trainable_params_positive(self):
        """Model must have trainable parameters > 0."""
        model = build_rnn_model(vocab_size=VOCAB_SIZE, max_len=MAX_LEN)
        assert model.count_params() > 0

    def test_contains_lstm_layers(self):
        """Model must contain LSTM (Bidirectional) layers."""
        model = build_rnn_model(vocab_size=VOCAB_SIZE, max_len=MAX_LEN)
        layer_types = [type(l).__name__ for l in model.layers]
        assert 'Bidirectional' in layer_types

    def test_encode_custom_review_shape(self):
        """Encoded custom review should have shape (1, MAX_LEN)."""
        word_index = {'great': 1, 'movie': 2, 'loved': 3, 'it': 4}
        encoded = encode_custom_review("great movie loved it", word_index, max_len=MAX_LEN)
        assert encoded.shape == (1, MAX_LEN)

    def test_deterministic_output(self):
        """Model should produce consistent output for same input (no random layers active)."""
        model = build_rnn_model(vocab_size=VOCAB_SIZE, max_len=MAX_LEN)
        dummy = np.random.randint(0, VOCAB_SIZE, size=(2, MAX_LEN))
        out1 = model(dummy, training=False).numpy()
        out2 = model(dummy, training=False).numpy()
        np.testing.assert_allclose(out1, out2, atol=1e-5)
