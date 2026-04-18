"""
RNN Sentiment Analysis - Model Architecture
Project: IMDB Movie Review Sentiment Analysis using LSTM
Author: Syed Aoun Haider
"""

import tensorflow as tf
from tensorflow.keras import layers, models, regularizers


def build_rnn_model(
    vocab_size: int = 20000,
    embed_dim: int = 128,
    lstm_units: int = 128,
    num_classes: int = 1,
    dropout_rate: float = 0.4,
    max_len: int = 300
):
    """
    Build a Bidirectional LSTM model for binary sentiment classification.

    Architecture:
        Embedding -> SpatialDropout1D
        -> BiLSTM(128) -> Dropout
        -> BiLSTM(64)  -> Dropout
        -> Dense(64, relu) -> Dropout
        -> Dense(1, sigmoid)

    Args:
        vocab_size   (int)  : Vocabulary size. Default 20000.
        embed_dim    (int)  : Embedding dimension. Default 128.
        lstm_units   (int)  : LSTM units in first layer. Default 128.
        num_classes  (int)  : Output neurons (1 for binary). Default 1.
        dropout_rate (float): Dropout rate. Default 0.4.
        max_len      (int)  : Maximum sequence length. Default 300.

    Returns:
        tf.keras.Model: Compiled Bidirectional LSTM model.
    """
    inputs = layers.Input(shape=(max_len,), name='token_ids')

    # ── Embedding
    x = layers.Embedding(
        input_dim=vocab_size,
        output_dim=embed_dim,
        input_length=max_len,
        name='word_embedding'
    )(inputs)
    x = layers.SpatialDropout1D(0.2)(x)

    # ── Bidirectional LSTM Block 1
    x = layers.Bidirectional(
        layers.LSTM(lstm_units, return_sequences=True,
                    recurrent_dropout=0.1,
                    kernel_regularizer=regularizers.l2(1e-4)),
        name='biLSTM_1'
    )(x)
    x = layers.Dropout(dropout_rate)(x)

    # ── Bidirectional LSTM Block 2
    x = layers.Bidirectional(
        layers.LSTM(lstm_units // 2, return_sequences=False,
                    recurrent_dropout=0.1,
                    kernel_regularizer=regularizers.l2(1e-4)),
        name='biLSTM_2'
    )(x)
    x = layers.Dropout(dropout_rate)(x)

    # ── Dense Head
    x = layers.Dense(64, activation='relu',
                      kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)

    outputs = layers.Dense(num_classes, activation='sigmoid', name='output')(x)

    model = models.Model(inputs=inputs, outputs=outputs, name='BiLSTM_Sentiment')
    return model


def compile_model(model, learning_rate: float = 1e-3):
    """Compile with Adam optimizer and binary crossentropy loss."""
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss='binary_crossentropy',
        metrics=[
            'accuracy',
            tf.keras.metrics.AUC(name='auc'),
            tf.keras.metrics.Precision(name='precision'),
            tf.keras.metrics.Recall(name='recall')
        ]
    )
    return model


def get_callbacks(checkpoint_path='checkpoints/best_rnn_model.h5'):
    """Return EarlyStopping, ReduceLROnPlateau, ModelCheckpoint callbacks."""
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor='val_auc', patience=8, mode='max',
            restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=4,
            min_lr=1e-6, verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_path, monitor='val_auc',
            mode='max', save_best_only=True, verbose=1
        ),
    ]


if __name__ == '__main__':
    model = build_rnn_model()
    compile_model(model)
    model.summary()
