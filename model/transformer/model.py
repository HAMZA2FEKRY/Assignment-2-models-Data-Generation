"""
transformer/model.py
--------------------
Tiny Seq2Seq Transformer for conditional date generation.

Framing:
    - Encoder input : condition tokens  [DAY, MONTH, LEAP, DECADE]  → 4 tokens
    - Decoder output: date digits token by token  [d1,d2,d3,...,d8]  → 8 steps
    - Each condition token is a learnable embedding (categorical).
    - Each output token is one digit 0-9 (classification over 10 classes).

Why token-by-token?
    The assignment hint says: "think about what are easier tokens to figure out
    given the input conditions, digit by digit in the date."
    This architecture directly follows that hint.

Vocabulary:
    Encoder tokens:
        0-6   : day  (MON..SUN)
        7-18  : month (JAN..DEC)
        19-20 : leap (False, True)
        21-61 : decade (180..220)
    Decoder tokens:
        0-9   : digits 0-9
        10    : <START> token
"""

from __future__ import annotations
import tensorflow as tf
from tensorflow import keras

# Vocabulary sizes
DAY_VOCAB    = 7
MONTH_VOCAB  = 12
LEAP_VOCAB   = 2
DECADE_VOCAB = 41
DIGIT_VOCAB  = 10   # 0-9
START_TOKEN  = 10
DATE_LEN     = 8    # number of output digits

EMBED_DIM  = 64
NUM_HEADS  = 4
FF_DIM     = 128
NUM_LAYERS = 2
DROPOUT    = 0.1


def positional_encoding(length: int, depth: int) -> tf.Tensor:
    positions = tf.range(length, dtype=tf.float32)[:, tf.newaxis]
    depths    = tf.range(depth,  dtype=tf.float32)[tf.newaxis, :]
    angle_rates = 1 / tf.pow(10000.0, (2 * (depths // 2)) / tf.cast(depth, tf.float32))
    angle_rads  = positions * angle_rates
    sin_enc = tf.math.sin(angle_rads[:, 0::2])
    cos_enc = tf.math.cos(angle_rads[:, 1::2])
    pos_enc = tf.concat([sin_enc, cos_enc], axis=-1)[:, :depth]
    return tf.cast(pos_enc, tf.float32)


class TransformerEncoderLayer(keras.layers.Layer):
    def __init__(self, embed_dim: int, num_heads: int, ff_dim: int,
                 dropout: float = 0.1) -> None:
        super().__init__()
        self.attn  = keras.layers.MultiHeadAttention(num_heads, embed_dim // num_heads)
        self.ff1   = keras.layers.Dense(ff_dim,    activation="relu")
        self.ff2   = keras.layers.Dense(embed_dim)
        self.norm1 = keras.layers.LayerNormalization(epsilon=1e-6)
        self.norm2 = keras.layers.LayerNormalization(epsilon=1e-6)
        self.drop1 = keras.layers.Dropout(dropout)
        self.drop2 = keras.layers.Dropout(dropout)

    def call(self, x: tf.Tensor, training: bool = False) -> tf.Tensor:
        attn_out = self.attn(x, x, training=training)
        x = self.norm1(x + self.drop1(attn_out, training=training))
        ff_out = self.ff2(self.ff1(x))
        return self.norm2(x + self.drop2(ff_out, training=training))


class TransformerDecoderLayer(keras.layers.Layer):
    def __init__(self, embed_dim: int, num_heads: int, ff_dim: int,
                 dropout: float = 0.1) -> None:
        super().__init__()
        self.self_attn  = keras.layers.MultiHeadAttention(num_heads, embed_dim // num_heads)
        self.cross_attn = keras.layers.MultiHeadAttention(num_heads, embed_dim // num_heads)
        self.ff1   = keras.layers.Dense(ff_dim,    activation="relu")
        self.ff2   = keras.layers.Dense(embed_dim)
        self.norm1 = keras.layers.LayerNormalization(epsilon=1e-6)
        self.norm2 = keras.layers.LayerNormalization(epsilon=1e-6)
        self.norm3 = keras.layers.LayerNormalization(epsilon=1e-6)
        self.drop1 = keras.layers.Dropout(dropout)
        self.drop2 = keras.layers.Dropout(dropout)
        self.drop3 = keras.layers.Dropout(dropout)

    def call(self, x: tf.Tensor, enc_out: tf.Tensor,
             training: bool = False) -> tf.Tensor:
        # Causal self-attention
        seq_len = tf.shape(x)[1]
        causal_mask = 1 - tf.linalg.band_part(
            tf.ones((seq_len, seq_len)), -1, 0)
        causal_mask = tf.cast(causal_mask[tf.newaxis, tf.newaxis, :, :], tf.bool)

        attn1 = self.self_attn(x, x, attention_mask=~causal_mask,
                               training=training)
        x = self.norm1(x + self.drop1(attn1, training=training))
        attn2 = self.cross_attn(x, enc_out, training=training)
        x = self.norm2(x + self.drop2(attn2, training=training))
        ff_out = self.ff2(self.ff1(x))
        return self.norm3(x + self.drop3(ff_out, training=training))


class DateTransformer(keras.Model):
    """
    Encoder: embeds 4 condition tokens and passes through transformer layers.
    Decoder: autoregressively generates 8 digit tokens given encoder output.
    """
    def __init__(self) -> None:
        super().__init__()
        # Condition embeddings (one per condition type)
        self.day_emb    = keras.layers.Embedding(DAY_VOCAB,    EMBED_DIM)
        self.month_emb  = keras.layers.Embedding(MONTH_VOCAB,  EMBED_DIM)
        self.leap_emb   = keras.layers.Embedding(LEAP_VOCAB,   EMBED_DIM)
        self.decade_emb = keras.layers.Embedding(DECADE_VOCAB, EMBED_DIM)

        # Digit embedding for decoder (digits 0-9 + start token 10)
        self.digit_emb  = keras.layers.Embedding(DIGIT_VOCAB + 1, EMBED_DIM)

        # Positional encoding
        self.pos_enc_enc = positional_encoding(4,        EMBED_DIM)
        self.pos_enc_dec = positional_encoding(DATE_LEN, EMBED_DIM)

        # Encoder layers
        self.enc_layers = [
            TransformerEncoderLayer(EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT)
            for _ in range(NUM_LAYERS)
        ]
        # Decoder layers
        self.dec_layers = [
            TransformerDecoderLayer(EMBED_DIM, NUM_HEADS, FF_DIM, DROPOUT)
            for _ in range(NUM_LAYERS)
        ]

        self.final_layer = keras.layers.Dense(DIGIT_VOCAB)  # logits over 0-9

    def encode(self, day_idx: tf.Tensor, month_idx: tf.Tensor,
               leap_idx: tf.Tensor, decade_idx: tf.Tensor,
               training: bool = False) -> tf.Tensor:
        """Embed 4 condition tokens → encoder output (B, 4, EMBED_DIM)."""
        tokens = tf.stack([
            self.day_emb(day_idx),
            self.month_emb(month_idx),
            self.leap_emb(leap_idx),
            self.decade_emb(decade_idx),
        ], axis=1)                              # (B, 4, EMBED_DIM)
        tokens = tokens + self.pos_enc_enc      # positional encoding
        for layer in self.enc_layers:
            tokens = layer(tokens, training=training)
        return tokens                            # (B, 4, EMBED_DIM)

    def call(self, day_idx: tf.Tensor, month_idx: tf.Tensor,
             leap_idx: tf.Tensor, decade_idx: tf.Tensor,
             target_digits: tf.Tensor, training: bool = False) -> tf.Tensor:
        """
        Teacher-forcing forward pass.
        target_digits: (B, 8)  int  — the ground truth digit sequence
        Returns logits (B, 8, 10).
        """
        enc_out = self.encode(day_idx, month_idx, leap_idx, decade_idx, training)

        # Prepend <START> token to target sequence (shift right)
        batch_size = tf.shape(target_digits)[0]
        start = tf.fill([batch_size, 1], START_TOKEN)
        dec_input = tf.concat([start, target_digits[:, :-1]], axis=1)  # (B,8)

        x = self.digit_emb(dec_input)          # (B, 8, EMBED_DIM)
        x = x + self.pos_enc_dec
        for layer in self.dec_layers:
            x = layer(x, enc_out, training=training)
        return self.final_layer(x)              # (B, 8, 10)  logits

    def generate(self, day_idx: tf.Tensor, month_idx: tf.Tensor,
                 leap_idx: tf.Tensor, decade_idx: tf.Tensor) -> tf.Tensor:
        """
        Autoregressive inference (no teacher forcing).
        Returns predicted digit sequence (B, 8).
        """
        enc_out    = self.encode(day_idx, month_idx, leap_idx, decade_idx)
        batch_size = tf.shape(day_idx)[0]
        generated  = tf.fill([batch_size, 1], START_TOKEN)  # (B, 1)

        for _ in range(DATE_LEN):
            x = self.digit_emb(generated)
            x = x + self.pos_enc_dec[:tf.shape(generated)[1]]
            dec_out = x
            for layer in self.dec_layers:
                dec_out = layer(dec_out, enc_out, training=False)
            logits    = self.final_layer(dec_out)   # (B, t, 10)
            next_tok  = tf.argmax(logits[:, -1, :], axis=-1, output_type=tf.int32)
            next_tok  = next_tok[:, tf.newaxis]     # (B, 1)
            generated = tf.concat([generated, next_tok], axis=1)

        return generated[:, 1:]   # strip <START>, shape (B, 8)
