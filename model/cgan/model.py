"""
cgan/model.py
-------------
Conditional GAN for date generation.

Generator  : [noise(NOISE_DIM) | cond(62)] → Dense layers → date(8)
Discriminator: [date(8) | cond(62)]        → Dense layers → real/fake score

Both networks receive the condition vector so the GAN learns to generate
dates that satisfy the given conditions.
"""

from __future__ import annotations
import tensorflow as tf
from tensorflow import keras

NOISE_DIM = 32
COND_DIM  = 62
DATE_DIM  = 8


class Generator(keras.Model):
    def __init__(self, noise_dim: int = NOISE_DIM) -> None:
        super().__init__()
        self.noise_dim = noise_dim
        self.dense1 = keras.layers.Dense(256, activation="relu")
        self.bn1    = keras.layers.BatchNormalization()
        self.dense2 = keras.layers.Dense(512, activation="relu")
        self.bn2    = keras.layers.BatchNormalization()
        self.dense3 = keras.layers.Dense(256, activation="relu")
        self.bn3    = keras.layers.BatchNormalization()
        self.dense4 = keras.layers.Dense(128, activation="relu")
        self.out    = keras.layers.Dense(DATE_DIM, activation="sigmoid")

    def call(self, noise: tf.Tensor, cond: tf.Tensor,
             training: bool = False) -> tf.Tensor:
        inp = tf.concat([noise, cond], axis=-1)
        h   = self.bn1(self.dense1(inp), training=training)
        h   = self.bn2(self.dense2(h),   training=training)
        h   = self.bn3(self.dense3(h),   training=training)
        h   = self.dense4(h)
        return self.out(h)

    def generate(self, cond: tf.Tensor, training: bool = False) -> tf.Tensor:
        noise = tf.random.normal((tf.shape(cond)[0], self.noise_dim))
        return self.call(noise, cond, training=training)


class Discriminator(keras.Model):
    def __init__(self) -> None:
        super().__init__()
        self.dense1 = keras.layers.Dense(256, activation="leaky_relu")
        self.drop1  = keras.layers.Dropout(0.3)
        self.dense2 = keras.layers.Dense(128, activation="leaky_relu")
        self.drop2  = keras.layers.Dropout(0.3)
        self.dense3 = keras.layers.Dense(64,  activation="leaky_relu")
        self.drop3  = keras.layers.Dropout(0.3)
        self.out    = keras.layers.Dense(1)   # raw logit

    def call(self, date: tf.Tensor, cond: tf.Tensor,
             training: bool = False) -> tf.Tensor:
        inp = tf.concat([date, cond], axis=-1)
        h   = self.drop1(self.dense1(inp), training=training)
        h   = self.drop2(self.dense2(h),   training=training)
        h   = self.drop3(self.dense3(h),   training=training)
        return self.out(h)


# ── Loss functions ───────────────────────────────────────────────────────────
_bce = keras.losses.BinaryCrossentropy(from_logits=True)

def discriminator_loss(real_logits: tf.Tensor,
                       fake_logits: tf.Tensor) -> tf.Tensor:
    real_loss = _bce(tf.ones_like(real_logits),  real_logits)
    fake_loss = _bce(tf.zeros_like(fake_logits), fake_logits)
    return real_loss + fake_loss


def generator_loss(fake_logits: tf.Tensor) -> tf.Tensor:
    return _bce(tf.ones_like(fake_logits), fake_logits)
