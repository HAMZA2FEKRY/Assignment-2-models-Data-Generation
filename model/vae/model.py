"""
vae/model.py
------------
Vanilla VAE (no conditioning).
Learns the distribution of date digit vectors.
At inference: given conditions, we generate many samples and pick
the one whose decoded date best matches the conditions.
This demonstrates the baseline generative capability.
"""

from __future__ import annotations
import tensorflow as tf
from tensorflow import keras
import numpy as np

LATENT_DIM = 32


class Encoder(keras.Model):
    def __init__(self, latent_dim: int = LATENT_DIM) -> None:
        super().__init__()
        self.dense1  = keras.layers.Dense(128, activation="relu")
        self.dense2  = keras.layers.Dense(64,  activation="relu")
        self.z_mean  = keras.layers.Dense(latent_dim)
        self.z_log_var = keras.layers.Dense(latent_dim)

    def call(self, x: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        h = self.dense2(self.dense1(x))
        return self.z_mean(h), self.z_log_var(h)


class Decoder(keras.Model):
    def __init__(self, output_dim: int = 8) -> None:
        super().__init__()
        self.dense1 = keras.layers.Dense(64,  activation="relu")
        self.dense2 = keras.layers.Dense(128, activation="relu")
        self.out    = keras.layers.Dense(output_dim, activation="sigmoid")

    def call(self, z: tf.Tensor) -> tf.Tensor:
        return self.out(self.dense2(self.dense1(z)))


class VAE(keras.Model):
    def __init__(self, latent_dim: int = LATENT_DIM) -> None:
        super().__init__()
        self.encoder = Encoder(latent_dim)
        self.decoder = Decoder()
        self.latent_dim = latent_dim

    def reparameterise(self, mean: tf.Tensor, log_var: tf.Tensor) -> tf.Tensor:
        eps = tf.random.normal(shape=tf.shape(mean))
        return mean + tf.exp(0.5 * log_var) * eps

    def call(self, x: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
        mean, log_var = self.encoder(x)
        z = self.reparameterise(mean, log_var)
        recon = self.decoder(z)
        return recon, mean, log_var

    def sample(self, n: int = 1) -> tf.Tensor:
        z = tf.random.normal((n, self.latent_dim))
        return self.decoder(z)


def vae_loss(x: tf.Tensor, recon: tf.Tensor,
             mean: tf.Tensor, log_var: tf.Tensor) -> tf.Tensor:
    recon_loss = tf.reduce_mean(tf.reduce_sum(
        keras.losses.binary_crossentropy(x, recon), axis=-1))
    kl_loss = -0.5 * tf.reduce_mean(
        tf.reduce_sum(1 + log_var - tf.square(mean) - tf.exp(log_var), axis=1))
    return recon_loss + kl_loss
