"""
cvae/model.py
-------------
Conditional VAE — conditions are concatenated to the input at both
encoder and decoder, so the latent space is conditioned on the 4 inputs.

Architecture:
    Encoder : [date(8) | cond(62)] → Dense(512) → Dense(256) → z_mean, z_log_var
    Decoder : [z(latent_dim) | cond(62)] → Dense(256) → Dense(512) → date(8)

This is the PRIMARY model used in predict.py by default.
"""

from __future__ import annotations
import tensorflow as tf
from tensorflow import keras

LATENT_DIM = 32
COND_DIM   = 62   # matches tokenizer.COND_DIM
DATE_DIM   = 8    # normalised digit vector


class CVAEEncoder(keras.Model):
    def __init__(self, latent_dim: int = LATENT_DIM) -> None:
        super().__init__()
        self.dense1    = keras.layers.Dense(512, activation="relu")
        self.dense2    = keras.layers.Dense(256, activation="relu")
        self.dense3    = keras.layers.Dense(128, activation="relu")
        self.z_mean    = keras.layers.Dense(latent_dim)
        self.z_log_var = keras.layers.Dense(latent_dim)

    def call(self, x: tf.Tensor, cond: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        inp = tf.concat([x, cond], axis=-1)   # (B, 8+62)
        h   = self.dense1(inp)
        h   = self.dense2(h)
        h   = self.dense3(h)
        return self.z_mean(h), self.z_log_var(h)


class CVAEDecoder(keras.Model):
    def __init__(self, latent_dim: int = LATENT_DIM) -> None:
        super().__init__()
        self.dense1 = keras.layers.Dense(128, activation="relu")
        self.dense2 = keras.layers.Dense(256, activation="relu")
        self.dense3 = keras.layers.Dense(512, activation="relu")
        self.out    = keras.layers.Dense(DATE_DIM, activation="sigmoid")

    def call(self, z: tf.Tensor, cond: tf.Tensor) -> tf.Tensor:
        inp = tf.concat([z, cond], axis=-1)   # (B, latent+62)
        h   = self.dense1(inp)
        h   = self.dense2(h)
        h   = self.dense3(h)
        return self.out(h)


class CVAE(keras.Model):
    def __init__(self, latent_dim: int = LATENT_DIM) -> None:
        super().__init__()
        self.encoder    = CVAEEncoder(latent_dim)
        self.decoder    = CVAEDecoder(latent_dim)
        self.latent_dim = latent_dim

    def reparameterise(self, mean: tf.Tensor, log_var: tf.Tensor) -> tf.Tensor:
        eps = tf.random.normal(shape=tf.shape(mean))
        return mean + tf.exp(0.5 * log_var) * eps

    def call(self, x: tf.Tensor, cond: tf.Tensor
             ) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
        mean, log_var = self.encoder(x, cond)
        z     = self.reparameterise(mean, log_var)
        recon = self.decoder(z, cond)
        return recon, mean, log_var

    def generate(self, cond: tf.Tensor, n_samples: int = 1) -> tf.Tensor:
        """Sample n_samples dates for each condition row."""
        # cond: (B, 62)  → repeat for n_samples
        cond_rep = tf.repeat(cond, repeats=n_samples, axis=0)
        z = tf.random.normal((tf.shape(cond_rep)[0], self.latent_dim))
        return self.decoder(z, cond_rep)   # (B*n_samples, 8)


def cvae_loss(x: tf.Tensor, recon: tf.Tensor,
              mean: tf.Tensor, log_var: tf.Tensor,
              beta: float = 1.0) -> tf.Tensor:
    recon_loss = tf.reduce_mean(tf.reduce_sum(
        keras.losses.binary_crossentropy(x, recon), axis=-1))
    kl_loss = -0.5 * tf.reduce_mean(
        tf.reduce_sum(1 + log_var - tf.square(mean) - tf.exp(log_var), axis=1))
    return recon_loss + beta * kl_loss
