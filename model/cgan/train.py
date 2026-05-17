"""
cgan/train.py
-------------
Train Conditional GAN with separate GradientTape calls
for Generator and Discriminator.
No model.fit() used.
"""

from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import tensorflow as tf
import numpy as np
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dataset import get_tf_dataset
from model import Generator, Discriminator, generator_loss, discriminator_loss, NOISE_DIM

# ── Config ──────────────────────────────────────────────────────────────────
DATA_PATH   = os.path.join(os.path.dirname(__file__), "../../data/data.txt")
WEIGHTS_DIR = os.path.join(os.path.dirname(__file__), "weights")
EPOCHS      = int(os.environ.get("OVERRIDE_EPOCHS", 25))
BATCH_SIZE  = 256
LR_G        = 1e-4
LR_D        = 2e-4    # discriminator slightly higher LR is common practice
SEED        = 42

tf.random.set_seed(SEED)
np.random.seed(SEED)


def train() -> None:
    os.makedirs(WEIGHTS_DIR, exist_ok=True)

    train_ds, val_ds, _ = get_tf_dataset(DATA_PATH, batch_size=BATCH_SIZE)
    generator     = Generator()
    discriminator = Discriminator()
    opt_g = tf.keras.optimizers.Adam(LR_G, beta_1=0.5)
    opt_d = tf.keras.optimizers.Adam(LR_D, beta_1=0.5)

    g_losses, d_losses = [], []

    for epoch in range(1, EPOCHS + 1):
        g_metric = tf.keras.metrics.Mean()
        d_metric = tf.keras.metrics.Mean()

        for cond, real_dates in train_ds:
            noise = tf.random.normal((tf.shape(cond)[0], NOISE_DIM))

            # ── Train Discriminator ────────────────────────────────────────
            with tf.GradientTape() as tape_d:
                fake_dates  = generator(noise, cond, training=True)
                real_logits = discriminator(real_dates, cond, training=True)
                fake_logits = discriminator(fake_dates, cond, training=True)
                d_loss      = discriminator_loss(real_logits, fake_logits)
            grads_d = tape_d.gradient(d_loss, discriminator.trainable_variables)
            opt_d.apply_gradients(zip(grads_d, discriminator.trainable_variables))

            # ── Train Generator ────────────────────────────────────────────
            noise = tf.random.normal((tf.shape(cond)[0], NOISE_DIM))
            with tf.GradientTape() as tape_g:
                fake_dates  = generator(noise, cond, training=True)
                fake_logits = discriminator(fake_dates, cond, training=True)
                g_loss      = generator_loss(fake_logits)
            grads_g = tape_g.gradient(g_loss, generator.trainable_variables)
            opt_g.apply_gradients(zip(grads_g, generator.trainable_variables))

            g_metric.update_state(g_loss)
            d_metric.update_state(d_loss)

        gl = g_metric.result().numpy()
        dl = d_metric.result().numpy()
        g_losses.append(float(gl))
        d_losses.append(float(dl))
        print(f"[cGAN] Epoch {epoch:02d}/{EPOCHS}  G={gl:.4f}  D={dl:.4f}")

    # ── Save weights ──────────────────────────────────────────────────────
    generator.save_weights(os.path.join(WEIGHTS_DIR, "generator"))
    discriminator.save_weights(os.path.join(WEIGHTS_DIR, "discriminator"))
    with open(os.path.join(WEIGHTS_DIR, "losses.json"), "w") as f:
        json.dump({"generator": g_losses, "discriminator": d_losses}, f)

    # ── Loss plot ─────────────────────────────────────────────────────────
    plt.figure()
    plt.plot(g_losses, label="Generator")
    plt.plot(d_losses, label="Discriminator")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("cGAN Training Loss")
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(WEIGHTS_DIR, "loss_curve.png"))
    plt.close()
    print(f"[cGAN] Weights saved to {WEIGHTS_DIR}")


if __name__ == "__main__":
    train()
