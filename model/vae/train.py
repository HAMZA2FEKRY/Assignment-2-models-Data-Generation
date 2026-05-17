"""
vae/train.py
------------
Train Vanilla VAE on date digit vectors.
Uses tf.GradientTape (no model.fit).
Saves weights to vae/weights/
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
from model import VAE, vae_loss

# ── Config ──────────────────────────────────────────────────────────────────
DATA_PATH   = os.path.join(os.path.dirname(__file__), "../../data/data.txt")
WEIGHTS_DIR = os.path.join(os.path.dirname(__file__), "weights")
EPOCHS      = int(os.environ.get("OVERRIDE_EPOCHS", 15))
BATCH_SIZE  = 256
LR          = 1e-3
SEED        = 42

tf.random.set_seed(SEED)
np.random.seed(SEED)


def train() -> None:
    os.makedirs(WEIGHTS_DIR, exist_ok=True)

    train_ds, val_ds, _ = get_tf_dataset(DATA_PATH, batch_size=BATCH_SIZE)
    model     = VAE()
    optimizer = tf.keras.optimizers.Adam(LR)

    train_losses, val_losses = [], []

    for epoch in range(1, EPOCHS + 1):
        # ── Training ──────────────────────────────────────────────────────
        epoch_loss = tf.keras.metrics.Mean()
        for _, dates in train_ds:
            with tf.GradientTape() as tape:
                recon, mean, log_var = model(dates, training=True)
                loss = vae_loss(dates, recon, mean, log_var)
            grads = tape.gradient(loss, model.trainable_variables)
            optimizer.apply_gradients(zip(grads, model.trainable_variables))
            epoch_loss.update_state(loss)

        # ── Validation ────────────────────────────────────────────────────
        val_loss = tf.keras.metrics.Mean()
        for _, dates in val_ds:
            recon, mean, log_var = model(dates, training=False)
            val_loss.update_state(vae_loss(dates, recon, mean, log_var))

        tl, vl = epoch_loss.result().numpy(), val_loss.result().numpy()
        train_losses.append(float(tl))
        val_losses.append(float(vl))
        print(f"[VAE] Epoch {epoch:02d}/{EPOCHS}  train={tl:.4f}  val={vl:.4f}")

    # ── Save weights ──────────────────────────────────────────────────────
    model.save_weights(os.path.join(WEIGHTS_DIR, "vae"))
    with open(os.path.join(WEIGHTS_DIR, "losses.json"), "w") as f:
        json.dump({"train": train_losses, "val": val_losses}, f)

    # ── Loss plot ─────────────────────────────────────────────────────────
    plt.figure()
    plt.plot(train_losses, label="Train")
    plt.plot(val_losses,   label="Val")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("VAE Loss")
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(WEIGHTS_DIR, "loss_curve.png"))
    plt.close()
    print(f"[VAE] Weights saved to {WEIGHTS_DIR}")


if __name__ == "__main__":
    train()
