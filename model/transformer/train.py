"""
transformer/train.py
--------------------
Train Tiny Seq2Seq Transformer for digit-by-digit date generation.
Uses tf.GradientTape — no model.fit().
"""

from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import tensorflow as tf
import numpy as np
import json
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model import DateTransformer, DATE_LEN, DIGIT_VOCAB

# ── Config ──────────────────────────────────────────────────────────────────
DATA_PATH   = os.path.join(os.path.dirname(__file__), "../../data/data.txt")
WEIGHTS_DIR = os.path.join(os.path.dirname(__file__), "weights")
EPOCHS      = int(os.environ.get("OVERRIDE_EPOCHS", 20))
BATCH_SIZE  = 256
LR          = 1e-3
SEED        = 42

tf.random.set_seed(SEED)
np.random.seed(SEED)

# Vocabulary maps (must match tokenizer.py)
DAYS   = ["MON","TUE","WED","THU","FRI","SAT","SUN"]
MONTHS = ["JAN","FEB","MAR","APR","MAY","JUN","JUL","AUG","SEP","OCT","NOV","DEC"]
LEAPS  = ["False","True"]
DECADE_MIN = 180

_LINE_RE = re.compile(
    r"\[(\w+)\]\s+\[(\w+)\]\s+\[(True|False)\]\s+\[(\d+)\]\s+(\d+-\d+-\d+)")


def load_transformer_data(path: str):
    """Parse data.txt into integer index arrays for the Transformer."""
    days, months, leaps, decades, digit_seqs = [], [], [], [], []
    with open(path) as f:
        for line in f:
            m = _LINE_RE.match(line.strip())
            if not m:
                continue
            day, month, leap, decade, date_str = m.groups()
            p = date_str.split("-")
            dd, mm, yyyy = int(p[0]), int(p[1]), int(p[2])
            digits = [
                dd//10, dd%10,
                mm//10, mm%10,
                yyyy//1000, (yyyy%1000)//100, (yyyy%100)//10, yyyy%10
            ]
            days.append(DAYS.index(day))
            months.append(MONTHS.index(month))
            leaps.append(LEAPS.index(leap))
            decades.append(int(decade) - DECADE_MIN)
            digit_seqs.append(digits)
    return (np.array(days,  dtype=np.int32),
            np.array(months,dtype=np.int32),
            np.array(leaps, dtype=np.int32),
            np.array(decades,dtype=np.int32),
            np.array(digit_seqs, dtype=np.int32))


def make_tf_dataset(days, months, leaps, decades, digits,
                    batch_size: int, shuffle: bool = False) -> tf.data.Dataset:
    ds = tf.data.Dataset.from_tensor_slices((days, months, leaps, decades, digits))
    if shuffle:
        ds = ds.shuffle(10_000, seed=SEED)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def train() -> None:
    os.makedirs(WEIGHTS_DIR, exist_ok=True)

    print("[Transformer] Loading data...")
    all_days, all_months, all_leaps, all_decades, all_digits = load_transformer_data(DATA_PATH)
    N = len(all_days)
    idx = np.random.permutation(N)
    all_days, all_months = all_days[idx], all_months[idx]
    all_leaps, all_decades = all_leaps[idx], all_decades[idx]
    all_digits = all_digits[idx]

    n_val  = int(N * 0.1)
    n_test = int(N * 0.1)
    n_train = N - n_val - n_test

    train_ds = make_tf_dataset(all_days[:n_train], all_months[:n_train],
                               all_leaps[:n_train], all_decades[:n_train],
                               all_digits[:n_train], BATCH_SIZE, shuffle=True)
    val_ds   = make_tf_dataset(all_days[n_train:n_train+n_val],
                               all_months[n_train:n_train+n_val],
                               all_leaps[n_train:n_train+n_val],
                               all_decades[n_train:n_train+n_val],
                               all_digits[n_train:n_train+n_val], BATCH_SIZE)

    model     = DateTransformer()
    optimizer = tf.keras.optimizers.Adam(LR)
    loss_fn   = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)

    train_losses, val_losses = [], []

    for epoch in range(1, EPOCHS + 1):
        epoch_loss = tf.keras.metrics.Mean()

        for day_b, month_b, leap_b, decade_b, digit_b in train_ds:
            with tf.GradientTape() as tape:
                logits = model(day_b, month_b, leap_b, decade_b,
                               digit_b, training=True)   # (B, 8, 10)
                loss = loss_fn(digit_b, logits)
            grads = tape.gradient(loss, model.trainable_variables)
            optimizer.apply_gradients(zip(grads, model.trainable_variables))
            epoch_loss.update_state(loss)

        val_loss = tf.keras.metrics.Mean()
        for day_b, month_b, leap_b, decade_b, digit_b in val_ds:
            logits = model(day_b, month_b, leap_b, decade_b,
                           digit_b, training=False)
            val_loss.update_state(loss_fn(digit_b, logits))

        tl, vl = epoch_loss.result().numpy(), val_loss.result().numpy()
        train_losses.append(float(tl))
        val_losses.append(float(vl))
        print(f"[Transformer] Epoch {epoch:02d}/{EPOCHS}  train={tl:.4f}  val={vl:.4f}")

    # ── Save weights ──────────────────────────────────────────────────────
    model.save_weights(os.path.join(WEIGHTS_DIR, "transformer"))
    with open(os.path.join(WEIGHTS_DIR, "losses.json"), "w") as f:
        json.dump({"train": train_losses, "val": val_losses}, f)

    plt.figure()
    plt.plot(train_losses, label="Train")
    plt.plot(val_losses,   label="Val")
    plt.xlabel("Epoch"); plt.ylabel("Cross-entropy Loss")
    plt.title("Transformer Loss"); plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(WEIGHTS_DIR, "loss_curve.png"))
    plt.close()
    print(f"[Transformer] Weights saved to {WEIGHTS_DIR}")


if __name__ == "__main__":
    train()
