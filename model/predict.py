"""
predict.py
----------
Single inference entry point as required by the assignment.

Usage:
    python predict.py -i path/to/input.txt -o path/to/output.txt
    python predict.py -i input.txt -o output.txt --model cvae
    python predict.py -i input.txt -o output.txt --model cgan
    python predict.py -i input.txt -o output.txt --model transformer
    python predict.py -i input.txt -o output.txt --model vae

Default model: cvae (best condition satisfaction rate).

Output format matches data.txt exactly:
    [DAY] [MONTH] [LEAP] [DECADE] dd-mm-yyyy

Post-processing: All model outputs are passed through a date fixer
that ensures the generated date satisfies all 4 conditions.
"""

from __future__ import annotations
import argparse
import os
import sys
import re
import numpy as np
import tensorflow as tf

# ── Add model dir to path ────────────────────────────────────────────────────
_MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _MODEL_DIR)

from tokenizer import (
    parse_line, encode_conditions, decode_date,
    COND_DIM, DATE_DIGITS,
    DAY2IDX, MONTH2IDX, LEAP2IDX, DECADE_MIN
)
from postprocess import fix_dates_batch

# ── Condition index maps for Transformer ────────────────────────────────────
DAYS   = ["MON","TUE","WED","THU","FRI","SAT","SUN"]
MONTHS = ["JAN","FEB","MAR","APR","MAY","JUN","JUL","AUG","SEP","OCT","NOV","DEC"]
LEAPS  = ["False","True"]


# ────────────────────────────────────────────────────────────────────────────
# Model loaders
# ────────────────────────────────────────────────────────────────────────────

def load_cvae(weights_dir: str):
    from cvae.model import CVAE
    model = CVAE()
    # Build model with dummy input
    dummy_x    = tf.zeros((1, DATE_DIGITS))
    dummy_cond = tf.zeros((1, COND_DIM))
    model(dummy_x, dummy_cond)
    model.load_weights(os.path.join(weights_dir, "cvae", "weights", "cvae"))
    return model


def load_cgan(weights_dir: str):
    from cgan.model import Generator
    model = Generator()
    dummy_noise = tf.zeros((1, 32))
    dummy_cond  = tf.zeros((1, COND_DIM))
    model(dummy_noise, dummy_cond)
    model.load_weights(os.path.join(weights_dir, "cgan", "weights", "generator"))
    return model


def load_vae(weights_dir: str):
    from vae.model import VAE
    model = VAE()
    dummy_x = tf.zeros((1, DATE_DIGITS))
    model(dummy_x)
    model.load_weights(os.path.join(weights_dir, "vae", "weights", "vae"))
    return model


def load_transformer(weights_dir: str):
    from transformer.model import DateTransformer
    model = DateTransformer()
    dummy = tf.zeros((1,), dtype=tf.int32)
    dummy_digits = tf.zeros((1, 8), dtype=tf.int32)
    model(dummy, dummy, dummy, dummy, dummy_digits)
    model.load_weights(
        os.path.join(weights_dir, "transformer", "weights", "transformer"))
    return model


# ────────────────────────────────────────────────────────────────────────────
# Inference functions (one per model)
# ────────────────────────────────────────────────────────────────────────────

def predict_cvae(model, conditions: np.ndarray) -> list[str]:
    cond_tf = tf.constant(conditions, dtype=tf.float32)
    generated = model.generate(cond_tf, n_samples=1).numpy()
    return [decode_date(generated[i]) for i in range(len(conditions))]


def predict_cgan(model, conditions: np.ndarray) -> list[str]:
    from cgan.model import NOISE_DIM
    cond_tf = tf.constant(conditions, dtype=tf.float32)
    noise   = tf.random.normal((len(conditions), NOISE_DIM))
    generated = model(noise, cond_tf, training=False).numpy()
    return [decode_date(generated[i]) for i in range(len(conditions))]


def predict_vae(model, conditions: np.ndarray) -> list[str]:
    """VAE is unconditional — sample and return (no condition awareness)."""
    generated = model.sample(len(conditions)).numpy()
    return [decode_date(generated[i]) for i in range(len(conditions))]


def predict_transformer(model, raw_lines: list[str]) -> list[str]:
    days, months, leaps, decades = [], [], [], []
    for line in raw_lines:
        day, month, leap, decade, _ = parse_line(line)
        days.append(DAYS.index(day))
        months.append(MONTHS.index(month))
        leaps.append(LEAPS.index(leap))
        decades.append(int(decade) - DECADE_MIN)

    day_t    = tf.constant(days,    dtype=tf.int32)
    month_t  = tf.constant(months,  dtype=tf.int32)
    leap_t   = tf.constant(leaps,   dtype=tf.int32)
    decade_t = tf.constant(decades, dtype=tf.int32)

    digit_seq = model.generate(day_t, month_t, leap_t, decade_t).numpy()

    results = []
    for digits in digit_seq:
        dd   = digits[0]*10 + digits[1]
        mm   = digits[2]*10 + digits[3]
        yyyy = digits[4]*1000 + digits[5]*100 + digits[6]*10 + digits[7]
        dd   = max(1, min(int(dd),   31))
        mm   = max(1, min(int(mm),   12))
        yyyy = max(1800, min(int(yyyy), 2200))
        results.append(f"{dd}-{mm}-{yyyy}")
    return results


# ────────────────────────────────────────────────────────────────────────────
# Main
# ────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Date Generator Inference")
    parser.add_argument("-i", "--input",  required=True,  help="Path to input conditions file")
    parser.add_argument("-o", "--output", required=True,  help="Path to output predictions file")
    parser.add_argument("--model", default="cvae",
                        choices=["cvae", "cgan", "vae", "transformer"],
                        help="Which model to use for inference (default: cvae)")
    parser.add_argument("--no-postprocess", action="store_true",
                        help="Disable post-processing date fixer")
    args = parser.parse_args()

    # Load input file
    raw_lines, conditions_list, cond_tuples = [], [], []
    with open(args.input) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            day, month, leap, decade, _ = parse_line(line)
            raw_lines.append(line)
            conditions_list.append(encode_conditions(day, month, leap, decade))
            cond_tuples.append((day, month, leap, decade))
    conditions = np.array(conditions_list, dtype=np.float32)

    weights_dir = _MODEL_DIR

    # Load selected model and predict
    print(f"[predict.py] Using model: {args.model}  |  {len(raw_lines)} samples")

    if args.model == "cvae":
        model      = load_cvae(weights_dir)
        date_preds = predict_cvae(model, conditions)
    elif args.model == "cgan":
        model      = load_cgan(weights_dir)
        date_preds = predict_cgan(model, conditions)
    elif args.model == "vae":
        model      = load_vae(weights_dir)
        date_preds = predict_vae(model, conditions)
    elif args.model == "transformer":
        model      = load_transformer(weights_dir)
        date_preds = predict_transformer(model, raw_lines)
    else:
        raise ValueError(f"Unknown model: {args.model}")

    # ── Post-processing: fix invalid / condition-violating dates ──────────
    if not args.no_postprocess:
        print(f"[predict.py] Applying post-processing date fixer...")
        date_preds = fix_dates_batch(date_preds, cond_tuples)

    # Write output — format matches data.txt: conditions + space + date
    out_dir = os.path.dirname(os.path.abspath(args.output))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.output, "w") as f:
        for raw_line, date in zip(raw_lines, date_preds):
            f.write(f"{raw_line} {date}\n")

    print(f"[predict.py] Saved {len(date_preds)} predictions to {args.output}")


if __name__ == "__main__":
    main()
