"""
train_all.py
------------
Run this single script on Colab/Kaggle to train all 4 models sequentially.
Each model trains independently and saves its weights.

Estimated time on T4 GPU:
    VAE         ~3  min
    CVAE        ~4  min
    cGAN        ~5  min
    Transformer ~8  min
    Total       ~20 min

Usage:
    python train_all.py
    python train_all.py --epochs 5      # faster, lower accuracy
"""

from __future__ import annotations
import argparse
import subprocess
import sys
import os
import time

MODELS = [
    ("VAE",         "vae/train.py"),
    ("CVAE",        "cvae/train.py"),
    ("cGAN",        "cgan/train.py"),
    ("Transformer", "transformer/train.py"),
]

_HERE = os.path.dirname(os.path.abspath(__file__))


def run_training(name: str, script: str, extra_env: dict) -> None:
    print(f"\n{'='*60}")
    print(f"  Training: {name}")
    print(f"{'='*60}")
    path = os.path.join(_HERE, script)
    env  = {**os.environ, **extra_env}
    t0   = time.time()
    result = subprocess.run([sys.executable, path], env=env)
    elapsed = time.time() - t0
    if result.returncode != 0:
        print(f"[ERROR] {name} training failed!")
    else:
        print(f"[OK] {name} done in {elapsed:.0f}s")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=None,
                        help="Override epochs for all models (default: per-model setting)")
    parser.add_argument("--model", type=str, default=None,
                        choices=["vae", "cvae", "cgan", "transformer"],
                        help="Train only one model")
    args = parser.parse_args()

    extra_env = {}
    if args.epochs:
        extra_env["OVERRIDE_EPOCHS"] = str(args.epochs)

    models_to_run = MODELS
    if args.model:
        models_to_run = [(n, s) for n, s in MODELS if args.model in s]

    total_start = time.time()
    for name, script in models_to_run:
        run_training(name, script, extra_env)

    total = time.time() - total_start
    print(f"\n{'='*60}")
    print(f"  All models trained in {total:.0f}s ({total/60:.1f} min)")
    print(f"{'='*60}")
    print("\nRun inference with:")
    print("  python model/predict.py -i data/example_input.txt -o output.txt")
    print("  python model/predict.py -i data/example_input.txt -o output.txt --model cgan")


if __name__ == "__main__":
    main()
