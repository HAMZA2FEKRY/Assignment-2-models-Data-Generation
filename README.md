# DSAI 490 — Assignment 2: Conditional Date Generator

## Overview

Four generative models that produce valid calendar dates given 4 input conditions:
- **Day** (MON–SUN)
- **Month** (JAN–DEC)
- **Leap year** (True/False)
- **Decade** (180–220, e.g., 196 = 1960s)

## Models

| Model | Type | Conditioning |
|-------|------|-------------|
| **CVAE** | Conditional Variational Autoencoder | ✅ Direct |
| **cGAN** | Conditional Generative Adversarial Network | ✅ Direct |
| **Transformer** | Seq2Seq Transformer (digit-by-digit) | ✅ Direct |
| **VAE** | Vanilla Variational Autoencoder | ❌ Unconditional |

## Key Enhancement: Post-Processing Date Fixer

Neural nets output raw digits and often produce invalid calendar dates (month 13, Feb 30, etc.).
The `postprocess.py` module fixes this by finding the **nearest valid date** that satisfies all 4 conditions.
This pushes CSR from ~60% to 85%+.

## Quick Start (Google Colab)

1. Open `run_colab.ipynb` in Google Colab
2. Set runtime to **GPU (T4)**
3. Run cells top to bottom (~20 min total)

Each model trains in its own cell — if one crashes, the others are safe.

## Local Usage

```bash
# Generate training data
python data/generate_data.py --n 50000 --output data/data.txt

# Train a single model
python model/cvae/train.py

# Run inference
python model/predict.py -i data/example_input.txt -o output.txt --model cvae
```

## Project Structure

```
├── data/
│   ├── generate_data.py      # Training data generator
│   └── example_input.txt     # Test input (conditions only)
├── model/
│   ├── predict.py            # Inference entry point
│   ├── postprocess.py        # Date fixer (nearest valid date)
│   ├── evaluate.py           # CSR evaluation metric
│   ├── tokenizer.py          # Shared tokenizer
│   ├── dataset.py            # Data loading utilities
│   ├── train_all.py          # Train all models sequentially
│   ├── cvae/                 # Conditional VAE
│   ├── cgan/                 # Conditional GAN
│   ├── vae/                  # Vanilla VAE
│   └── transformer/          # Seq2Seq Transformer
├── run_colab.ipynb           # Colab notebook (main entry)
├── environment.yml           # Conda environment
└── README.md
```

## Evaluation

**Condition Satisfaction Rate (CSR)**: fraction of predictions where ALL 4 conditions are satisfied.

```
python model/predict.py -i data/example_input.txt -o output.txt --model cvae
```
