"""
tokenizer.py
------------
Custom tokenizer shared by all models.

Conditions (inputs):
    day   : MON TUE WED THU FRI SAT SUN            → index 0-6
    month : JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC → index 0-11
    leap  : False True                               → index 0-1
    decade: 180 181 ... 219 220                      → index 0-40

Date output tokenized as a fixed-length integer vector:
    [dd_tens, dd_units, mm_tens, mm_units, yyyy_0, yyyy_1, yyyy_2, yyyy_3]
    e.g. "03-12-1962" → [0,3, 1,2, 1,9,6,2]  (each digit 0-9)
"""

from __future__ import annotations
import numpy as np
import re
from typing import Tuple, List

# ── Condition vocabularies ──────────────────────────────────────────────────
DAYS   = ["MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN"]
MONTHS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN",
          "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
LEAPS  = ["False", "True"]
# decades 1800-2200 → tokens 180..220  (41 possible values)
DECADE_MIN, DECADE_MAX = 180, 220

DAY2IDX   = {d: i for i, d in enumerate(DAYS)}
MONTH2IDX = {m: i for i, m in enumerate(MONTHS)}
LEAP2IDX  = {l: i for i, l in enumerate(LEAPS)}

# ── Sizes ───────────────────────────────────────────────────────────────────
N_DAYS    = len(DAYS)       # 7
N_MONTHS  = len(MONTHS)     # 12
N_LEAPS   = len(LEAPS)      # 2
N_DECADES = DECADE_MAX - DECADE_MIN + 1   # 41
COND_DIM  = N_DAYS + N_MONTHS + N_LEAPS + N_DECADES  # 62  (one-hot concat)

DATE_DIGITS = 8   # dd mm yyyy → 8 digits
DIGIT_VOCAB = 10  # 0-9

# ── Line parser ─────────────────────────────────────────────────────────────
_LINE_RE = re.compile(
    r"\[(\w+)\]\s+\[(\w+)\]\s+\[(True|False)\]\s+\[(\d+)\](?:\s+(\d+-\d+-\d+))?"
)

def parse_line(line: str) -> Tuple[str, str, str, str, str | None]:
    """Return (day, month, leap, decade_str, date_or_None)."""
    m = _LINE_RE.match(line.strip())
    if not m:
        raise ValueError(f"Cannot parse line: {line!r}")
    return m.group(1), m.group(2), m.group(3), m.group(4), m.group(5)


# ── Condition → one-hot vector ───────────────────────────────────────────────
def encode_conditions(day: str, month: str, leap: str, decade: str) -> np.ndarray:
    """Return float32 array of shape (COND_DIM,)."""
    vec = np.zeros(COND_DIM, dtype=np.float32)
    # day  [0:7]
    vec[DAY2IDX[day]] = 1.0
    # month [7:19]
    vec[N_DAYS + MONTH2IDX[month]] = 1.0
    # leap  [19:21]
    vec[N_DAYS + N_MONTHS + LEAP2IDX[leap]] = 1.0
    # decade [21:62]
    dec_idx = int(decade) - DECADE_MIN
    vec[N_DAYS + N_MONTHS + N_LEAPS + dec_idx] = 1.0
    return vec


# ── Date string → digit vector ───────────────────────────────────────────────
def encode_date(date_str: str) -> np.ndarray:
    """
    '3-12-1962' → zero-padded digits [0,3,1,2,1,9,6,2]  float32
    """
    parts = date_str.split("-")
    dd = int(parts[0])
    mm = int(parts[1])
    yyyy = int(parts[2])
    digits = [
        dd // 10, dd % 10,
        mm // 10, mm % 10,
        yyyy // 1000, (yyyy % 1000) // 100, (yyyy % 100) // 10, yyyy % 10,
    ]
    return np.array(digits, dtype=np.float32) / 9.0   # normalise to [0,1]


def decode_date(digits: np.ndarray) -> str:
    """
    Inverse of encode_date.  digits shape (8,) in [0,1].
    Returns 'dd-mm-yyyy' string clamped to valid ranges.
    """
    d = np.clip(np.round(digits * 9).astype(int), 0, 9)
    dd   = d[0] * 10 + d[1]
    mm   = d[2] * 10 + d[3]
    yyyy = d[4] * 1000 + d[5] * 100 + d[6] * 10 + d[7]
    # clamp to valid ranges
    dd   = max(1, min(dd,   31))
    mm   = max(1, min(mm,   12))
    yyyy = max(1800, min(yyyy, 2200))
    return f"{dd}-{mm}-{yyyy}"


# ── Full dataset loading ─────────────────────────────────────────────────────
def load_dataset(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns:
        conditions : float32 (N, COND_DIM)
        dates      : float32 (N, DATE_DIGITS)   normalised digits
    """
    conditions, dates = [], []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            day, month, leap, decade, date_str = parse_line(line)
            if date_str is None:
                continue
            conditions.append(encode_conditions(day, month, leap, decade))
            dates.append(encode_date(date_str))
    return np.array(conditions, dtype=np.float32), np.array(dates, dtype=np.float32)


def load_input_only(path: str) -> Tuple[np.ndarray, List[str]]:
    """
    Load an input-only file (no date column).
    Returns:
        conditions : float32 (N, COND_DIM)
        raw_lines  : original condition strings for output formatting
    """
    conditions, raw_lines = [], []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            day, month, leap, decade, _ = parse_line(line)
            conditions.append(encode_conditions(day, month, leap, decade))
            raw_lines.append(line)
    return np.array(conditions, dtype=np.float32), raw_lines
