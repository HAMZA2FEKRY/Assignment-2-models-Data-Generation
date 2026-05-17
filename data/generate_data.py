"""
generate_data.py
----------------
Generate training data for the Date Generator assignment.

Produces lines of the form:
    [DAY] [MONTH] [LEAP] [DECADE] dd-mm-yyyy

Each line is a randomly sampled valid date with its 4 conditions.
This script generates a balanced dataset covering all decades from
1800 to 2200.

Usage:
    python generate_data.py                    # default 50,000 samples
    python generate_data.py --n 100000         # custom count
    python generate_data.py --output data.txt  # custom output file
"""

from __future__ import annotations
import argparse
import datetime
import calendar
import random
import os

DAYS_EN   = ["MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN"]
MONTHS_EN = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN",
             "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]


def is_leap(year: int) -> bool:
    return (year % 4 == 0 and year % 100 != 0) or (year % 400 == 0)


def generate_random_date(rng: random.Random) -> tuple[str, datetime.date]:
    """Generate a random valid date between 1800-01-01 and 2200-12-31."""
    year = rng.randint(1800, 2200)
    month = rng.randint(1, 12)
    max_day = calendar.monthrange(year, month)[1]
    day = rng.randint(1, max_day)
    dt = datetime.date(year, month, day)
    return format_line(dt), dt


def format_line(dt: datetime.date) -> str:
    """Format a date into the assignment line format."""
    day_name = DAYS_EN[dt.weekday()]
    month_name = MONTHS_EN[dt.month - 1]
    leap = str(is_leap(dt.year))
    decade = str(dt.year // 10)
    date_str = f"{dt.day}-{dt.month}-{dt.year}"
    return f"[{day_name}] [{month_name}] [{leap}] [{decade}] {date_str}"


def generate_dataset(n: int, seed: int = 42) -> list[str]:
    """Generate n random date lines."""
    rng = random.Random(seed)
    lines = []
    for _ in range(n):
        line, _ = generate_random_date(rng)
        lines.append(line)
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate training data for date models")
    parser.add_argument("--n", type=int, default=50000,
                        help="Number of date samples to generate (default: 50000)")
    parser.add_argument("--output", type=str, default=None,
                        help="Output file path (default: data/data.txt)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")
    args = parser.parse_args()

    if args.output is None:
        args.output = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data.txt")

    lines = generate_dataset(args.n, args.seed)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        for line in lines:
            f.write(line + "\n")

    print(f"Generated {len(lines)} date samples → {args.output}")


if __name__ == "__main__":
    main()
