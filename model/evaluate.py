"""
evaluate.py
-----------
Evaluation metric: Condition Satisfaction Rate (CSR).

Since many dates are valid for one input, accuracy is NOT the right metric.
Instead we check: does the generated date actually satisfy all 4 conditions?

CSR = fraction of predictions where ALL 4 conditions are satisfied.
"""

from __future__ import annotations
import datetime
import numpy as np
from typing import List, Tuple

DAYS_EN   = ["MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN"]
MONTHS_EN = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN",
             "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]

# weekday(): Monday=0 ... Sunday=6
_WD_MAP = {0: "MON", 1: "TUE", 2: "WED", 3: "THU", 4: "FRI", 5: "SAT", 6: "SUN"}
_MO_MAP = {1: "JAN", 2: "FEB", 3: "MAR", 4: "APR", 5: "MAY", 6: "JUN",
           7: "JUL", 8: "AUG", 9: "SEP", 10: "OCT", 11: "NOV", 12: "DEC"}


def _is_leap(year: int) -> bool:
    return (year % 4 == 0 and year % 100 != 0) or (year % 400 == 0)


def check_date(date_str: str, day: str, month: str, leap: str, decade: str) -> Tuple[bool, bool, bool, bool]:
    """
    Returns (day_ok, month_ok, leap_ok, decade_ok).
    date_str format: 'dd-mm-yyyy'
    """
    try:
        parts = date_str.split("-")
        dd, mm, yyyy = int(parts[0]), int(parts[1]), int(parts[2])
        dt = datetime.date(yyyy, mm, dd)
    except Exception:
        return False, False, False, False

    day_ok    = _WD_MAP.get(dt.weekday(), "") == day
    month_ok  = _MO_MAP.get(mm, "") == month
    leap_ok   = str(_is_leap(yyyy)) == leap
    decade_ok = str(yyyy // 10) == decade

    return day_ok, month_ok, leap_ok, decade_ok


def condition_satisfaction_rate(
    predictions: List[str],
    conditions:  List[Tuple[str, str, str, str]],
) -> dict:
    """
    Args:
        predictions : list of date strings  e.g. ['3-12-1962', ...]
        conditions  : list of (day, month, leap, decade) tuples

    Returns dict with per-condition rates and overall CSR.
    """
    assert len(predictions) == len(conditions)
    n = len(predictions)
    day_hits = month_hits = leap_hits = decade_hits = all_hits = 0

    for pred, (day, month, leap, decade) in zip(predictions, conditions):
        d, mo, le, de = check_date(pred, day, month, leap, decade)
        day_hits    += d
        month_hits  += mo
        leap_hits   += le
        decade_hits += de
        all_hits    += (d and mo and le and de)

    return {
        "day_csr":    day_hits    / n,
        "month_csr":  month_hits  / n,
        "leap_csr":   leap_hits   / n,
        "decade_csr": decade_hits / n,
        "overall_csr": all_hits   / n,
        "n": n,
    }


def print_csr(metrics: dict, model_name: str = "") -> None:
    tag = f"[{model_name}] " if model_name else ""
    print(f"{tag}Condition Satisfaction Rate")
    print(f"  Day    : {metrics['day_csr']:.3f}")
    print(f"  Month  : {metrics['month_csr']:.3f}")
    print(f"  Leap   : {metrics['leap_csr']:.3f}")
    print(f"  Decade : {metrics['decade_csr']:.3f}")
    print(f"  Overall: {metrics['overall_csr']:.3f}  (N={metrics['n']})")
