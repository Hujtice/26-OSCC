"""Shared filters for GOLD / online-training convergence curves."""

from __future__ import annotations

import csv
import os
from pathlib import Path


def _clear_default_exclude() -> bool:
    return os.environ.get("OSCC_CONVERGENCE_CLEAR_DEFAULT_EXCLUDE", "").strip() in {
        "1",
        "true",
        "True",
        "yes",
        "YES",
    }

# Epoch-1 trace 1/2: iteration mapping in summary was corrupted during first run.
DEFAULT_EXCLUDED_TRACES: set[tuple[int, int]] = {(1, 1), (1, 2)}

# Reasonable bounds for Rt-group reward / advantage in this simulator.
REWARD_MIN = -2.0
REWARD_MAX = 2.0
ABS_ADVANTAGE_MAX = 2.5
SURROGATE_LOSS_MAX = 2.5
MAX_VALID_ITERATION = 465_486


def is_bad_trace_span(n_groups: int, start_updates: int, end_updates: int) -> bool:
    if n_groups <= 0 or end_updates < start_updates:
        return True
    span = end_updates - start_updates
    # Normal traces: about one policy update per Rt group (span / n ~= 1..1.2).
    if span / n_groups > 2.0:
        return True
    if end_updates > MAX_VALID_ITERATION + 5000:
        return True
    return False


def load_excluded_traces_from_summary(summary_csv: Path | None) -> set[tuple[int, int]]:
    excluded: set[tuple[int, int]] = set()
    if not _clear_default_exclude():
        excluded = set(DEFAULT_EXCLUDED_TRACES)
    if summary_csv is None or not summary_csv.is_file():
        return excluded
    with summary_csv.open(newline="") as f:
        for row in csv.DictReader(f):
            epoch = int(row["epoch"])
            trace = int(row["trace"])
            n_groups = int(row["n_rt_groups"])
            start = int(row["start_updates"])
            end = int(row["end_updates"])
            if is_bad_trace_span(n_groups, start, end):
                excluded.add((epoch, trace))
    return excluded


def row_is_valid_reward_row(
    row: dict[str, str],
    excluded_traces: set[tuple[int, int]],
) -> bool:
    epoch = int(row["epoch"])
    trace = int(row["trace"])
    if (epoch, trace) in excluded_traces:
        return False
    iteration = int(row["iteration"])
    if iteration <= 0 or iteration > MAX_VALID_ITERATION:
        return False
    reward = float(row["avg_reward"])
    if reward < REWARD_MIN or reward > REWARD_MAX:
        return False
    return True


def row_is_valid_loss_row(
    row: dict[str, str],
    excluded_traces: set[tuple[int, int]],
) -> bool:
    epoch = int(row["epoch"])
    trace = int(row["trace"])
    if (epoch, trace) in excluded_traces:
        return False
    iteration = int(row["iteration"])
    if iteration <= 0 or iteration > MAX_VALID_ITERATION:
        return False
    abs_adv = float(row["abs_advantage"])
    loss = float(row["surrogate_loss"])
    if abs_adv > ABS_ADVANTAGE_MAX:
        return False
    if abs(loss) > SURROGATE_LOSS_MAX:
        return False
    return True
