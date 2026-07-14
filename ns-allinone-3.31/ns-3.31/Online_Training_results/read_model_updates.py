#!/usr/bin/env python3
"""Read update_count from Bandit theta CSV."""

from __future__ import annotations

import sys
from pathlib import Path


def read_update_count(model_path: Path) -> int:
    if not model_path.is_file():
        return 0
    with model_path.open() as f:
        lines = [line.strip() for line in f if line.strip() and not line.strip().startswith("#")]
    for i, line in enumerate(lines):
        if line == "baseline,update_count" and i + 1 < len(lines):
            parts = lines[i + 1].split(",")
            if len(parts) >= 2:
                try:
                    return int(float(parts[1]))
                except ValueError:
                    return 0
    # TableMuLearner CSV: sum per-cell visit_count
    if lines and lines[0].startswith("Rt,loss_bin"):
        total = 0
        for line in lines[1:]:
            parts = line.split(",")
            if len(parts) >= 8:
                try:
                    total += int(float(parts[7]))
                except ValueError:
                    continue
        return total
    return 0


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path()
    print(read_update_count(path))


if __name__ == "__main__":
    main()
