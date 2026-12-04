"""Shared JSONL input and timing distributions for frame reports."""
import json
import math
import statistics


def read_jsonl(path):
    rows = []
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
            except ValueError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from error
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected an object")
            rows.append(row)
    return rows


def nonnegative(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"invalid {name}: {value!r}")
    return value


def distribution(samples):
    values = sorted(nonnegative(v, "timing in milliseconds") for v in samples if v is not None)
    if not values:
        return {}
    return {
        "samples": len(values),
        "median": round(statistics.median(values), 3),
        "p95": round(values[math.ceil(0.95 * len(values)) - 1], 3),
        "p99": round(values[math.ceil(0.99 * len(values)) - 1], 3),
        "max": round(values[-1], 3),
    }
