"""Measure CPU presents and first-pixel-out feedback from a normal Render Lab window."""
import argparse
from collections import Counter
import json
import math
import re
from pathlib import Path

from trace_stats import distribution, read_jsonl


def intervals(ms):
    if any(not math.isfinite(x) or x <= 0 for x in ms):
        raise ValueError("non-increasing frame timestamp")
    return {**distribution(ms), "fps": round(1000 * len(ms) / sum(ms), 3) if ms else None,
            "over_16_67ms": sum(x > 1000 / 60 for x in ms),
            "over_20ms": sum(x > 20 for x in ms), "over_33_33ms": sum(x > 1000 / 30 for x in ms)}


def display_stats(frames, reports):
    # Feedback is asynchronous. Never subtract timestamps across swapchains or clock domains.
    display_ms = []
    consecutive_display_ms = []
    previous = None
    matched = positive = same_time = breaks = 0
    for frame in frames:
        event = reports.get(frame["submission"])
        if event is None:
            previous = None
            continue
        matched += 1
        key = (event["chain"], event["domain"], event["clock"])
        if previous is not None and key != previous[0]:
            breaks += 1
            previous = None
        time = event["first_pixel_out_ns"]
        if time == 0:
            continue
        positive += 1
        if previous is not None:
            _, prior_time, prior_id = previous
            if time > prior_time:
                display_ms.append((time - prior_time) / 1e6)
                if frame["submission"] == prior_id + 1:
                    consecutive_display_ms.append(display_ms[-1])
            elif time == prior_time:
                same_time += 1
            else:
                breaks += 1
        previous = (key, time, frame["submission"])
    return {
        "display_reports": matched,
        "positive_display_timestamps": positive,
        "same_display_timestamp": same_time,
        "display_clock_breaks": breaks,
        "first_pixel_out_ms": intervals(display_ms),
        "consecutive_confirmed_submission_intervals_ms": distribution(consecutive_display_ms),
    }


def window_stats(frames, reports):
    if not frames:
        return {"frames": 0}
    stamps = [frame["cpu_us"] for frame in frames]
    presents = [t for t in stamps if t["present_return"] is not None]
    returns = [t["present_return"] for t in presents]
    phases = {
        "main": ("tick", "snapshot", stamps),
        "render": ("render", "plan", stamps),
        "rhi_to_present": ("rhi", "present_return", presents),
        "tick_to_present": ("tick", "present_return", presents),
    }
    cpu_ms = {name: distribution((t[end] - t[start]) / 1000 for t in samples)
              for name, (start, end, samples) in phases.items()}
    cpu_ms["extract"] = distribution(f["extract_ms"] for f in frames if "extract_ms" in f)

    tick_intervals = [(b["tick"] - a["tick"]) / 1000 for a, b in zip(stamps, stamps[1:])]
    # Overlapping pipeline frames have no idle gap. Older traces may omit retirement times.
    retirement_gaps = [max(0, b["tick"] - a["retired"]) / 1000
                       for a, b in zip(stamps, stamps[1:]) if a.get("retired") is not None]

    return {
        "frames": len(frames),
        "frames_without_present": len(stamps) - len(presents),
        "rejected_ticks_between_first_and_last": frames[-1]["skipped"] - frames[0]["skipped"],
        "extent_counts": dict(Counter("x".join(map(str, f["extent"])) for f in frames)),
        "present_modes": dict(Counter(f["mode"] for f in frames if f["cpu_us"]["present_return"] is not None)),
        "accepted_tick_interval_ms": intervals(tick_intervals),
        "idle_after_prior_retirement_ms": distribution(retirement_gaps),
        "present_return_ms": intervals([(b - a) / 1000 for a, b in zip(returns, returns[1:])]),
        "cpu_ms": cpu_ms,
        "gpu_ms": distribution(f["gpu_ms"] for f in frames),
        **display_stats(frames, reports),
    }


def summarize(rows, begin=None, end=None, expected_frames=None):
    frames = [f for f in rows if f["kind"] == "frame"
              and (begin is None or f["tick"] >= begin) and (end is None or f["tick"] <= end)]
    if expected_frames is not None and len(frames) != expected_frames:
        raise ValueError(f"tour admitted {expected_frames} snapshots but logged {len(frames)} frames")
    if len(frames) < 2:
        raise ValueError("insufficient live viewport frames")
    if any(b["submission"] != a["submission"] + 1 for a, b in zip(frames, frames[1:])):
        raise ValueError("incomplete stream of viewport submissions")

    reports = {}
    for event in rows:
        if event["kind"] == "display":
            submission = event["submission"]
            if submission in reports:
                raise ValueError("duplicate display feedback")
            reports[submission] = event

    start = frames[0]["cpu_us"]["tick"]
    split = next((i for i, f in enumerate(frames) if f["cpu_us"]["tick"] >= start + 2_000_000), len(frames))
    return {
        "first_logged_tick": frames[0]["tick"],
        "last_logged_tick": frames[-1]["tick"],
        "elapsed_s": (frames[-1]["cpu_us"]["tick"] - start) / 1e6,
        "startup": window_stats(frames[:split], reports),
        "tour_after_two_seconds": window_stats(frames[split:], reports),
    }


def tour_bounds(log):
    starts = re.findall(r"^LIVE_TOUR_BEGIN tick=(\d+) (?:prior_snapshot=(\d+) )?post=", log, re.MULTILINE)
    ends = re.findall(r"^LIVE_TOUR_END tick=(\d+)(?: snapshot=(\d+))?$", log, re.MULTILINE)
    losses = re.findall(r"^LIVE_TRACE_END lost_events=(\d+)$", log, re.MULTILINE)
    if len(starts) != 1 or len(ends) != 1 or losses != ["0"]:
        raise ValueError("expected one completed tour and a lossless trace")
    begin, prior_snapshot = starts[0]
    end, last_snapshot = ends[0]
    if int(end) < int(begin) or bool(prior_snapshot) != bool(last_snapshot):
        raise ValueError("inconsistent tour markers")
    count = int(last_snapshot) - int(prior_snapshot) if last_snapshot else None
    return int(begin), int(end), count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--tour-log", type=Path, help="validate tour completion and select its tick range")
    args = parser.parse_args()
    bounds = tour_bounds(args.tour_log.read_text(encoding="utf-8-sig")) if args.tour_log else ()
    print(json.dumps(summarize(read_jsonl(args.trace), *bounds), indent=2))
