"""Summarize the primary frames of a Windward Reach --tour --frame-log recording."""
import argparse
import json
import math
import shutil
import statistics
import subprocess
from pathlib import Path

CELL_METRES = 32
SECTOR_CELLS = 8
MIB = 1024 ** 2
INSPECTOR = "Tideway inspector"
CRATE = "Dock freight crate"

RECORD_TIMINGS = (
    "gpu_ms", "main_ms", "extract_ms", "build_ms", "compile_ms",
    "rhi_prepare_ms", "readback_wall_ms",
)
REGION_GAUGES = (
    "pages", "pending", "coarse_cells", "detailed_cells", "visual_cells",
    "partial_cells", "missing_visual", "uncovered_cells", "failed_pages",
    "blocked_actors", "active", "proxies", "payload_bytes",
)
# Residency resets these at every advance. payload_bytes above is resident memory.
REGION_DELTAS = ("pages_dispatched", "pages_published", "published_bytes", "actor_migrations")
GPU_COUNTERS = (
    "Voxel plant clusters", "Visible voxel bricks", "Triangle plant clusters",
    "Wind-animated plant parts", "Active wind bones", "Virtual cluster units resident",
    "Virtual cluster drawable streamed groups", "Virtual cluster deferred units",
    "Virtual cluster page uploads", "Virtual cluster disk reads", "Virtual cluster disk rereads",
    "Sun shadow pages requested", "Sun shadow cache hits", "Sun shadow dirty pages", "Sun shadow empty pages",
    "Sun shadow deferred pages", "Sun shadowed pixels", "Sun shadow uncovered interior pixels",
    "Sun shadow parent-filter pixels", "Visible counted region objects", "Visible counted region pixels",
)
PACING_TIMINGS = (
    "gpu_ms", "main_ms", "build_ms", "rhi_prepare_ms", "extract_ms", "compile_ms",
    "render_queue_ms", "rhi_queue_ms", "acquire_ms", "record_ms", "submit_ms", "present_ms",
    "retire_ms", "rhi_ms",
    "tick_to_present_request_ms", "output_readback_ms",
)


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


def relative_position(local, origin, reference):
    """Coordinates relative to the first origin; integer cell subtraction precedes conversion."""
    if len(local) != 3 or not all(math.isfinite(v) for v in local):
        raise ValueError(f"invalid local position {local!r}")
    return [
        local[0] + (origin[0] - reference[0]) * CELL_METRES,
        local[1],
        local[2] + (origin[1] - reference[1]) * CELL_METRES,
    ]


def check_frames(frames):
    if not frames:
        raise ValueError("empty recording")
    previous_time = None
    for i, frame in enumerate(frames):
        if frame["frame"] != i:
            raise ValueError(f"expected frame {i}, found {frame['frame']}")
        seconds = nonnegative(frame["seconds"], f"frame {i} timestamp")
        if previous_time is not None and seconds <= previous_time:
            raise ValueError(f"non-increasing recording timestamp at frame {i}")
        previous_time = seconds
        if frame["extent"] != frames[0]["extent"] or frame["gpu"] != frames[0]["gpu"]:
            raise ValueError(f"recording resolution or device changed at frame {i}")
        origin = frame["origin"]
        if len(origin) != 2 or not all(type(c) is int for c in origin):
            raise ValueError(f"invalid origin at frame {i}")
        for group in ("actors", "bodies"):
            ids = [entity["id"] for entity in frame.get(group, ())]
            if len(ids) != len(set(ids)):
                raise ValueError(f"duplicate {group} ID at frame {i}")


def regions_report(frames):
    result = {}
    regions = [frame["regions"] for frame in frames]
    for key in REGION_GAUGES + REGION_DELTAS:
        values = [nonnegative(row[key], key) for row in regions if key in row]
        if not values:
            continue
        if len(values) != len(frames):
            raise ValueError(f"inconsistent region field {key} across recording")
        row = {"max": max(values), "frames_nonzero": sum(v > 0 for v in values)}
        if key in REGION_DELTAS:
            row["total"] = sum(values)
        result[key] = row
    return result


def counters_report(frames):
    result = {}
    for key in GPU_COUNTERS:
        # A culled GPU pass publishes no counter on that frame.
        values = [nonnegative(f["counters"].get(key, 0), key) for f in frames]
        result[key] = {
            "min": min(values), "median": statistics.median(values), "max": max(values), "last": values[-1],
            "frames_nonzero": sum(v > 0 for v in values),
        }
    return result


def patrol_report(frames):
    last_seen = {}
    supports = set()
    intervals = []
    crossings = []
    absent = airborne = not_ready = measured_owner = 0
    for frame in frames:
        number = frame["frame"]
        inspectors = [a for a in frame["actors"] if a["name"] == INSPECTOR]
        if not inspectors:
            absent += 1
            continue
        if intervals and intervals[-1][1] == number - 1:
            intervals[-1][1] = number
        else:
            intervals.append([number, number])
        for actor in inspectors:
            ident = actor["id"]
            x, y, z = actor["position"]
            if not all(math.isfinite(v) for v in (x, y, z)):
                raise ValueError(f"nonfinite inspector position at frame {number}")
            expected = [o + math.floor(p / CELL_METRES) for o, p in zip(frame["origin"], (x, z))]
            # Older pilot recordings have no owner_cell field. Label reconstructed crossings.
            measured = "owner_cell" in actor
            owner = actor.get("owner_cell", expected)
            if owner != expected:
                raise ValueError(f"frame {number}: inspector {ident} owned by {owner}, expected {expected}")
            measured_owner += measured
            sector = [c // frame.get("sector_cells", SECTOR_CELLS) for c in owner]
            support = actor["support"]
            if support is None:
                airborne += 1
            else:
                supports.add(support)
            not_ready += not actor["ready"]
            previous = last_seen.get(ident)
            if previous and previous["frame"] == number - 1 and previous["sector"] != sector:
                crossings.append({
                    "frame": number, "seconds": frame["seconds"], "id": ident,
                    "from": previous["sector"], "to": sector, "position": [x, y, z],
                    "previous_frame": previous["frame"], "previous_seconds": previous["seconds"],
                    "previous_support": previous["support"], "support": support,
                    "previous_ready": previous["ready"], "ready": actor["ready"],
                    "supported_on_both_frames": previous["support"] is not None and support is not None,
                    "owner_cell_observed_on_both_frames": measured and previous["measured"],
                })
            last_seen[ident] = {
                "frame": number, "seconds": frame["seconds"], "sector": sector,
                "support": support, "ready": actor["ready"], "measured": measured,
            }
    return {
        "ids": sorted(last_seen), "supports": len(supports), "support_ids": sorted(supports),
        "frames_absent": absent, "samples_without_support": airborne,
        "samples_waiting_for_contact": not_ready, "samples_with_recorded_owner_cell": measured_owner,
        "active_frame_intervals": intervals, "sector_crossings": crossings,
        "first_crossing_seconds": crossings[0]["seconds"] if crossings else None,
    }


def cargo_report(frames):
    reference = frames[0]["origin"]
    samples = {}
    for frame in frames:
        for body in frame.get("bodies", ()):
            if body["name"] != CRATE:
                continue
            if body.get("parent") is not None:
                raise ValueError("crate positions must be in the world root frame")
            position = relative_position(body["position"], frame["origin"], reference)
            samples.setdefault(body["id"], []).append((frame["frame"], position))
    by_id = []
    all_points = []
    for ident, rows in sorted(samples.items()):
        points = [p for _, p in rows]
        first, last = points[0], points[-1]
        delta = [b - a for a, b in zip(first, last)]
        travel = sum(math.dist(a, b) for (i, a), (j, b) in zip(rows, rows[1:]) if j == i + 1)
        by_id.append({
            "id": ident, "observations": len(points), "first_frame": rows[0][0], "last_frame": rows[-1][0],
            "first_position_m": first, "last_position_m": last,
            "min_height_m": min(p[1] for p in points),
            "displacement_xyz_m": delta, "net_displacement_m": math.dist(first, last),
            "horizontal_displacement_m": math.hypot(delta[0], delta[2]),
            "peak_horizontal_displacement_m": max(math.hypot(p[0] - first[0], p[2] - first[2]) for p in points),
            "observed_travel_m": travel,
        })
        all_points.extend(points)
    return {
        "observations": len(all_points),
        "x_range": [min(p[0] for p in all_points), max(p[0] for p in all_points)] if all_points else None,
        "min_height_m": min((p[1] for p in all_points), default=None),
        "net_displacement_m": by_id[0]["net_displacement_m"] if len(by_id) == 1 else None,
        "horizontal_displacement_m": by_id[0]["horizontal_displacement_m"] if len(by_id) == 1 else None,
        "position_reference_origin": reference, "by_id": by_id,
    }


def summarize(frames):
    check_frames(frames)
    first, last = frames[0], frames[-1]
    eyes = [relative_position(f["eye"], f["origin"], first["origin"]) for f in frames]
    slowest = sorted(frames, key=lambda f: f["readback_wall_ms"], reverse=True)[:5]
    crowd = [f["crowd"] for f in frames if f.get("crowd") is not None]
    passes = {name for frame in frames for name in frame.get("gpu_pass_ms", {})}
    pass_ms = {name: distribution(f.get("gpu_pass_ms", {}).get(name, 0) for f in frames)
               for name in passes}
    return {
        "gpu": first["gpu"], "resolution": first["extent"], "frames": len(frames),
        "first_last_eye": [first["eye"], last["eye"]],
        "world_layout": first.get("layout"),
        "initial_view": first.get("initial_view"),
        "crowd": {key: {"min": min(c[key] for c in crowd), **distribution(c[key] for c in crowd)}
                  for key in ("active", "represented", "in_frustum", "walking_in_frustum")
                  if crowd and key in crowd[0]},
        "camera_travel_metres": round(sum(math.dist(a, b) for a, b in zip(eyes, eyes[1:])), 2),
        "recorded_frame_ms": {key: distribution(f[key] for f in frames) for key in RECORD_TIMINGS},
        "top_gpu_passes_by_p95_ms": sorted(pass_ms.items(), key=lambda item: -item[1]["p95"])[:10],
        "slowest_readback": [
            {"frame": f["frame"], "seconds": f["seconds"], "ms": f["readback_wall_ms"],
             "gpu_ms": f["gpu_ms"], "build_ms": f["build_ms"], "rhi_prepare_ms": f["rhi_prepare_ms"]}
            for f in slowest
        ],
        "regions": regions_report(frames),
        "render_counters": counters_report(frames),
        "patrol": patrol_report(frames),
        "cargo": cargo_report(frames),
        "peak_device_local_mib": round(max(f["device_local_peak_bytes"] for f in frames) / MIB, 2),
        "peak_stream_pool_mib": round(max(f["stream_pool_bytes"] for f in frames) / MIB, 2),
        "skipped_ticks": last["skipped"],
    }


def pacing(path, expected_mode="offscreen"):
    log = read_jsonl(path)
    if not log or log[-1].get("kind") != "summary":
        raise ValueError("missing wall-clock summary")
    frames, summary = log[:-1], log[-1]
    if any(r.get("kind") != "frame" for r in frames) or len(frames) != summary["submitted"]:
        raise ValueError("incomplete wall-clock run")
    # The original offscreen benchmark predates the mode field. A swapchain run must identify itself.
    if summary.get("mode", "offscreen") != expected_mode:
        raise ValueError(f"expected {expected_mode} wall-clock log, got {summary.get('mode')}")
    if (summary["ticks"] + summary["missed_tick_slots"] != summary["target_slots"]
            or summary["submitted"] + summary["rejected_ticks"] != summary["ticks"]):
        raise ValueError("inconsistent wall-clock slot totals")
    if len({r["submission"] for r in frames}) != len(frames):
        raise ValueError("duplicate wall-clock submission")
    for field, count in (("present_requested", "present_requests"), ("readback", "readback_frames")):
        if count in summary:
            if any(not isinstance(f.get(field), bool) for f in frames):
                raise ValueError(f"invalid or missing {field} in wall-clock log")
            if sum(f[field] for f in frames) != summary[count]:
                raise ValueError(f"wall-clock {count} disagrees with frame flags")
    if expected_mode == "present" and frames and not summary.get("present_requests"):
        raise ValueError("swapchain run contains no vkQueuePresentKHR requests")
    # Retirement timestamps measure actual completions even if the collector returns an ordered batch.
    retired = sorted(nonnegative(r["retired_ms"], "retirement timestamp") for r in frames)
    intervals = [b - a for a, b in zip(retired, retired[1:])]
    return {
        **summary, "retirement_interval_ms": distribution(intervals),
        "intervals_above_50ms": sum(v > 50 for v in intervals),
        "completion_latency_ms": distribution(r["latency_ms"] for r in frames),
        **{key: distribution(r.get(key) for r in frames)
           for key in PACING_TIMINGS if any(key in r for r in frames)},
    }


def verify_video(path, frame_count):
    local = Path("target/tools/ffmpeg.exe")
    ffmpeg = str(local.resolve()) if local.is_file() else shutil.which("ffmpeg")
    if ffmpeg is None:
        raise ValueError("ffmpeg is required to decode the video")
    width, height = 160, 90
    cmd = [
        ffmpeg, "-v", "error", "-i", str(path), "-map", "0:v:0", "-vf",
        f"scale={width}:{height}:flags=area,format=gray", "-fps_mode", "passthrough",
        "-f", "rawvideo", "pipe:1",
    ]
    count = black = duplicates = consecutive = longest = 0
    changes = []
    previous = None
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as process:
        while data := process.stdout.read(width * height):
            if len(data) != width * height:
                raise ValueError("partial decoded frame")
            black += sum(data.count(i) for i in range(16)) >= 0.98 * len(data)
            if previous is not None:
                identical = previous == data
                consecutive = consecutive + 1 if identical else 0
                longest = max(longest, consecutive)
                duplicates += identical
                changes.append((sum(abs(a - b) for a, b in zip(previous, data)) / len(data), count))
            previous = data
            count += 1
        if process.wait() != 0 or count != frame_count:
            raise ValueError(f"decoded {count} frames, expected {frame_count}")
    return {
        "decoded_frames": count, "near_black_frames_98pct_below_16": black,
        "identical_consecutive_frame_pairs_160x90": duplicates, "longest_duplicate_run": longest,
        "largest_luma_changes": [
            {"frame": index, "mean_absolute_luma_delta": round(delta, 3)}
            for delta, index in sorted(changes, reverse=True)[:5]
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--pacing", type=Path)
    parser.add_argument("--present-pacing", type=Path)
    args = parser.parse_args()
    frames = read_jsonl(args.trace)
    report = summarize(frames)
    if args.video:
        report["video"] = verify_video(args.video, len(frames))
    if args.pacing:
        report["wall_clock_run"] = pacing(args.pacing)
    if args.present_pacing:
        report["swapchain_run"] = pacing(args.present_pacing, expected_mode="present")
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
