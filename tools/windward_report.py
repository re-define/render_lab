"""Summarize streaming, simulation, and presentation traces from recorded world routes."""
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
    "blocked_actors", "active", "proxies", "payload_bytes", "deferred_rows", "proxy_pages_checked",
    "visual_sectors", "missing_visual_sectors", "visual_sector_bytes", "coarse_package_rows",
)
# Residency resets these at every advance. payload_bytes above is resident memory.
REGION_GAUGES += ("page_descriptors", "missing_page_sectors", "cpu_staging_bytes", "cpu_staging_peak_bytes", "cpu_staging_deferred", "prefetched_contact_pages")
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
    "gpu_ms", "main_ms", "region_ms", "build_ms", "rhi_prepare_ms", "extract_ms", "compile_ms",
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


def owned_groups_report(frames):
    """Compare the active group membership at every observation, including after hibernation."""
    members_by_root = {}
    for frame in frames:
        for actor in frame.get("actors", ()):
            if members := actor.get("owned_members"):
                members_by_root.setdefault(actor["id"], tuple(members))
    last_cell = {}
    first_sector_crossing = None
    crossed_cells = set()
    crossed_sectors = set()
    changed = duplicates = 0
    for frame in frames:
        seen = set()
        width = frame.get("sector_cells")
        for actor in frame.get("actors", ()):
            members = tuple(actor.get("owned_members", ()))
            root = actor["id"]
            if root not in members_by_root:
                continue
            for member in members:
                duplicates += int(member in seen)
                seen.add(member)
            changed += int(members_by_root[root] != members)
            cell = actor.get("owner_cell")
            if cell is None:
                continue
            before = last_cell.get(root)
            if before and before[0] == frame["frame"] - 1 and before[1] != cell:
                crossed_cells.add(root)
                if width and any(a // width != b // width for a, b in zip(before[1], cell)):
                    crossed_sectors.add(root)
                    if first_sector_crossing is None:
                        first_sector_crossing = {
                            "frame": frame["frame"], "seconds": frame["seconds"], "root": root,
                            "members": members, "ready": actor.get("ready"),
                            "from": [v // width for v in before[1]],
                            "to": [v // width for v in cell],
                        }
            last_cell[root] = (frame["frame"], cell)
    return {"distinct_roots": len(members_by_root), "distinct_members": len({
                member for ids in members_by_root.values() for member in ids}),
            "roots_crossing_cells_in_consecutive_frames": len(crossed_cells),
            "roots_crossing_sectors_in_consecutive_frames": len(crossed_sectors),
            "first_sector_crossing": first_sector_crossing,
            "changed_member_lists": changed, "duplicate_members_in_frame": duplicates}


def streamed_actors_report(frames):
    """Only count character roots that are tracked by the region simulation."""
    actors = set()
    total = blocked = longest = 0
    previous_wait = {}
    active_counts = []
    for frame in frames:
        waiting = {}
        active = 0
        for actor in frame.get("actors", ()):
            if actor.get("owner_cell") is None:
                continue
            root = actor["id"]
            actors.add(root)
            active += 1
            if actor.get("ready") is False:
                blocked += 1
                waiting[root] = previous_wait.get(root, 0) + 1
                longest = max(longest, waiting[root])
        total += active
        active_counts.append(active)
        previous_wait = waiting
    return {"distinct_roots": len(actors), "min_active": min(active_counts),
            "max_active": max(active_counts), "observations": total,
            "contact_blocked_observations": blocked, "longest_blocked_run_frames": longest}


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
        "owned_groups": owned_groups_report(frames),
        "streamed_actors": streamed_actors_report(frames),
        "render_counters": counters_report(frames),
        "patrol": patrol_report(frames),
        "cargo": cargo_report(frames),
        "peak_device_local_mib": round(max(f["device_local_peak_bytes"] for f in frames) / MIB, 2),
        "peak_stream_pool_mib": round(max(f["stream_pool_bytes"] for f in frames) / MIB, 2),
        "skipped_ticks": last["skipped"],
    }


def present_pairs(rows, budget_ms):
    """Align stages by target slot. A missing slot has no measured intermediate tick."""
    stages = ("tick", "snapshot", "render", "plan", "rhi", "acquire", "submit", "present_return")
    ordered = sorted((r for r in rows if "target_slot" in r
                      and (r.get("cpu_times_us") or {}).get("present_return") is not None),
                     key=lambda r: r["target_slot"])
    for prev, curr in zip(ordered, ordered[1:]):
        p, c = prev["cpu_times_us"], curr["cpu_times_us"]
        gap = c["present_return"] - p["present_return"]
        if curr["target_slot"] != prev["target_slot"] + 1:
            yield prev, curr, gap, None
            continue
        increases = {"tick_start": c["tick"] - p["tick"] - budget_ms * 1000}
        for start, end in zip(stages, stages[1:]):
            increases[f"{start}_to_{end}"] = (c[end] - c[start]) - (p[end] - p[start])
        yield prev, curr, gap, max(increases, key=increases.get)


def present_tail_stages(pairs):
    """Largest increase in stage duration for the slowest 1% of consecutive slots."""
    samples = [(gap, stage) for _, _, gap, stage in pairs if stage is not None]
    if not samples:
        return {}
    tail = sorted(samples, key=lambda sample: sample[0], reverse=True)[:math.ceil(len(samples) / 100)]
    counts = {}
    for _, stage in tail:
        counts[stage] = counts.get(stage, 0) + 1
    return {"consecutive_pairs": len(samples), "tail_pairs": len(tail),
            "minimum_interval_ms": tail[-1][0] / 1000, "largest_stage_increase_counts": counts}


def main_thread_profile(rows, pairs):
    if not rows or not all("world_step_us" in r for r in rows):
        return {}
    def durations(row):
        tick = row["cpu_times_us"]
        stages = {key: us / 1000 for key, us in row["world_step_us"].items()}
        stages["extraction"] = row["extract_ms"]
        total = (tick["snapshot"] - tick["tick"]) / 1000
        # Microsecond timestamps are rounded independently.
        stages["other"] = max(0, total - sum(stages.values()))
        return stages
    def stage_summary(samples):
        return {key: distribution(s[key] for s in samples) for key in samples[0]} if samples else {}
    world = [durations(row) for row in rows]
    regions = [{k: us / 1000 for k, us in r["region_stages_us"].items()}
               for r in rows if "region_stages_us" in r]
    main_tails = {}
    pipeline_tails = {}
    for prev, curr, gap, stage in pairs:
        if gap <= 20_000:
            continue
        name = stage or "nonconsecutive_slots"
        pipeline_tails[name] = pipeline_tails.get(name, 0) + 1
        if stage == "tick_to_snapshot":
            before, after = durations(prev), durations(curr)
            key = max(after, key=lambda k: after[k] - before[k])
            main_tails[key] = main_tails.get(key, 0) + 1
    lifecycle = {}
    if all("activated" in r and "hibernated" in r for r in rows):
        for changed in (False, True):
            group = [r for r in rows if bool(r["activated"] or r["hibernated"]) == changed]
            if not group:
                continue
            entry = {"frames": len(group), "activated": sum(r["activated"] for r in group),
                     "hibernated": sum(r["hibernated"] for r in group),
                     "simulation_ms": distribution(r["world_step_us"]["simulation"] / 1000 for r in group),
                     "extraction_ms": distribution(r["extract_ms"] for r in group)}
            for channel in ("schedule_ms", "cpu_system_ms"):
                names = sorted({k for r in group for k in r.get(channel, {})})
                if names:
                    entry[channel] = {k: distribution(r.get(channel, {}).get(k, 0) for r in group)
                                      for k in names}
            lifecycle["changed" if changed else "unchanged"] = entry
    return {"tick_to_snapshot_ms": distribution(
                (r["cpu_times_us"]["snapshot"] - r["cpu_times_us"]["tick"]) / 1000 for r in rows),
            "world_stages_ms": stage_summary(world), "residency_stages_ms": stage_summary(regions),
            "placement_membership": lifecycle,
            "over_20ms_by_pipeline_stage": pipeline_tails, "main_over_20ms_by_stage": main_tails}


def frame_budget(frames, summary):
    hz = summary["hz"]
    budget = 1000 / hz
    slots = summary["target_slots"]

    def timings(rows):
        retired = sorted(r["retired_ms"] for r in rows)
        requests = []
        for r in rows:
            stamp = (r.get("cpu_times_us") or {}).get("present_return")
            if stamp is not None:
                requests.append(stamp / 1000)
            elif r.get("tick_to_present_request_ms") is not None:
                requests.append(r["retired_ms"] - r["latency_ms"] + r["tick_to_present_request_ms"])
        def intervals(times):
            values = [b - a for a, b in zip(times, times[1:])]
            return {**distribution(values), "over_budget": sum(t > budget for t in values),
                    "over_two_periods": sum(t > 2 * budget for t in values)}
        pairs = list(present_pairs(rows, budget))
        return {"frames": len(rows), "retirement_interval_ms": intervals(retired),
                "present_return_interval_ms": intervals(sorted(requests)),
                "present_tail_stages": present_tail_stages(pairs),
                "main_thread": main_thread_profile(rows, pairs),
                "render_build_and_compile_ms": distribution(r["build_ms"] + r["compile_ms"] for r in rows),
                "gpu_ms": distribution(r["gpu_ms"] for r in rows)}

    result = {"budget_ms": budget, "whole_run": timings(frames)}
    if all("target_slot" in r for r in frames):
        split = min(2 * hz, slots)
        for name, first, end in [("first_two_seconds", 0, split), ("tour_after_two_seconds", split, slots)]:
            rows = [r for r in frames if first <= r["target_slot"] < end]
            result[name] = {**timings(rows), "slots": end - first, "missing_slots": end - first - len(rows)}
    return result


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
    ordered = sorted(frames, key=lambda row: row["retired_ms"])
    ranked = sorted(zip(intervals, ordered[1:]), key=lambda item: item[0], reverse=True)
    tail_count = max(1, math.ceil(len(ranked) * 0.01))
    groups = {}
    for name, group in (("slowest_1pct", ranked[:tail_count]), ("other", ranked[tail_count:])):
        if group:
            groups[name] = {
                "frames": len(group),
                "interval_ms": distribution(delta for delta, _ in group),
                "phase_medians_ms": {
                    key: statistics.median(r[key] for _, r in group if r.get(key) is not None)
                    for key in PACING_TIMINGS if any(r.get(key) is not None for _, r in group)
                },
            }
    phase_timings = {}
    for channel in ("gpu_pass_ms", "cpu_system_ms", "schedule_ms"):
        names = {key for r in frames for key in r.get(channel, {})}
        if names:
            phase_timings[channel] = {
                key: distribution(r.get(channel, {}).get(key, 0) for r in frames)
                for key in sorted(names)
            }
    return {
        "frame_budget": frame_budget(frames, summary),
        "completion_groups": groups, **phase_timings,
        **summary, "retirement_interval_ms": distribution(intervals),
        "intervals_above_50ms": sum(v > 50 for v in intervals),
        "completion_latency_ms": distribution(r["latency_ms"] for r in frames),
        **{key: distribution(r.get(key) for r in frames)
           for key in (*PACING_TIMINGS, "region_model_rows", "shadow_proxy_pages") if any(key in r for r in frames)},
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
    parser.add_argument("trace", type=Path, nargs="?")
    parser.add_argument("output", type=Path)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--pacing", type=Path)
    parser.add_argument("--present-pacing", type=Path)
    args = parser.parse_args()
    if not (args.trace or args.pacing or args.present_pacing):
        parser.error("provide a recording or pacing trace")
    if args.video and not args.trace:
        parser.error("--video requires a recording trace")
    frames = read_jsonl(args.trace) if args.trace else []
    report = summarize(frames) if args.trace else {}
    if args.video:
        report["video"] = verify_video(args.video, len(frames))
    if args.pacing:
        report["wall_clock_run"] = pacing(args.pacing)
    if args.present_pacing:
        report["swapchain_run"] = pacing(args.present_pacing, expected_mode="present")
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
