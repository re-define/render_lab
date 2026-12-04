"""Presentation feedback can arrive late, change clock, or lack a display timestamp."""
import unittest

from live_view_report import summarize, tour_bounds, window_stats


def viewport_frame(i):
    return {"kind": "frame", "tick": i, "submission": i, "skipped": 0, "extent": [1280, 720],
            "mode": "MAILBOX", "gpu_ms": 4, "extract_ms": 1,
            "cpu_us": {key: i * 10_000 for key in
                       ("tick", "snapshot", "render", "plan", "rhi", "present_return")}}


class LiveViewTests(unittest.TestCase):
    def test_input_cadence_separates_retired_frames_from_overlapping_frames(self):
        frames = [viewport_frame(i) for i in range(3)]
        frames[0]["cpu_us"]["retired"] = 4_000
        frames[1]["cpu_us"]["retired"] = 21_000
        report = window_stats(frames, {})
        self.assertEqual(report["accepted_tick_interval_ms"]["median"], 10)
        self.assertEqual(report["idle_after_prior_retirement_ms"]["median"], 3)
        self.assertEqual(report["idle_after_prior_retirement_ms"]["max"], 6)

    def test_display_feedback_and_cpu_submissions_have_independent_denominators(self):
        frames = [viewport_frame(i) for i in range(6)]
        reports = {i: {"first_pixel_out_ns": t, "clock": 7, "domain": 1, "chain": chain}
                   for i, t, chain in [(0,1,1), (1,0,1), (2,20_000_001,1), (4,42,2), (5,10_000_042,2)]}
        stats = window_stats(frames, reports)
        self.assertEqual(stats["present_return_ms"]["samples"], 5)
        self.assertEqual(stats["first_pixel_out_ms"]["samples"], 2)
        self.assertEqual(stats["first_pixel_out_ms"]["max"], 20)
        self.assertEqual(stats["consecutive_confirmed_submission_intervals_ms"]["samples"], 1)
        self.assertEqual(stats["positive_display_timestamps"], 4)
        self.assertEqual(stats["display_reports"], 5)

    def test_resize_without_presentation_keeps_cpu_and_gpu_samples(self):
        frames = [viewport_frame(i) for i in range(3)]
        frames[1]["cpu_us"]["present_return"] = None
        stats = summarize(frames)["startup"]
        self.assertEqual(stats["frames_without_present"], 1)
        self.assertEqual(stats["present_return_ms"]["samples"], 1)
        self.assertEqual(stats["present_return_ms"]["median"], 20)
        self.assertEqual(stats["cpu_ms"]["rhi_to_present"]["samples"], 2)
        self.assertEqual(stats["cpu_ms"]["main"]["samples"], 3)
        self.assertEqual(stats["gpu_ms"]["samples"], 3)

    def test_zero_timestamp_on_another_clock_breaks_the_interval(self):
        frames = [viewport_frame(i) for i in range(3)]
        events = {i: {"first_pixel_out_ns": t, "clock": clock, "chain": 1, "domain": 1}
                  for i, (t, clock) in enumerate([(1, 7), (0, 8), (10_000_001, 7)])}
        stats = window_stats(frames, events)
        self.assertEqual(stats["display_clock_breaks"], 1)
        self.assertIsNone(stats["first_pixel_out_ms"]["fps"])

    def test_truncated_tour_does_not_pass_as_lossless(self):
        frames = [viewport_frame(i) for i in range(1, 4)]
        log = ("LIVE_TOUR_BEGIN tick=1 prior_snapshot=0 post=Taa route_seconds=60\n"
               "LIVE_TOUR_END tick=3 snapshot=3\nLIVE_TRACE_END lost_events=0")
        self.assertEqual(summarize(frames, *tour_bounds(log))["startup"]["frames"], 3)
        with self.assertRaisesRegex(ValueError, "admitted 3 snapshots"):
            summarize(frames[1:], *tour_bounds(log))

    def test_incomplete_tour_rejected(self):
        with self.assertRaises(ValueError):
            tour_bounds("LIVE_TOUR_BEGIN tick=2 post=Taa route_seconds=60")
