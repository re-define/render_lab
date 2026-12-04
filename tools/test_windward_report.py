"""Check that a skipped presentation slot cannot be attributed to an unobserved world step."""
import unittest

from windward_report import main_thread_profile, present_pairs


class MainThreadProfileTests(unittest.TestCase):
    def test_contiguous_and_missing_slots(self):
        def frame(slot, start, simulation):
            ready = start + simulation + 1000
            stamps = {key: ready for key in
                      ("snapshot", "render", "plan", "rhi", "acquire", "submit", "present_return")}
            return {"target_slot": slot, "cpu_times_us": {**stamps, "tick": start},
                    "world_step_us": {"simulation": simulation}, "extract_ms": 1.,
                    "activated": int(slot == 1), "hibernated": 0}

        rows = [frame(0, 0, 2000), frame(1, 16667, 7000), frame(3, 50000, 2000)]
        report = main_thread_profile(rows, present_pairs(rows, 1000 / 60))
        self.assertEqual(report["over_20ms_by_pipeline_stage"],
                         {"tick_to_snapshot": 1, "nonconsecutive_slots": 1})
        self.assertEqual(report["main_over_20ms_by_stage"], {"simulation": 1})
        self.assertEqual(report["placement_membership"]["changed"]["simulation_ms"]["median"], 7.)
        self.assertEqual(report["placement_membership"]["unchanged"]["frames"], 2)
