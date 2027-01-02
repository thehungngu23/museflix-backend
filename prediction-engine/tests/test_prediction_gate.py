"""Test cong */5: trong lich thi tat, co tran 6h/LIVE/HT/vua xong thi chay."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import prediction_gate as gate  # noqa: E402

NOW = 1_798_900_000.0


def ev(sport="soccer", status="scheduled", phase="scheduled",
       detail="", kick_offset=3600):
    return {"sport": sport, "status": status, "phase": phase,
            "statusDetail": detail,
            "kickoffMs": int((NOW + kick_offset) * 1000)}


class GateTest(unittest.TestCase):
    def test_empty_window_inactive(self):
        active, counts = gate.evaluate_gate(
            [ev(kick_offset=7 * 3600),                      # xa hon 6h
             ev(status="full", phase="full", detail="FT",
                kick_offset=-5 * 3600)], NOW)               # xong lau
        self.assertFalse(active)
        self.assertEqual(counts["upcoming_6h"], 0)

    def test_upcoming_within_6h_active(self):
        active, counts = gate.evaluate_gate([ev(kick_offset=6 * 3600)], NOW)
        self.assertTrue(active)
        self.assertEqual(counts["upcoming_6h"], 1)

    def test_live_and_ht_active(self):
        for row in (ev(status="in", phase="live", detail="67'",
                       kick_offset=-3600),
                    ev(status="in", phase="halftime", detail="HT",
                       kick_offset=-2700)):
            active, counts = gate.evaluate_gate([row], NOW)
            self.assertTrue(active)
            self.assertEqual(counts["live_ht"], 1)

    def test_finished_recent_active_then_expires(self):
        recent = ev(status="full", phase="full", detail="FT",
                    kick_offset=-130 * 60)
        self.assertTrue(gate.evaluate_gate([recent], NOW)[0])
        old = ev(status="full", phase="full", detail="FT",
                 kick_offset=-151 * 60)
        self.assertFalse(gate.evaluate_gate([old], NOW)[0])

    def test_nfl_football_does_not_wake_gate(self):
        active, counts = gate.evaluate_gate(
            [ev(sport="football", status="in", phase="live",
                kick_offset=-600)], NOW)
        self.assertFalse(active)
        self.assertEqual(counts["soccer_total"], 0)

    def test_stale_live_ignored(self):
        active, _ = gate.evaluate_gate(
            [ev(status="in", phase="live", kick_offset=-5 * 3600)], NOW)
        self.assertFalse(active)


if __name__ == "__main__":
    unittest.main()
