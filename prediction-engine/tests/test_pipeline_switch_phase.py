"""Lỗi 2 (Sếp chốt 23:23 01/01/2027): min_switch_delta không được
dùng xuyên pha EARLY -> LINEUP_CONFIRMED.

Kịch bản gốc: EARLY kèo A 68 điểm; lộ đội hình kèo A tụt 62 (thiếu
tiền đạo), kèo B lên 69. 69 - 68 = 1 < 4.5 nhưng phải đổi sang B
ngay, delta chỉ chống nhấp nháy trong cùng pha IN_PLAY.
Chạy: python3 -m unittest tests.test_pipeline_switch_phase -v
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.pipeline import MusePredictionPipeline  # noqa: E402


def pick(selection, score, phase, market="HDC", period="FT", line=-0.75):
    return {"selection": selection, "confidence_score": score,
            "source_phase": phase, "market_group": market,
            "period": period, "line": line, "side": "HOME", "odds": 1.92}


class TestSwitchPhase(unittest.TestCase):
    def setUp(self):
        self.pipe = MusePredictionPipeline(min_switch_delta=4.5)

    def test_early_to_lineup_old_pick_dropped_switches_immediately(self):
        prev = [pick("A Norwich -0.75", 68.0, "EARLY")]
        # A tụt 62 nên rớt khỏi Top 2 mới, B Tài góc 69 lên đầu.
        new = [pick("B Tài Góc 9.5", 69.0, "LINEUP_CONFIRMED",
                    market="CORNERS_OU", line=9.5),
               pick("C Tài Thẻ 4.5", 63.0, "LINEUP_CONFIRMED",
                    market="CARDS_OU", line=4.5)]
        keep, reason = self.pipe._pick_switch_decision(
            prev, new, "LINEUP_CONFIRMED", prev_phase="EARLY")
        self.assertFalse(keep)
        self.assertEqual(reason, "phase_transition:EARLY->LINEUP_CONFIRMED")
        self.assertFalse(self.pipe._should_keep_previous_picks(
            prev, new, "LINEUP_CONFIRMED", prev_phase="EARLY"))

    def test_early_to_lineup_old_pick_still_in_top_but_rescored_down(self):
        prev = [pick("A Norwich -0.75", 68.0, "EARLY")]
        new = [pick("B Tài Góc 9.5", 69.0, "LINEUP_CONFIRMED",
                    market="CORNERS_OU", line=9.5),
               pick("A Norwich -0.75", 62.0, "LINEUP_CONFIRMED")]
        self.assertFalse(self.pipe._should_keep_previous_picks(
            prev, new, "LINEUP_CONFIRMED", prev_phase="EARLY"))

    def test_prev_phase_derived_from_source_phase(self):
        # Caller cũ không truyền prev_phase vẫn phải nhận ra chuyển pha
        # từ source_phase gắn trên pick cũ.
        prev = [pick("A", 68.0, "EARLY")]
        new = [pick("B", 69.0, "LINEUP_CONFIRMED")]
        self.assertFalse(self.pipe._should_keep_previous_picks(
            prev, new, "LINEUP_CONFIRMED"))

    def test_same_in_play_delta_still_holds_against_flicker(self):
        prev = [pick("A", 68.0, "IN_PLAY")]
        close = [pick("B", 69.0, "IN_PLAY")]
        clear = [pick("B", 72.5, "IN_PLAY")]
        keep, reason = self.pipe._pick_switch_decision(
            prev, close, "IN_PLAY", prev_phase="IN_PLAY")
        self.assertTrue(keep)
        self.assertEqual(reason, "min_switch_delta_hold_in_play")
        self.assertFalse(self.pipe._should_keep_previous_picks(
            prev, clear, "IN_PLAY", prev_phase="IN_PLAY"))

    def test_same_in_play_prev_pick_rescored_down_strongly_switches(self):
        prev = [pick("A", 68.0, "IN_PLAY")]
        new = [pick("B", 69.0, "IN_PLAY"),
               pick("A", 62.0, "IN_PLAY")]
        keep, reason = self.pipe._pick_switch_decision(
            prev, new, "IN_PLAY", prev_phase="IN_PLAY")
        self.assertFalse(keep)
        self.assertTrue(reason.startswith("prev_pick_rescored_down"))

    def test_lineup_to_in_play_and_half_time_refresh(self):
        prev = [pick("A", 68.0, "LINEUP_CONFIRMED")]
        new = [pick("B", 69.0, "IN_PLAY")]
        self.assertFalse(self.pipe._should_keep_previous_picks(
            prev, new, "IN_PLAY", prev_phase="LINEUP_CONFIRMED"))
        self.assertFalse(self.pipe._should_keep_previous_picks(
            prev, new, "HALF_TIME", prev_phase="IN_PLAY"))

    def test_same_non_live_phase_refreshes_without_delta(self):
        # Chấm lại EARLY/LINEUP là có odds/đội hình mới, không khóa cũ.
        prev = [pick("A", 68.0, "LINEUP_CONFIRMED")]
        new = [pick("B", 69.0, "LINEUP_CONFIRMED")]
        self.assertFalse(self.pipe._should_keep_previous_picks(
            prev, new, "LINEUP_CONFIRMED",
            prev_phase="LINEUP_CONFIRMED"))

    def test_no_new_picks_still_swr_keeps_previous(self):
        prev = [pick("A", 68.0, "EARLY")]
        keep, reason = self.pipe._pick_switch_decision(
            prev, [], "LINEUP_CONFIRMED", prev_phase="EARLY")
        self.assertTrue(keep)
        self.assertEqual(reason, "no_new_picks_swr")


if __name__ == "__main__":
    unittest.main()
