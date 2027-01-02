"""Test chuẩn hoá status + cửa sổ Trực tiếp + DataBooster/worker gate.

Lỗi 02/01/2027: Brighton-Man Utd xong vẫn Trực tiếp HT, Serie A đá
21:00 chưa lên Trực tiếp; bổ sung hoãn/hủy/tạm dừng/bỏ dở không
được kẹt IN_PLAY/HT và không ghi Elo/trọng tài như trận xong.
Chạy: python3 -m unittest tests.test_match_status_sync -v
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.collectors.data_booster import DataBooster  # noqa: E402
from src.match_status import (  # noqa: E402
    classify_live, normalize_status, status_from_match)
from src.worker import due_triggers  # noqa: E402

KICK = 1_800_000_000.0


class TestNormalize(unittest.TestCase):
    def test_espn_af_365_fotmob(self):
        cases = {
            "STATUS_FULL_TIME": "FINISHED", "STATUS_HALFTIME": "HT",
            "STATUS_IN_PROGRESS": "IN_PLAY",
            "STATUS_POSTPONED": "POSTPONED",
            "STATUS_CANCELED": "CANCELLED",
            "STATUS_SUSPENDED": "SUSPENDED",
            "STATUS_ABANDONED": "ABANDONED",
            "STATUS_DELAYED": "DELAYED",
            "PST": "POSTPONED", "CANC": "CANCELLED", "ABD": "ABANDONED",
            "SUSP": "SUSPENDED", "INT": "SUSPENDED", "FT": "FINISHED",
            "AET": "FINISHED", "ET": "ET", "HT": "HT", "NS": "SCHEDULED",
            "postponed": "POSTPONED", "cancelled": "CANCELLED",
            "abandoned": "ABANDONED", "suspended": "SUSPENDED",
            "finished": "FINISHED", "in": "IN_PLAY", "full": "FINISHED",
            "scheduled": "SCHEDULED", "delayed": "DELAYED",
        }
        for raw, want in cases.items():
            self.assertEqual(normalize_status(raw), want, raw)

    def test_pen_source_aware(self):
        # API-Football PEN = đã xong sau luân lưu, P = đang đá.
        self.assertEqual(
            normalize_status("PEN", source="api-football"), "FINISHED")
        self.assertEqual(normalize_status("P"), "PEN")
        self.assertEqual(normalize_status("penalties"), "PEN")

    def test_conflicting_fields_terminal_wins(self):
        self.assertEqual(status_from_match(
            {"status": "full", "phase": "canceled"}), "CANCELLED")
        self.assertEqual(status_from_match(
            {"status": "in", "phase": "halftime",
             "statusDetail": "HT"}), "HT")
        self.assertEqual(status_from_match(
            {"status": "scheduled", "phase": "delayed"}), "DELAYED")
        self.assertEqual(status_from_match(
            {"status": "in", "phase": "suspended"}), "SUSPENDED")
        self.assertEqual(status_from_match(
            {"status": {"short": "PST", "long": "Match Postponed"}}),
            "POSTPONED")


class TestClassifyLive(unittest.TestCase):
    def test_live_cap_180(self):
        self.assertTrue(classify_live(
            "IN_PLAY", KICK, KICK + 179 * 60)["is_live"])
        stale = classify_live("HT", KICK, KICK + 181 * 60)
        self.assertFalse(stale["is_live"])
        self.assertEqual(stale["label"], "Chờ cập nhật")

    def test_scheduled_fallback_135_and_delayed_15(self):
        prov = classify_live("SCHEDULED", KICK, KICK + 10 * 60,
                             sources=1)
        self.assertTrue(prov["is_live"] and prov["provisional"])
        self.assertFalse(prov["delayed"])
        late = classify_live("SCHEDULED", KICK, KICK + 20 * 60,
                             sources=1)
        self.assertTrue(late["delayed"])
        self.assertEqual(late["label"], "Chậm giờ/Chờ cập nhật")
        self.assertFalse(classify_live(
            "SCHEDULED", KICK, KICK + 20 * 60, sources=0)["is_live"])
        self.assertFalse(classify_live(
            "SCHEDULED", KICK, KICK + 136 * 60, sources=1)["is_live"])

    def test_terminal_never_live(self):
        for status, label in (("POSTPONED", "Trận hoãn"),
                              ("CANCELLED", "Trận hủy"),
                              ("ABANDONED", "Trận bỏ dở"),
                              ("SUSPENDED", "Tạm dừng"),
                              ("FINISHED", "Kết thúc")):
            out = classify_live(status, KICK, KICK + 60, sources=3)
            self.assertFalse(out["is_live"], status)
            self.assertEqual(out["label"], label, status)


class TestBoosterGate(unittest.TestCase):
    def _match(self, **kw):
        base = {"match_id": "espn_eng_1_1", "date": "2027-01-02",
                "league": "eng.1", "home": "Brighton",
                "away": "Manchester United", "home_goals": 4,
                "away_goals": 2, "referee": "Ref A",
                "home_yellow": 1, "away_yellow": 2,
                "home_red": 0, "away_red": 0}
        base.update(kw)
        return base

    def test_only_finished_writes_idempotent(self):
        with DataBooster(db_path=":memory:", supabase=False) as b:
            for bad in ({"status": "POSTPONED"},
                        {"status": "full", "phase": "canceled"},
                        {"status": "in", "phase": "halftime"},
                        {"status": "SUSPENDED"},
                        {"status": "ABANDONED"},
                        {"status": "ET"}, {"status": "P"}):
                with self.assertRaises(ValueError, msg=str(bad)):
                    b.process_finished_match(self._match(**bad))
            self.assertIsNone(b.get_referee_stats("Ref A"))
            self.assertTrue(b.process_finished_match(
                self._match(status="FINISHED")))
            self.assertFalse(b.process_finished_match(
                self._match(status="STATUS_FULL_TIME")))
            self.assertEqual(b.get_referee_stats("Ref A")["n"], 1)


class TestWorkerGate(unittest.TestCase):
    def test_no_triggers_postponed_cancelled_suspended(self):
        for status in ("POSTPONED", "CANC", "STATUS_ABANDONED",
                       "SUSPENDED"):
            match = {"web_match_id": "m1", "sport": "football",
                     "kickoff": KICK + 3600, "status": status}
            out = due_triggers(match, KICK, {})
            self.assertFalse(any(i.get("due") for i in out), status)

    def test_finished_still_fires(self):
        match = {"web_match_id": "m1", "sport": "football",
                 "kickoff": KICK, "status": "full", "phase": "full"}
        out = due_triggers(match, KICK + 7200, {})
        self.assertEqual([i["trigger"] for i in out if i["due"]],
                         ["FINISHED"])


if __name__ == "__main__":
    unittest.main()
