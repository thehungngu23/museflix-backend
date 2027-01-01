"""Test src/worker.py: mốc T-6h/T-40m/HT, chống trùng, retry, dry-run."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.worker import build_payload, due_triggers, parse_kickoff, run_once

KICKOFF = parse_kickoff("2027-01-02T20:00:00+07:00")


def match(**kw):
    base = {"match_id": "m1", "kickoff": "2027-01-02T20:00:00+07:00",
            "status": "NS", "has_lineup": False,
            "match_data": {"home": {}, "away": {}}, "odds_data": []}
    base.update(kw)
    return base


class FakePoster:
    def __init__(self, statuses=(200,)):
        self.statuses = list(statuses)
        self.calls = []

    def __call__(self, payload):
        self.calls.append(payload)
        status = self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]
        return status, {"top_picks": [{"selection": "x"}]} if status == 200 else {"detail": "err"}


class TestWorker(unittest.TestCase):
    def test_parse_kickoff_iso_ms_epoch(self):
        self.assertEqual(parse_kickoff(KICKOFF * 1000), KICKOFF)
        self.assertEqual(parse_kickoff(KICKOFF), KICKOFF)
        self.assertIsNone(parse_kickoff("rác"))

    def test_early_t6h_fires_once_no_duplicate(self):
        fired, poster = {}, FakePoster()
        log = run_once([match()], KICKOFF - 6 * 3600, fired, poster)
        self.assertEqual([e["action"] for e in log], ["fired"])
        self.assertEqual(poster.calls[0]["match_data"]["status"], "NS")
        log2 = run_once([match()], KICKOFF - 5 * 3600, fired, poster)
        self.assertEqual(log2, [])
        self.assertEqual(len(poster.calls), 1)

    def test_early_catchup_before_kickoff_not_after(self):
        fired, poster = {}, FakePoster()
        log = run_once([match()], KICKOFF - 2 * 3600, fired, poster)
        self.assertEqual(log[0]["trigger"], "EARLY")
        self.assertIn("bắn bù", log[0]["reason"])
        fired2, poster2 = {}, FakePoster()
        log2 = run_once([match(status="LIVE", minute=10)], KICKOFF + 600,
                        fired2, poster2)
        self.assertEqual(poster2.calls, [])  # không hồi tố trước trận

    def test_lineup_waits_for_xi_then_fires(self):
        fired = {"m1:EARLY": {}}
        poster = FakePoster()
        log = run_once([match()], KICKOFF - 40 * 60, fired, poster)
        self.assertEqual(log[0]["action"], "wait")
        self.assertEqual(poster.calls, [])
        log = run_once([match(has_lineup=True)], KICKOFF - 35 * 60, fired, poster)
        self.assertEqual(log[0]["action"], "fired")
        self.assertTrue(poster.calls[0]["match_data"]["has_lineup"])

    def test_lineup_fires_honest_after_t10_without_xi(self):
        fired, poster = {"m1:EARLY": {}}, FakePoster()
        log = run_once([match()], KICKOFF - 9 * 60, fired, poster)
        self.assertEqual(log[0]["action"], "fired")
        self.assertFalse(poster.calls[0]["match_data"].get("has_lineup", False))

    def test_half_time_from_status_and_estimate(self):
        fired = {"m1:EARLY": {}, "m1:LINEUP_CONFIRMED": {}}
        poster = FakePoster()
        log = run_once([match(status="HT", minute=45)], KICKOFF + 48 * 60,
                       fired, poster)
        self.assertEqual(log[0]["trigger"], "HALF_TIME")
        self.assertEqual(poster.calls[0]["match_data"]["status"], "HT")
        # Nguồn không status live -> ước lượng +50m, ghi estimated.
        fired2 = {"m1:EARLY": {}, "m1:LINEUP_CONFIRMED": {}}
        poster2 = FakePoster()
        log2 = run_once([match(status="NS")], KICKOFF + 51 * 60, fired2, poster2)
        self.assertEqual(log2[0]["action"], "fired")
        self.assertTrue(fired2["m1:HALF_TIME"]["estimated"])
        # Quá +80m bỏ HT.
        items = due_triggers(match(status="HT"), KICKOFF + 90 * 60,
                             {"m1:EARLY": {}, "m1:LINEUP_CONFIRMED": {}})
        self.assertEqual(items, [])

    def test_failed_post_not_marked_retries(self):
        fired, poster = {}, FakePoster(statuses=(500, 500, 500))
        log = run_once([match()], KICKOFF - 6 * 3600, fired, poster,
                       sleep=lambda s: None)
        self.assertEqual(log[0]["action"], "failed_will_retry_next_scan")
        self.assertNotIn("m1:EARLY", fired)
        poster2 = FakePoster()
        log2 = run_once([match()], KICKOFF - 6 * 3600 + 60, fired, poster2)
        self.assertEqual(log2[0]["action"], "fired")

    def test_dry_run_no_post_no_mark(self):
        fired, poster = {}, FakePoster()
        log = run_once([match()], KICKOFF - 6 * 3600, fired, poster, dry_run=True)
        self.assertEqual(log[0]["action"], "dry_run")
        self.assertEqual(poster.calls, [])
        self.assertEqual(fired, {})

    def test_build_payload_keeps_odds_and_data(self):
        m = match(odds_data=[{"market_group": "OU"}])
        payload = build_payload(m, "HALF_TIME")
        self.assertEqual(payload["odds_data"], [{"market_group": "OU"}])
        self.assertEqual(payload["match_data"]["minute"], 45)


if __name__ == "__main__":
    unittest.main()
