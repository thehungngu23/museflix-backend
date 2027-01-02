"""Test src/worker.py: mốc T-6h/T-40m/HT/FINISHED, web_match_id là ID
chuẩn mọi đường (due/build/run/state/snapshot), chống trùng, retry,
dry-run, định tuyến POST evaluate vs finished."""
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src import worker
from src.worker import (build_payload, due_triggers, load_state,
                        parse_kickoff, post_finished, post_payload,
                        run_once, save_state)

KICKOFF = parse_kickoff("2027-01-02T20:00:00+07:00")


def match(**kw):
    base = {"match_id": "m1", "kickoff": "2027-01-02T20:00:00+07:00",
            "status": "NS", "has_lineup": False,
            "match_data": {"home": {}, "away": {}},
            "odds_data": [{"market_group": "OU", "odds": 1.9}]}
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

    def test_half_time_espn_status_in_phase_halftime(self):
        # Shape that Brighton-Man Utd 02/01/2027: status=in,
        # phase=halftime, statusDetail=HT, HT 1-0. Ban cu doc status
        # truoc -> LIVE -> Luot 3 khong bao gio ban.
        fired = {"m1:EARLY": {}, "m1:LINEUP_CONFIRMED": {}}
        poster = FakePoster()
        m = match(status="in", phase="halftime", statusDetail="HT",
                  period=1, minute=45, home_score=1, away_score=0)
        log = run_once([m], KICKOFF + 63 * 60, fired, poster)
        self.assertEqual([e["trigger"] for e in log], ["HALF_TIME"])
        self.assertEqual(log[0]["action"], "fired")
        md = poster.calls[0]["match_data"]
        self.assertEqual(md["status"], "HT")
        self.assertEqual(md["minute"], 45)
        self.assertEqual(md["home_score"], 1)
        self.assertTrue(md["is_halftime"])

    def test_half_time_catchup_early_second_half(self):
        # Cron */30 nhay qua HT: phut 52 chua ban Luot 3 thi ban bu,
        # phut 30 (H1) va phut 70 (qua sau) thi khong.
        fired = {"m1:EARLY": {}, "m1:LINEUP_CONFIRMED": {}}
        items = due_triggers(match(status="in", phase="2h", minute=52),
                             KICKOFF + 70 * 60, fired)
        self.assertEqual([i["trigger"] for i in items], ["HALF_TIME"])
        self.assertIn("bắn bù", items[0]["reason"])
        self.assertEqual(due_triggers(
            match(status="in", phase="1h", minute=30),
            KICKOFF + 32 * 60, fired), [])
        self.assertEqual(due_triggers(
            match(status="in", phase="2h", minute=70),
            KICKOFF + 85 * 60, fired), [])

    def test_failed_post_not_marked_retries(self):
        fired, poster = {}, FakePoster(statuses=(500, 500, 500))
        log = run_once([match()], KICKOFF - 6 * 3600, fired, poster,
                       sleep=lambda s: None)
        self.assertEqual(log[0]["action"], "failed_will_retry_next_scan")
        self.assertNotIn("m1:EARLY", fired)
        poster2 = FakePoster()
        log2 = run_once([match()], KICKOFF - 6 * 3600 + 60, fired, poster2)
        self.assertEqual(log2[0]["action"], "fired")

    def test_evaluate_without_odds_fail_closed(self):
        fired, poster = {}, FakePoster()
        log = run_once([match(odds_data=[])], KICKOFF - 6 * 3600,
                       fired, poster)
        self.assertEqual(log[0]["action"], "skip_no_odds")
        self.assertEqual(poster.calls, [])
        self.assertEqual(fired, {})

    def test_league_code_string_becomes_league_name(self):
        payload = build_payload(match(league="eng.1"), "EARLY")
        self.assertNotIn("league", payload["match_data"])
        self.assertEqual(payload["match_data"]["league_name"], "eng.1")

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
        self.assertEqual(payload["trigger"], "HALF_TIME")
        self.assertEqual(payload["endpoint"], "/api/predictions/evaluate")
        self.assertNotIn("match", payload)
        self.assertNotIn("web_match_id", payload)


class TestWebMatchId(unittest.TestCase):
    """web_match_id thắng match_id/id nội bộ ở due/build/run/state."""

    def web_match(self, **kw):
        return match(match_id="internal-1", web_match_id="web-9", **kw)

    def test_web_id_wins_payload_log_and_state(self):
        fired, poster = {}, FakePoster()
        log = run_once([self.web_match()], KICKOFF - 6 * 3600, fired, poster)
        self.assertEqual(log[0]["action"], "fired")
        self.assertEqual(log[0]["match_id"], "web-9")
        self.assertEqual(log[0]["web_match_id"], "web-9")
        payload = poster.calls[0]
        self.assertEqual(payload["match_id"], "web-9")
        self.assertEqual(payload["web_match_id"], "web-9")
        self.assertEqual(payload["match_data"]["web_match_id"], "web-9")
        self.assertEqual(list(fired), ["web-9:EARLY"])
        self.assertEqual(fired["web-9:EARLY"]["web_match_id"], "web-9")
        # Vòng sau không bắn trùng theo ID chuẩn.
        log2 = run_once([self.web_match()], KICKOFF - 5 * 3600, fired, poster)
        self.assertEqual(log2, [])
        self.assertEqual(len(poster.calls), 1)

    def test_due_checks_state_by_web_id_not_internal(self):
        m = self.web_match()
        # State cũ khóa theo ID nội bộ không chặn mốc theo ID chuẩn:
        # dự đoán cũ nằm dưới ID web không đọc được, phải bắn lại đúng ID.
        items = due_triggers(m, KICKOFF - 5 * 3600, {"internal-1:EARLY": {}})
        self.assertEqual([i["trigger"] for i in items], ["EARLY"])
        items = due_triggers(m, KICKOFF - 5 * 3600, {"web-9:EARLY": {}})
        self.assertEqual(items, [])

    def test_web_id_only_and_inside_match_data(self):
        only_web = match(web_match_id="web-only")
        del only_web["match_id"]
        fired, poster = {}, FakePoster()
        log = run_once([only_web], KICKOFF - 6 * 3600, fired, poster)
        self.assertEqual(log[0]["action"], "fired")
        self.assertEqual(poster.calls[0]["match_id"], "web-only")
        self.assertIn("web-only:EARLY", fired)

        in_md = match(match_data={"home": {}, "away": {},
                                  "web_match_id": "web-md"})
        payload = build_payload(in_md, "EARLY")
        self.assertEqual(payload["match_id"], "web-md")
        self.assertEqual(payload["web_match_id"], "web-md")

    def test_numeric_web_id_canonicalized_to_str(self):
        fired, poster = {}, FakePoster()
        run_once([match(web_match_id=12345)], KICKOFF - 6 * 3600,
                 fired, poster)
        self.assertEqual(poster.calls[0]["match_id"], "12345")
        self.assertIn("12345:EARLY", fired)

    def test_state_file_roundtrip_keeps_web_key(self):
        fired, poster = {}, FakePoster()
        run_once([self.web_match(status="FT")], KICKOFF + 2 * 3600,
                 fired, poster)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "state.json")
            save_state(path, fired)
            loaded = load_state(path)
        self.assertIn("web-9:FINISHED", loaded)
        poster2 = FakePoster()
        log = run_once([self.web_match(status="FT")], KICKOFF + 3 * 3600,
                       loaded, poster2)
        self.assertEqual(log, [])
        self.assertEqual(poster2.calls, [])

    def test_snapshot_uses_web_id(self):
        snapshot = {"matches": [
            {"match_id": "internal-1", "web_match_id": "web-9",
             "home": "A", "away": "B", "kickoff": KICKOFF,
             "candidates": []}]}
        payload = worker.run_snapshot_once(snapshot, now=KICKOFF - 7 * 3600)
        result = payload["results"][0]
        self.assertEqual(result["match_id"], "web-9")
        self.assertEqual(result["web_match_id"], "web-9")
        self.assertTrue(result["in_ledger"])


class TestFinishedTrigger(unittest.TestCase):
    def finished_match(self, **kw):
        base = {"status": "FT", "minute": 90,
                "match_data": {"home": {}, "away": {},
                               "score": {"home": 2, "away": 1}}}
        base.update(kw)
        return match(**base)

    def test_finished_fires_once_with_match_in_payload(self):
        m = self.finished_match(web_match_id="web-9")
        fired = {"web-9:EARLY": {}, "web-9:LINEUP_CONFIRMED": {},
                 "web-9:HALF_TIME": {}}
        poster = FakePoster()
        log = run_once([m], KICKOFF + 2 * 3600, fired, poster)
        self.assertEqual([(e["trigger"], e["action"]) for e in log],
                         [("FINISHED", "fired")])
        self.assertEqual(log[0]["match_id"], "web-9")
        payload = poster.calls[0]
        self.assertEqual(payload["match_id"], "web-9")
        self.assertEqual(payload["web_match_id"], "web-9")
        self.assertEqual(payload["trigger"], "FINISHED")
        self.assertEqual(payload["endpoint"], "/api/predictions/finished")
        self.assertEqual(payload["match"], m)
        self.assertEqual(payload["match"]["match_data"]["score"],
                         {"home": 2, "away": 1})
        self.assertEqual(payload["match_data"]["status"], "FT")
        self.assertIn("web-9:FINISHED", fired)
        # Payload là bản sao: sửa payload không đụng trận gốc.
        payload["match"]["status"] = "NS"
        self.assertEqual(m["status"], "FT")
        # Đúng 1 lần/trận: vòng sau im lặng.
        log2 = run_once([m], KICKOFF + 5 * 3600, fired, poster)
        self.assertEqual(log2, [])
        self.assertEqual(len(poster.calls), 1)

    def test_finished_statuses_all_due(self):
        for status in ("FT", "AET", "PEN", "FINISHED", "full", "post"):
            with self.subTest(status=status):
                items = due_triggers(self.finished_match(status=status),
                                     KICKOFF + 3 * 3600, {})
                self.assertEqual([(i["trigger"], i["due"]) for i in items],
                                 [("FINISHED", True)])
                payload = build_payload(self.finished_match(status=status),
                                        "FINISHED")
                self.assertEqual(payload["match_data"]["status"],
                                 status if status in ("FT", "AET", "PEN",
                                                      "FINISHED") else "FT")

    def test_finished_suppresses_earlier_triggers(self):
        # Trận nhảy thẳng tới FT trong cửa sổ HT: chỉ chốt sổ, không
        # bắn bù EARLY/LINEUP/HALF_TIME.
        fired, poster = {}, FakePoster()
        log = run_once([self.finished_match()], KICKOFF + 55 * 60,
                       fired, poster)
        self.assertEqual([e["trigger"] for e in log], ["FINISHED"])
        self.assertEqual(len(poster.calls), 1)
        self.assertEqual(list(fired), ["m1:FINISHED"])

    def test_finished_without_kickoff_still_fires(self):
        m = self.finished_match(web_match_id="web-9")
        del m["kickoff"]
        fired, poster = {}, FakePoster()
        log = run_once([m], KICKOFF + 2 * 3600, fired, poster)
        self.assertEqual(log[0]["action"], "fired")
        self.assertIn("web-9:FINISHED", fired)

    def test_finished_failed_post_retries_next_scan(self):
        fired, poster = {}, FakePoster(statuses=(500, 500, 500))
        log = run_once([self.finished_match()], KICKOFF + 2 * 3600,
                       fired, poster, sleep=lambda s: None)
        self.assertEqual(log[0]["action"], "failed_will_retry_next_scan")
        self.assertNotIn("m1:FINISHED", fired)
        poster2 = FakePoster()
        log2 = run_once([self.finished_match()], KICKOFF + 2 * 3600 + 60,
                        fired, poster2)
        self.assertEqual(log2[0]["action"], "fired")
        self.assertIn("m1:FINISHED", fired)

    def test_finished_dry_run_no_post_no_mark(self):
        fired, poster = {}, FakePoster()
        log = run_once([self.finished_match()], KICKOFF + 2 * 3600,
                       fired, poster, dry_run=True)
        self.assertEqual([(e["trigger"], e["action"]) for e in log],
                         [("FINISHED", "dry_run")])
        self.assertEqual(poster.calls, [])
        self.assertEqual(fired, {})

    def test_no_id_at_all_skips_even_when_finished(self):
        m = self.finished_match()
        del m["match_id"]
        items = due_triggers(m, KICKOFF + 2 * 3600, {})
        self.assertEqual([(i["trigger"], i["due"]) for i in items],
                         [(None, False)])


class _FakeResponse:
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return b'{"ok": true}'


class TestPostRouting(unittest.TestCase):
    def capture(self, fn, payload):
        seen = {}

        def fake_urlopen(req, timeout=None):
            seen["url"] = req.full_url
            seen["body"] = json.loads(req.data.decode("utf-8"))
            return _FakeResponse()

        with mock.patch.object(worker.urllib.request, "urlopen",
                               fake_urlopen):
            status, _ = fn("http://api.test:8000/", payload)
        self.assertEqual(status, 200)
        return seen

    def test_post_payload_routes_finished_to_finished_endpoint(self):
        m = match(status="FT", web_match_id="web-9",
                  match_data={"home": {}, "away": {}})
        payload = build_payload(m, "FINISHED")
        seen = self.capture(post_payload, payload)
        self.assertEqual(seen["url"],
                         "http://api.test:8000/api/predictions/finished")
        self.assertEqual(seen["body"]["match"]["web_match_id"], "web-9")
        self.assertEqual(seen["body"]["match_id"], "web-9")
        self.assertEqual(seen["body"]["web_match_id"], "web-9")
        # Khóa định tuyến nội bộ không gửi lên API.
        self.assertNotIn("trigger", seen["body"])
        self.assertNotIn("endpoint", seen["body"])

    def test_post_payload_routes_evaluate_and_post_finished(self):
        seen = self.capture(post_payload, build_payload(match(), "EARLY"))
        self.assertEqual(seen["url"],
                         "http://api.test:8000/api/predictions/evaluate")
        # Thiếu endpoint nhưng trigger FINISHED vẫn tới /finished.
        seen = self.capture(post_payload, {"trigger": "FINISHED",
                                           "match_id": "m1", "match": {}})
        self.assertTrue(seen["url"].endswith("/api/predictions/finished"))
        seen = self.capture(post_finished, {"match_id": "m1", "match": {}})
        self.assertTrue(seen["url"].endswith("/api/predictions/finished"))


if __name__ == "__main__":
    unittest.main()
