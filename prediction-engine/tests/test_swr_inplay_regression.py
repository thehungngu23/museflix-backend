"""Regression SWR chuyển pha IN_PLAY/HT (screenshot 22:02 02/01/2027).

Đang đá 0-0 phút 1, Dự đoán "đang cập nhật" trống kèo dù LINEUP đã có
kèo. Các đường cùng lớp phải giữ pick cũ tới khi có kèo mới:
- IN_PLAY/HT odds rỗng/khóa, candidate rỗng, ranker không pick:
  response + state đã lưu (GET) đều phase mới + is_updating + pick cũ,
  pick_history không nhân bản.
- storage.save_state không bao giờ để payload rỗng/lùi pha đè pick tốt.
- evaluate canonical theo web_match_id (frontend đọc theo ID này).
- worker không đánh dấu fired khi evaluate trả top_picks rỗng (còn
  cửa sổ thì vòng sau revalidate tiếp).
- service.rank_match candidate rỗng vẫn trả pick cũ SWR, không None.
Chạy: PYTHONPATH=.deps python3 -m unittest tests.test_swr_inplay_regression -v
"""
import copy
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".deps"))

from src.pipeline import MusePredictionPipeline  # noqa: E402
from src.service import PredictionService  # noqa: E402
from src.storage import PredictionStorage  # noqa: E402
from src.worker import run_once  # noqa: E402
from tests.test_pipeline import BASE_CTX, ODDS  # noqa: E402
from tests.test_ranker_state import KICKOFF, cand  # noqa: E402


def live_ctx(phase="IN_PLAY", minute=1):
    ctx = copy.deepcopy(BASE_CTX)
    ctx["phase"] = phase
    ctx["live"] = {"minute": minute, "home_score": 0, "away_score": 0}
    if phase == "HALF_TIME":
        ctx["live"].update({"ht_home_score": 0, "ht_away_score": 0})
    return ctx


class TestPipelineSwrPersisted(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = os.path.join(self.tmp.name, "pred.db")
        self.storage = PredictionStorage(db_path=self.db, supabase=False)
        self.pipe = MusePredictionPipeline(max_picks=2,
                                           storage=self.storage)
        self.first = self.pipe.run_match(
            "m1", copy.deepcopy(BASE_CTX), copy.deepcopy(ODDS))
        self.assertEqual(len(self.first["top_picks"]), 2)
        self.history_len = len(self.storage.get_pick_history("m1"))

    def tearDown(self):
        self.tmp.cleanup()

    def _assert_swr_state(self, res, phase, minute):
        picks = [p["selection"] for p in self.first["top_picks"]]
        self.assertEqual([p["selection"] for p in res["top_picks"]], picks)
        self.assertTrue(res["ui_status"]["is_updating"])
        # State frontend đọc (GET) phải là pha mới + đang cập nhật +
        # pick cũ, không kẹt payload LINEUP cũ / không rỗng.
        state = PredictionStorage(
            db_path=self.db, supabase=False).get_latest_state("m1")
        self.assertEqual(state["phase"], phase)
        self.assertEqual(state["minute"], minute)
        self.assertEqual(state["score"], "0-0")
        self.assertTrue(state["ui_status"]["is_updating"])
        self.assertTrue(state["kept_previous_picks"])
        self.assertEqual([p["selection"] for p in state["top_picks"]],
                         picks)
        # SWR không ghi thêm pick_history (cùng bộ kèo, chỉ đổi pha).
        self.assertEqual(len(self.storage.get_pick_history("m1")),
                         self.history_len)

    def test_inplay_empty_odds_keeps_lineup_picks_in_storage(self):
        res = self.pipe.run_match("m1", live_ctx(), odds_feed=[],
                                  is_odds_suspended=True)
        self._assert_swr_state(res, "IN_PLAY", 1)

    def test_inplay_no_candidates_keeps_lineup_picks_in_storage(self):
        # Odds có mặt nhưng market không engine nào map -> candidate rỗng.
        feed = [{"market_group": "UNKNOWN_MARKET", "sub_type": "X",
                 "period": "FT", "side": "OVER", "line": 1.5,
                 "selection_name": "?", "odds": 1.9,
                 "opposite_odds": [1.9], "opening_odds": None}]
        res = self.pipe.run_match("m1", live_ctx(minute=3), feed)
        self._assert_swr_state(res, "IN_PLAY", 3)

    def test_half_time_suspended_keeps_picks_in_storage(self):
        self.pipe.run_match("m1", live_ctx(), odds_feed=[],
                            is_odds_suspended=True)
        res = self.pipe.run_match("m1", live_ctx("HALF_TIME", 45),
                                  odds_feed=None, is_odds_suspended=True)
        self._assert_swr_state(res, "HALF_TIME", 45)

    def test_prev_picks_with_odd_alias_are_kept(self):
        # Payload cũ/đường ghi khác dùng "odd" thay "odds": vẫn là kèo
        # cũ hợp lệ, không bị lọc thành rỗng.
        legacy = copy.deepcopy(self.first)
        for pick in legacy["top_picks"]:
            pick["odd"] = pick.pop("odds")
        self.storage.save_state("m2", legacy, log_history=False)
        pipe = MusePredictionPipeline(max_picks=2, storage=self.storage)
        res = pipe.run_match("m2", live_ctx(), odds_feed=[],
                             is_odds_suspended=True)
        self.assertEqual(len(res["top_picks"]), 2)
        self.assertTrue(all(p["odds"] > 1.0 for p in res["top_picks"]))


class TestStorageGuard(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = os.path.join(self.tmp.name, "pred.db")
        self.storage = PredictionStorage(db_path=self.db, supabase=False)
        self.good = {
            "match_id": "m1", "phase": "LINEUP_CONFIRMED", "minute": 0,
            "score": "0-0", "updated_at": "2027-01-02T15:00:00+00:00",
            "top_picks": [{"rank": 1, "market_group": "HDC",
                           "period": "FT", "selection": "A -0.5",
                           "odds": 1.9, "model_prob": 0.55, "edge": 0.02,
                           "confidence_score": 65.0, "tier": "CÂN NHẮC"}]}
        self.storage.save_state("m1", copy.deepcopy(self.good))

    def tearDown(self):
        self.tmp.cleanup()

    def test_empty_payload_never_overwrites_picks(self):
        empty = {"match_id": "m1", "phase": "IN_PLAY", "minute": 1,
                 "score": "0-0",
                 "updated_at": "2027-01-02T15:01:00+00:00",
                 "ui_status": {"is_updating": True},
                 "top_picks": []}
        saved = self.storage.save_state("m1", empty, log_history=False)
        self.assertFalse(saved)
        state = self.storage.get_latest_state("m1")
        self.assertEqual(len(state["top_picks"]), 1)
        self.assertEqual(state["phase"], "LINEUP_CONFIRMED")

    def test_phase_regression_never_overwrites(self):
        inplay = copy.deepcopy(self.good)
        inplay.update({"phase": "IN_PLAY", "minute": 10,
                       "updated_at": "2027-01-02T15:10:00+00:00"})
        self.assertTrue(self.storage.save_state(
            "m1", inplay, log_history=False))
        stale_lineup = copy.deepcopy(self.good)
        stale_lineup["updated_at"] = "2027-01-02T15:11:00+00:00"
        self.assertFalse(self.storage.save_state(
            "m1", stale_lineup, log_history=False))
        self.assertEqual(
            self.storage.get_latest_state("m1")["phase"], "IN_PLAY")

    def test_supabase_fallback_on_local_miss(self):
        # Instance mới (SQLite trống) mà LINEUP đã mirror Supabase ở
        # instance khác sau lúc hydrate: đọc xuyên qua, không trống.
        row = {"match_id": "m9", "phase": "LINEUP_CONFIRMED",
               "minute": 0, "score": "0-0",
               "updated_at": "2027-01-02T15:00:00+00:00",
               "payload": dict(self.good, match_id="m9"),
               "pick_history": []}

        class FakeSupabase:
            status = "connected"
            last_error = None

            def list_predictions(self, limit=1000):
                return []

            def list_finished(self, limit=5000):
                return []

            def list_team_ratings(self, limit=5000):
                return []

            def list_team_rating_applied(self, limit=10000):
                return []

            def get_prediction(self, match_id):
                return row if match_id == "m9" else None

            def upsert_prediction(self, record):
                pass

        store = PredictionStorage(
            db_path=os.path.join(self.tmp.name, "fresh.db"),
            supabase=FakeSupabase())
        state = store.get_latest_state("m9")
        self.assertIsNotNone(state)
        self.assertEqual(len(state["top_picks"]), 1)


class TestWorkerRetryOnEmpty(unittest.TestCase):
    def test_empty_top_picks_not_fired_retries_next_scan(self):
        kick = 1_800_000_000.0
        match = {"match_id": "m1", "kickoff": kick, "status": "HT",
                 "minute": 45, "odds_data": [{"x": 1}],
                 "match_data": {"status": "HT", "minute": 45}}
        fired = {"m1:EARLY": {}, "m1:LINEUP_CONFIRMED": {}}
        responses = iter([(200, {"top_picks": [], "fail_closed": True}),
                          (200, {"top_picks": [{"selection": "x"}]})])
        poster = lambda payload: next(responses)  # noqa: E731
        # Evaluate 200 nhưng top_picks rỗng: vẫn ghi log fired (cron
        # đếm summary theo action) nhưng mốc chưa coi là xong — còn
        # cửa sổ HT thì vòng sau revalidate tiếp tới khi có kèo.
        log = run_once([match], kick + 50 * 60, fired, poster,
                       sleep=lambda s: None)
        self.assertEqual(log[0]["action"], "fired")
        self.assertEqual(log[0]["top_picks"], 0)
        log2 = run_once([match], kick + 55 * 60, fired, poster,
                        sleep=lambda s: None)
        self.assertEqual(log2[0]["action"], "fired")
        self.assertEqual(log2[0]["top_picks"], 1)
        # Đã có kèo: không bắn lại nữa.
        log3 = run_once([match], kick + 56 * 60, fired,
                        lambda payload: (200, {"top_picks": [{}]}),
                        sleep=lambda s: None)
        self.assertEqual(log3, [])


class TestServiceSwr(unittest.TestCase):
    def test_rank_match_empty_candidates_keeps_previous_pick(self):
        svc = PredictionService()
        svc.register({"match_id": "m1", "kickoff": KICKOFF,
                      "now": KICKOFF - 7 * 3600, "home": "A", "away": "B"})
        _, first = svc.rank_match("m1", {
            "now": KICKOFF - 40 * 60, "phase": "LINEUP_CONFIRMED",
            "lineup_confirmed": True,
            "context": {"script_tag": "open_game"},
            "candidates": [cand(engine="goals")]})
        self.assertIsNotNone(first["pick"])
        status, payload = svc.rank_match("m1", {
            "now": KICKOFF + 60, "phase": "IN_PLAY", "match_minute": 1,
            "context": {"script_tag": "open_game"},
            "candidates": [], "odds_locked": True})
        self.assertEqual(status, 200)
        self.assertIsNotNone(payload["pick"])
        self.assertEqual(payload["pick"]["selection"],
                         first["pick"]["selection"])
        self.assertTrue(payload["kept_stale"])
        self.assertTrue(payload["revalidate_pending"])
        self.assertTrue(payload["is_updating"])


# --- API canonical web_match_id (cần fastapi trong .deps) ---
os.environ.setdefault(
    "MUSE_PREDICTIONS_DB",
    os.path.join(tempfile.mkdtemp(prefix="muse-swr-module-"), "module.db"))
try:
    from fastapi.testclient import TestClient  # noqa: E402
    from src.api import create_app  # noqa: E402
    _HAS_FASTAPI = True
except ImportError:
    _HAS_FASTAPI = False
finally:
    os.environ.pop("MUSE_PREDICTIONS_DB", None)

from tests.test_adapter import RAW_MATCH, RAW_ODDS  # noqa: E402


@unittest.skipUnless(_HAS_FASTAPI, "fastapi/httpx chưa cài (.deps)")
class TestApiWebMatchId(unittest.TestCase):
    def test_evaluate_canonical_web_match_id_swr(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = TestClient(create_app(
                db_path=os.path.join(tmp, "pred.db"), supabase=False))
            body = {"match_id": "internal_123",
                    "web_match_id": "espn_eng_1_999",
                    "match_data": copy.deepcopy(RAW_MATCH),
                    "odds_data": copy.deepcopy(RAW_ODDS)}
            res = client.post("/api/predictions/evaluate", json=body)
            self.assertEqual(res.status_code, 200, res.text)
            self.assertEqual(res.json()["match_id"], "espn_eng_1_999")
            self.assertEqual(len(res.json()["top_picks"]), 2)
            # Frontend đọc theo web_match_id.
            got = client.get("/api/predictions/espn_eng_1_999")
            self.assertEqual(got.status_code, 200)
            self.assertEqual(len(got.json()["top_picks"]), 2)
            # IN_PLAY phút 1 odds rỗng: giữ kèo LINEUP, is_updating.
            live = copy.deepcopy(RAW_MATCH)
            live.update({"status": "LIVE", "minute": 1,
                         "home_score": 0, "away_score": 0})
            res2 = client.post("/api/predictions/evaluate", json={
                "match_id": "internal_123",
                "web_match_id": "espn_eng_1_999",
                "match_data": live, "odds_data": []})
            self.assertEqual(res2.status_code, 200, res2.text)
            self.assertEqual(len(res2.json()["top_picks"]), 2)
            self.assertTrue(res2.json()["ui_status"]["is_updating"])
            got2 = client.get("/api/predictions/espn_eng_1_999").json()
            self.assertEqual(got2["phase"], "IN_PLAY")
            self.assertEqual(len(got2["top_picks"]), 2)
            self.assertTrue(got2["ui_status"]["is_updating"])


if __name__ == "__main__":
    unittest.main()
