"""Test src/storage.py (bản Sếp gửi 23:04 01/01/2027) + nối pipeline.

SQLite bền vững qua restart, pick_history, Redis lỗi/thiếu thư viện rơi
về SQLite, pipeline mới (server restart) vẫn SWR giữ kèo cũ khi odds khóa.
Chạy từ gốc muse-prediction-engine:
python3 -m unittest tests.test_storage -v
"""
import copy
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.pipeline import MusePredictionPipeline  # noqa: E402
from src.storage import PredictionStorage  # noqa: E402
from tests.test_pipeline import BASE_CTX, ODDS  # noqa: E402

PAYLOAD = {
    "match_id": "m1", "phase": "LINEUP_CONFIRMED", "minute": 0,
    "score": "0-0", "updated_at": "2027-01-01T16:04:00+00:00",
    "top_picks": [
        {"rank": 1, "market_group": "CORNERS_OU", "period": "FT",
         "selection": "Tài Góc 9.5 Cả Trận", "odds": 1.88,
         "model_prob": 0.541, "edge": 0.03, "confidence_score": 37.6,
         "tier": "THAM KHẢO"},
        {"rank": 2, "market_group": "HDC", "period": "FT",
         "selection": "Norwich chấp -0.75 Cả Trận", "odds": 1.92,
         "model_prob": 0.52, "edge": 0.01, "confidence_score": 29.6,
         "tier": "THAM KHẢO"},
    ],
}


class TestStorage(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = os.path.join(self.tmp.name, "sub", "pred.db")

    def tearDown(self):
        self.tmp.cleanup()

    def test_save_get_survives_restart_and_history(self):
        store = PredictionStorage(db_path=self.db)
        store.save_state("m1", copy.deepcopy(PAYLOAD))
        # Instance mới cùng file = server restart.
        reopened = PredictionStorage(db_path=self.db)
        state = reopened.get_latest_state("m1")
        self.assertEqual(state["phase"], "LINEUP_CONFIRMED")
        self.assertEqual([p["selection"] for p in state["top_picks"]],
                         [p["selection"] for p in PAYLOAD["top_picks"]])
        history = reopened.get_pick_history("m1")
        self.assertEqual(len(history), 2)
        self.assertEqual(history[0]["rank"], 2)  # mới nhất trước
        self.assertAlmostEqual(history[1]["odds"], 1.88)
        self.assertEqual(history[1]["tier"], "THAM KHẢO")
        self.assertIsNone(reopened.get_latest_state("khong-co"))

    def test_upsert_updates_state_without_history_when_disabled(self):
        store = PredictionStorage(db_path=self.db)
        store.save_state("m1", copy.deepcopy(PAYLOAD))
        newer = {**copy.deepcopy(PAYLOAD), "phase": "HALF_TIME",
                 "minute": 45, "score": "1-0",
                 "updated_at": "2027-01-01T17:00:00+00:00"}
        store.save_state("m1", newer, log_history=False)
        state = store.get_latest_state("m1")
        self.assertEqual((state["phase"], state["minute"], state["score"]),
                         ("HALF_TIME", 45, "1-0"))
        self.assertEqual(len(store.get_pick_history("m1")), 2)

    def test_memory_db_and_none_fields_do_not_crash(self):
        store = PredictionStorage(db_path=":memory:")
        payload = {"phase": "EARLY", "minute": None, "score": None,
                   "updated_at": "",
                   "top_picks": [{"selection": "X", "odds": 1.9,
                                  "model_prob": None, "edge": None,
                                  "confidence_score": None, "tier": None}]}
        store.save_state("m9", payload)
        self.assertEqual(store.get_latest_state("m9")["top_picks"][0]
                         ["selection"], "X")
        self.assertEqual(store.get_pick_history("m9")[0]["tier"],
                         "THAM KHẢO")

    def test_redis_unavailable_falls_back_to_sqlite(self):
        store = PredictionStorage(
            db_path=self.db, redis_url="redis://127.0.0.1:63999/0")
        self.assertIsNone(store.redis_client)
        self.assertNotEqual(store.redis_status, "connected")
        store.save_state("m1", copy.deepcopy(PAYLOAD))
        self.assertEqual(store.get_latest_state("m1")["match_id"], "m1")


class TestPipelineStorage(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = os.path.join(self.tmp.name, "pred.db")
        # Env deploy không được rò vào test.
        self._env = os.environ.pop("MUSE_PREDICTIONS_DB", None)

    def tearDown(self):
        if self._env is not None:
            os.environ["MUSE_PREDICTIONS_DB"] = self._env
        self.tmp.cleanup()

    def test_pipeline_persists_and_restart_swr_keeps_picks(self):
        pipe = MusePredictionPipeline(max_picks=2, storage_path=self.db)
        first = pipe.run_match("m1", copy.deepcopy(BASE_CTX),
                               copy.deepcopy(ODDS))
        self.assertTrue(first["storage"]["persistent"])
        self.assertTrue(first["storage"]["history_logged"])
        self.assertEqual(
            len(PredictionStorage(db_path=self.db).get_pick_history("m1")),
            len(first["top_picks"]))

        # Server restart: pipeline mới, RAM trống, odds đang khóa phút 14
        # -> vẫn giữ kèo từ SQLite, khung không trống.
        pipe2 = MusePredictionPipeline(max_picks=2, storage_path=self.db)
        live = {**copy.deepcopy(BASE_CTX), "phase": "IN_PLAY",
                "live": {"minute": 14, "home_score": 0, "away_score": 0}}
        res = pipe2.run_match("m1", live, odds_feed=None,
                              is_odds_suspended=True)
        self.assertTrue(res["odds_suspended"])
        self.assertTrue(res["storage"]["persistent"])
        self.assertEqual([p["selection"] for p in res["top_picks"]],
                         [p["selection"] for p in first["top_picks"]])

    def test_rerun_same_picks_does_not_duplicate_history(self):
        pipe = MusePredictionPipeline(max_picks=2, storage_path=self.db)
        pipe.run_match("m1", copy.deepcopy(BASE_CTX), copy.deepcopy(ODDS))
        again = pipe.run_match("m1", copy.deepcopy(BASE_CTX),
                               copy.deepcopy(ODDS))
        self.assertFalse(again["storage"]["history_logged"])
        self.assertEqual(
            len(PredictionStorage(db_path=self.db).get_pick_history("m1")), 2)

    def test_no_storage_configured_stays_memory_only(self):
        pipe = MusePredictionPipeline(max_picks=2)
        res = pipe.run_match("m1", copy.deepcopy(BASE_CTX),
                             copy.deepcopy(ODDS))
        self.assertEqual(res["storage"],
                         {"persistent": False, "mode": "memory"})
        self.assertFalse(os.path.exists(self.db))


if __name__ == "__main__":
    unittest.main()
