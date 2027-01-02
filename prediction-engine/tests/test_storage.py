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

    def _persist_payload(self, phase, selection, odds, minute=0,
                         confidence=50.0):
        return {
            "match_id": "m1", "phase": phase, "minute": minute,
            "score": "0-0",
            "updated_at": "2027-01-01T16:%02d:00+00:00" % (minute % 60),
            "top_picks": [
                {"rank": 1, "market_group": "CORNERS_OU", "period": "FT",
                 "selection": selection, "odds": odds,
                 "model_prob": 0.55, "edge": 0.02,
                 "confidence_score": confidence, "tier": "THAM KHẢO"},
                {"rank": 2, "market_group": "HDC", "period": "FT",
                 "selection": "Norwich chấp -0.75 Cả Trận",
                 "odds": round(odds + 0.04, 2),
                 "model_prob": 0.52, "edge": 0.01,
                 "confidence_score": confidence - 5,
                 "tier": "THAM KHẢO"},
            ],
        }

    def test_in_play_poll_90_minutes_odds_tick_no_duplicate_history(self):
        # Lỗi 3 (Sếp 23:23): worker poll IN_PLAY mỗi 60 giây, odds
        # nhảy từng phút nhưng selection giữ nguyên -> pick_history
        # chỉ 1 bộ dòng, không nhân bản ~90 bộ giống hệt làm sai
        # winrate. State hiện tại vẫn phải cập nhật odds mới nhất.
        pipe = MusePredictionPipeline(max_picks=2, storage_path=self.db)
        prev_state = {}
        logged = []
        for minute in range(1, 91):
            payload = self._persist_payload(
                "IN_PLAY", "Tài Góc 9.5 Cả Trận",
                odds=round(1.95 - minute * 0.005, 3), minute=minute,
                confidence=50.0 + minute * 0.1)
            pipe._persist_state("m1", payload, prev_state)
            logged.append(payload["storage"]["history_logged"])
            prev_state = copy.deepcopy(payload)
        self.assertEqual(logged, [True] + [False] * 89)
        store = PredictionStorage(db_path=self.db)
        self.assertEqual(len(store.get_pick_history("m1")), 2)
        latest = store.get_latest_state("m1")
        self.assertEqual(latest["minute"], 90)
        self.assertAlmostEqual(latest["top_picks"][0]["odds"], 1.50)

    def test_history_logged_only_on_phase_or_selection_change(self):
        pipe = MusePredictionPipeline(max_picks=2, storage_path=self.db)
        steps = [
            # (phase, selection, odds, kỳ vọng ghi lịch sử)
            ("EARLY", "Tài Góc 9.5 Cả Trận", 1.95, True),
            ("EARLY", "Tài Góc 9.5 Cả Trận", 1.90, False),   # odds nhảy
            ("LINEUP_CONFIRMED", "Tài Góc 9.5 Cả Trận", 1.88, True),
            ("LINEUP_CONFIRMED", "Tài Góc 9.5 Cả Trận", 1.85, False),
            ("LINEUP_CONFIRMED", "Xỉu Góc 10.5 Cả Trận", 1.92, True),
            ("IN_PLAY", "Xỉu Góc 10.5 Cả Trận", 1.80, True),  # đổi pha
            ("IN_PLAY", "Xỉu Góc 10.5 Cả Trận", 1.75, False),
            ("HALF_TIME", "Xỉu Góc 10.5 Cả Trận", 1.98, True),
            ("HALF_TIME", "Xỉu Góc 10.5 Cả Trận", 1.96, False),
        ]
        prev_state = {}
        for phase, selection, odds, expect_logged in steps:
            payload = self._persist_payload(phase, selection, odds)
            pipe._persist_state("m1", payload, prev_state)
            self.assertEqual(payload["storage"]["history_logged"],
                             expect_logged, (phase, selection, odds))
            prev_state = copy.deepcopy(payload)
        # 5 lần ghi x 2 kèo/lần = 10 dòng, không hơn.
        self.assertEqual(
            len(PredictionStorage(db_path=self.db).get_pick_history("m1")),
            10)

    def test_no_storage_configured_stays_memory_only(self):
        pipe = MusePredictionPipeline(max_picks=2)
        res = pipe.run_match("m1", copy.deepcopy(BASE_CTX),
                             copy.deepcopy(ODDS))
        self.assertEqual(res["storage"],
                         {"persistent": False, "mode": "memory"})
        self.assertFalse(os.path.exists(self.db))


if __name__ == "__main__":
    unittest.main()
