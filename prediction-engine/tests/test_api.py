"""Test src/api.py FastAPI (bản Sếp gửi 23:04 01/01/2027).

POST /api/predictions/evaluate tính + lưu DB, GET /api/predictions/{id}
trả Top 1-2 gần nhất kể cả odds khóa (SWR), trận chưa evaluate -> 404.
Cần fastapi + httpx (TestClient); thiếu thì skip, không bịa đã chạy.
Chạy từ gốc muse-prediction-engine:
PYTHONPATH=.deps python3 -m unittest tests.test_api -v
"""
import copy
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".deps"))

# Module-level app trong src/api.py tạo DB mặc định lúc import: trỏ env
# sang file tạm trước khi import rồi gỡ env, tránh ghi DB thật và tránh
# làm bẩn test pipeline (pipeline đọc MUSE_PREDICTIONS_DB).
os.environ["MUSE_PREDICTIONS_DB"] = os.path.join(
    tempfile.mkdtemp(prefix="muse-api-module-"), "module.db")
try:
    from fastapi.testclient import TestClient  # noqa: E402
    from src.api import create_app  # noqa: E402  (nạp lười src/api.py)
    _HAS_FASTAPI = True
except ImportError:
    _HAS_FASTAPI = False
finally:
    os.environ.pop("MUSE_PREDICTIONS_DB", None)

from tests.test_adapter import RAW_MATCH, RAW_ODDS  # noqa: E402


@unittest.skipUnless(_HAS_FASTAPI, "fastapi/httpx chưa cài (.deps)")
class TestFastApi(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = os.path.join(self.tmp.name, "pred.db")
        self.client = TestClient(create_app(db_path=self.db))

    def tearDown(self):
        self.tmp.cleanup()

    def _evaluate(self, match_id="norwich_lincoln", match=None, odds=None):
        return self.client.post("/api/predictions/evaluate", json={
            "match_id": match_id,
            "match_data": copy.deepcopy(match or RAW_MATCH),
            "odds_data": copy.deepcopy(RAW_ODDS if odds is None else odds),
        })

    def test_health_and_404_before_evaluate(self):
        self.assertEqual(self.client.get("/health").status_code, 200)
        res = self.client.get("/api/predictions/chua_co")
        self.assertEqual(res.status_code, 404)

    def test_evaluate_then_get_top_picks(self):
        res = self._evaluate()
        self.assertEqual(res.status_code, 200, res.text)
        body = res.json()
        self.assertEqual(body["phase"], "LINEUP_CONFIRMED")
        self.assertEqual(len(body["top_picks"]), 2)
        self.assertTrue(body["storage"]["persistent"])

        got = self.client.get("/api/predictions/norwich_lincoln")
        self.assertEqual(got.status_code, 200)
        self.assertEqual(
            [p["selection"] for p in got.json()["top_picks"]],
            [p["selection"] for p in body["top_picks"]])

    def test_odds_locked_swr_keeps_picks_and_no_history_spam(self):
        first = self._evaluate().json()
        live = copy.deepcopy(RAW_MATCH)
        live.update({"status": "LIVE", "minute": 14})
        locked = self._evaluate(match=live, odds=[]).json()
        self.assertTrue(locked["odds_suspended"])
        self.assertTrue(locked["ui_status"]["is_updating"])
        self.assertEqual(
            [p["selection"] for p in locked["top_picks"]],
            [p["selection"] for p in first["top_picks"]])
        # GET sau khóa odds vẫn không rỗng.
        got = self.client.get("/api/predictions/norwich_lincoln").json()
        self.assertEqual(len(got["top_picks"]), 2)
        # Chạy lại cùng kèo không nhân đôi pick_history.
        self._evaluate()
        storage = self.client.app.state.storage
        history = storage.get_pick_history("norwich_lincoln")
        self.assertEqual(len(history), 2)

    def test_restart_new_app_reads_sqlite(self):
        self._evaluate()
        client2 = TestClient(create_app(db_path=self.db))
        got = client2.get("/api/predictions/norwich_lincoln")
        self.assertEqual(got.status_code, 200)
        self.assertEqual(len(got.json()["top_picks"]), 2)

    def test_validation_422(self):
        res = self.client.post("/api/predictions/evaluate",
                               json={"match_id": "", "match_data": {}})
        self.assertEqual(res.status_code, 422)
        res = self.client.post("/api/predictions/evaluate",
                               json={"match_id": "x"})
        self.assertEqual(res.status_code, 422)


if __name__ == "__main__":
    unittest.main()
