"""Test GET /api/stats/winrate + chấm kết quả pick_history.

Sếp yêu cầu 23:06 01/01/2027: thống kê tỷ lệ ăn thực tế từng nhãn
🟢 TÍN CAO / 🟡 CÂN NHẮC / ⚪ THAM KHẢO từ pick_history.
Chạy từ gốc muse-prediction-engine:
PYTHONPATH=.deps python3 -m unittest tests.test_stats_winrate -v
"""
import os
import sqlite3
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".deps"))

from src.storage import PredictionStorage  # noqa: E402

try:
    from fastapi.testclient import TestClient  # noqa: E402
    from src.api import create_app  # noqa: E402
    _HAS_FASTAPI = True
except ImportError:
    _HAS_FASTAPI = False


def payload(match_id, phase, picks, updated_at="2027-01-01T16:00:00+00:00"):
    return {"match_id": match_id, "phase": phase, "minute": 0,
            "score": "0-0", "updated_at": updated_at, "top_picks": picks}


def pick(rank, tier, odds=2.0, prob=0.55, score=80.0, edge=0.05,
         selection="Kèo mẫu", market="OU", period="FT"):
    return {"rank": rank, "market_group": market, "period": period,
            "selection": selection, "odds": odds, "model_prob": prob,
            "edge": edge, "confidence_score": score, "tier": tier}


class TestWinrateStorage(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = os.path.join(self.tmp.name, "pred.db")
        self.store = PredictionStorage(db_path=self.db)

    def tearDown(self):
        self.tmp.cleanup()

    def _ids(self, match_id):
        rows = self.store.get_pick_history(match_id, limit=100)
        return [row["id"] for row in reversed(rows)]

    def test_empty_and_pending_winrate_is_null_not_zero(self):
        stats = self.store.get_winrate_stats()
        self.assertEqual([t["badge"] for t in stats["tiers"]],
                         ["🟢 TÍN CAO", "🟡 CÂN NHẮC", "⚪ THAM KHẢO"])
        self.assertTrue(all(t["win_rate"] is None
                            for t in stats["tiers"]))
        self.store.save_state("m1", payload("m1", "EARLY",
                                            [pick(1, "HIGH")]))
        tier = self.store.get_winrate_stats()["tiers"][0]
        self.assertEqual((tier["total_picks"], tier["pending_picks"],
                          tier["graded_picks"]), (1, 1, 0))
        self.assertIsNone(tier["win_rate"])
        self.assertIsNone(tier["roi"])

    def test_settled_stats_by_tier_aliases_and_quarter_results(self):
        # HIGH + nhãn tiếng Việt phải gộp cùng TÍN CAO.
        self.store.save_state("m1", payload("m1", "LINEUP_CONFIRMED", [
            pick(1, "HIGH", odds=2.0, prob=0.70, score=82),
            pick(2, "TÍN CAO", odds=1.8, prob=0.66, score=78),
        ]))
        self.store.save_state("m2", payload("m2", "LINEUP_CONFIRMED", [
            pick(1, "MEDIUM", odds=2.0, prob=0.60, score=65),
            pick(2, "CÂN NHẮC", odds=2.0, prob=0.59, score=62),
        ]))
        self.store.save_state("m3", payload("m3", "EARLY", [
            pick(1, "LOW", odds=2.0, prob=0.52, score=40),
            pick(2, "THAM KHẢO", odds=2.0, prob=0.51, score=35),
        ]))
        ids = self._ids("m1") + self._ids("m2") + self._ids("m3")
        results = ["WIN", "HALF_WIN", "PUSH", "HALF_LOSE", "LOSE", "VOID"]
        self.store.settle_picks([
            {"pick_id": pick_id, "result": result}
            for pick_id, result in zip(ids, results)])

        stats = self.store.get_winrate_stats()
        high, medium, low = stats["tiers"]
        # TÍN CAO: thắng + ăn nửa -> win_rate (1 + 0.5)/2, lãi 1 + 0.4.
        self.assertEqual((high["wins"], high["half_wins"]), (1, 1))
        self.assertAlmostEqual(high["win_rate"], 0.75)
        self.assertAlmostEqual(high["effective_win_rate"], 0.875)
        self.assertAlmostEqual(high["profit_units"], 1.4)
        self.assertAlmostEqual(high["roi"], 0.7)
        # CÂN NHẮC: hòa tiền không vào mẫu số win_rate, thua nửa tính.
        self.assertEqual((medium["pushes"], medium["half_loses"]), (1, 1))
        self.assertAlmostEqual(medium["win_rate"], 0.0)
        self.assertAlmostEqual(medium["effective_win_rate"], 0.375)
        self.assertAlmostEqual(medium["profit_units"], -0.5)
        # THAM KHẢO: thua + hủy kèo -> mẫu số graded chỉ 1.
        self.assertEqual((low["losses"], low["voids"],
                          low["graded_picks"]), (1, 1, 1))
        self.assertAlmostEqual(low["win_rate"], 0.0)
        self.assertAlmostEqual(low["roi"], -1.0)
        self.assertEqual(stats["overall"]["graded_picks"], 5)
        self.assertEqual(stats["overall"]["pending_picks"], 0)

    def test_filters_and_dedupe_scope(self):
        self.store.save_state("m1", payload(
            "m1", "EARLY", [pick(1, "HIGH")],
            updated_at="2027-01-01T10:00:00+00:00"))
        self.store.save_state("m1", payload(
            "m1", "LINEUP_CONFIRMED", [pick(1, "HIGH")],
            updated_at="2027-01-01T15:00:00+00:00"))
        ids = self._ids("m1")
        self.store.settle_pick(ids[0], "LOSE")
        self.store.settle_pick(ids[1], "WIN")

        all_stats = self.store.get_winrate_stats(rank=1)
        self.assertEqual(all_stats["tiers"][0]["graded_picks"], 2)
        latest = self.store.get_winrate_stats(
            rank=1, scope="latest_per_match_rank")
        self.assertEqual(latest["tiers"][0]["graded_picks"], 1)
        self.assertAlmostEqual(latest["tiers"][0]["win_rate"], 1.0)
        early = self.store.get_winrate_stats(phase="EARLY")
        self.assertAlmostEqual(early["tiers"][0]["win_rate"], 0.0)
        since = self.store.get_winrate_stats(
            since="2027-01-01T12:00:00+00:00")
        self.assertEqual(since["tiers"][0]["graded_picks"], 1)
        with self.assertRaises(ValueError):
            self.store.get_winrate_stats(scope="sai")
        with self.assertRaises(ValueError):
            self.store.get_winrate_stats(since="khong-phai-ngay")

    def test_settle_batch_is_atomic_and_validates(self):
        self.store.save_state("m1", payload("m1", "EARLY",
                                            [pick(1, "HIGH")]))
        pick_id = self._ids("m1")[0]
        with self.assertRaises(KeyError):
            self.store.settle_picks([
                {"pick_id": pick_id, "result": "WIN"},
                {"pick_id": 999999, "result": "WIN"},
            ])
        # Lô lỗi thì dòng đầu cũng chưa được chấm.
        self.assertIsNone(self.store.get_pick_history("m1")[0]["result"])
        with self.assertRaises(ValueError):
            self.store.settle_pick(pick_id, "MAYBE")
        self.assertIsNone(self.store.settle_pick(999999, "WIN"))

    def test_old_db_without_result_columns_migrates(self):
        old_db = os.path.join(self.tmp.name, "old.db")
        conn = sqlite3.connect(old_db)
        conn.execute("""
            CREATE TABLE pick_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                match_id TEXT NOT NULL, phase TEXT NOT NULL,
                captured_at TEXT NOT NULL, rank INTEGER NOT NULL,
                market_group TEXT NOT NULL, period TEXT NOT NULL,
                selection TEXT NOT NULL, odds REAL NOT NULL,
                model_prob REAL NOT NULL, edge REAL NOT NULL,
                confidence_score REAL NOT NULL, tier TEXT NOT NULL)
        """)
        conn.execute(
            "INSERT INTO pick_history VALUES (1, 'm1', 'EARLY', "
            "'2027-01-01T10:00:00+00:00', 1, 'OU', 'FT', 'Tài 2.5', "
            "1.9, 0.55, 0.03, 80, 'HIGH')")
        conn.commit()
        conn.close()

        store = PredictionStorage(db_path=old_db)
        stats = store.get_winrate_stats()
        self.assertEqual(stats["tiers"][0]["pending_picks"], 1)
        settled = store.settle_pick(1, "thắng")
        self.assertEqual(settled["result"], "WIN")
        self.assertAlmostEqual(settled["profit_units"], 0.9)
        self.assertAlmostEqual(
            store.get_winrate_stats()["tiers"][0]["win_rate"], 1.0)


@unittest.skipUnless(_HAS_FASTAPI, "fastapi/httpx chưa cài (.deps)")
class TestWinrateApi(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = os.path.join(self.tmp.name, "pred.db")
        self.client = TestClient(create_app(db_path=self.db))

    def tearDown(self):
        self.tmp.cleanup()

    def test_get_winrate_empty_then_settle_then_stats(self):
        res = self.client.get("/api/stats/winrate")
        self.assertEqual(res.status_code, 200, res.text)
        body = res.json()
        self.assertEqual(len(body["tiers"]), 3)
        self.assertTrue(all(t["win_rate"] is None
                            for t in body["tiers"]))

        storage = self.client.app.state.storage
        storage.save_state("m1", payload("m1", "LINEUP_CONFIRMED", [
            pick(1, "HIGH", odds=2.0), pick(2, "LOW", odds=2.0)]))
        ids = [row["id"] for row in
               reversed(storage.get_pick_history("m1"))]
        settled = self.client.post("/api/stats/settle", json={
            "settlements": [
                {"pick_id": ids[0], "result": "WIN"},
                {"pick_id": ids[1], "result": "LOSE"},
            ]})
        self.assertEqual(settled.status_code, 200, settled.text)
        self.assertEqual(settled.json()["count"], 2)

        stats = self.client.get(
            "/api/stats/winrate", params={"rank": 1}).json()
        self.assertAlmostEqual(stats["tiers"][0]["win_rate"], 1.0)
        self.assertEqual(stats["tiers"][2]["total_picks"], 0)
        self.assertEqual(stats["filters"]["rank"], 1)

    def test_settle_errors_and_bad_filter(self):
        missing = self.client.post("/api/stats/settle", json={
            "settlements": [{"pick_id": 424242, "result": "WIN"}]})
        self.assertEqual(missing.status_code, 404)
        storage = self.client.app.state.storage
        storage.save_state("m1", payload("m1", "EARLY",
                                         [pick(1, "HIGH")]))
        pick_id = storage.get_pick_history("m1")[0]["id"]
        invalid = self.client.post("/api/stats/settle", json={
            "settlements": [{"pick_id": pick_id, "result": "MAYBE"}]})
        self.assertEqual(invalid.status_code, 422)
        bad_scope = self.client.get(
            "/api/stats/winrate", params={"scope": "sai"})
        self.assertEqual(bad_scope.status_code, 422)


if __name__ == "__main__":
    unittest.main()
