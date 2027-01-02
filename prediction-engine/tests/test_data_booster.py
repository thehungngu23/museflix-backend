"""Test src/collectors/data_booster.py: DataBooster trọng tài + H2H.

Chạy từ gốc muse-prediction-engine:
python3 -m unittest tests.test_data_booster -v
"""
import copy
import os
import sqlite3
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.collectors.data_booster import DataBooster  # noqa: E402

MATCH_1 = {
    "match_id": "m1", "date": "2026-08-15", "league": "eng.1",
    "home": "Arsenal", "away": "Chelsea",
    "home_goals": 2, "away_goals": 1,
    "referee": "Michael Oliver",
    "home_yellow": 2, "away_yellow": 3,
    "home_red": 0, "away_red": 1,
    "home_fouls": 10, "away_fouls": 14,
    "home_corners": 6, "away_corners": 4,
}
# Đảo sân so với MATCH_1, cùng trọng tài: điểm thẻ (1+2) + (2+0) = 5,
# phạm lỗi 12+11 = 23. Gộp 2 trận: avg_cards (7+5)/2=6, avg_fouls 47/2.
MATCH_2 = {
    "match_id": "m2", "date": "2026-12-20", "league": "eng.1",
    "home": "Chelsea", "away": "Arsenal",
    "home_goals": 1, "away_goals": 1,
    "referee": "Michael Oliver",
    "home_yellow": 1, "away_yellow": 2,
    "home_red": 1, "away_red": 0,
    "home_fouls": 12, "away_fouls": 11,
    "home_corners": 5, "away_corners": 7,
}


class TestDataBooster(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = os.path.join(self.tmp.name, "sub", "booster.db")
        self.booster = DataBooster(db_path=self.db)

    def tearDown(self):
        self.booster.close()
        self.tmp.cleanup()

    def test_init_auto_creates_dirs_and_table(self):
        self.assertTrue(os.path.isfile(self.db))
        conn = sqlite3.connect(self.db)
        try:
            tables = {r[0] for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")}
        finally:
            conn.close()
        self.assertIn("data_booster_finished_matches", tables)
        # Khởi tạo lại trên cùng file không lỗi, không mất dữ kiện.
        self.booster.process_finished_match(copy.deepcopy(MATCH_1))
        reopened = DataBooster(db_path=self.db)
        self.assertEqual(reopened.get_referee_stats("Michael Oliver")["n"], 1)
        reopened.initialize()
        reopened.close()

    def test_env_db_path_and_explicit_arg_wins(self):
        env_db = os.path.join(self.tmp.name, "env", "from-env.db")
        with mock.patch.dict(os.environ,
                             {"MUSE_DATA_BOOSTER_DB": env_db}):
            from_env = DataBooster()
            self.assertEqual(from_env.db_path, env_db)
            self.assertTrue(os.path.isfile(env_db))
            from_env.close()
            explicit = DataBooster(db_path=self.db)
            self.assertEqual(explicit.db_path, self.db)
            explicit.close()
        # Env sẵn có của pipeline cũng được dùng khi không có env riêng.
        shared = os.path.join(self.tmp.name, "shared.db")
        env = {"MUSE_PREDICTIONS_DB": shared}
        with mock.patch.dict(os.environ, env):
            os.environ.pop("MUSE_DATA_BOOSTER_DB", None)
            os.environ.pop("DATA_BOOSTER_DB_PATH", None)
            booster = DataBooster()
            self.assertEqual(booster.db_path, shared)
            booster.close()

    def test_process_returns_inserted_and_is_idempotent(self):
        self.assertIs(self.booster.process_finished_match(
            copy.deepcopy(MATCH_1)), True)
        self.assertIs(self.booster.process_finished_match(
            copy.deepcopy(MATCH_1)), False)
        # Cùng match_id nhưng số liệu khác: vẫn không ghi đè/đếm trùng.
        changed = {**copy.deepcopy(MATCH_1), "home_goals": 9,
                   "home_yellow": 9}
        self.assertIs(self.booster.process_finished_match(changed), False)
        ref = self.booster.get_referee_stats("Michael Oliver")
        self.assertEqual(ref["n"], 1)
        self.assertEqual(ref["avg_cards"], 7.0)  # (2+0) + (3+2)
        h2h = self.booster.get_h2h("Arsenal", "Chelsea")
        self.assertEqual(h2h["n"], 1)
        self.assertEqual(h2h["home_gf"], 2.0)

    def test_idempotent_without_id_by_date_league_pair(self):
        match = {k: v for k, v in MATCH_1.items() if k != "match_id"}
        self.assertTrue(self.booster.process_finished_match(
            copy.deepcopy(match)))
        self.assertFalse(self.booster.process_finished_match(
            copy.deepcopy(match)))
        # Trận lượt về khác ngày/đảo sân là trận khác, ghi được.
        reverse = {**copy.deepcopy(MATCH_2)}
        reverse.pop("match_id")
        self.assertTrue(self.booster.process_finished_match(reverse))
        self.assertEqual(self.booster.get_h2h("Arsenal", "Chelsea")["n"], 2)

    def test_referee_stats_aggregates_and_name_matching(self):
        self.booster.process_finished_match(copy.deepcopy(MATCH_1))
        self.booster.process_finished_match(copy.deepcopy(MATCH_2))
        ref = self.booster.get_referee_stats("  michael OLIVER ")
        self.assertEqual(ref["name"], "Michael Oliver")
        self.assertEqual((ref["n"], ref["matches"]), (2, 2))
        self.assertEqual(ref["avg_cards"], 6.0)
        self.assertEqual(ref["avg_card_points"], 6.0)
        self.assertEqual(ref["avg_yellow"], 4.0)
        self.assertEqual(ref["avg_red"], 1.0)
        self.assertEqual(ref["avg_fouls"], 23.5)
        self.assertEqual((ref["n_cards"], ref["n_fouls"]), (2, 2))
        # Alias + lọc giải.
        self.assertEqual(self.booster.get_referee(
            "Michael Oliver", league="eng.1")["n"], 2)
        self.assertIsNone(self.booster.get_referee_stats(
            "Michael Oliver", league="eng.2"))
        self.assertIsNone(self.booster.get_referee_stats("Không Có Ai"))
        self.assertIsNone(self.booster.get_referee_stats(None))

    def test_missing_stats_are_none_not_zero(self):
        bare = {"match_id": "bare", "date": "2026-09-01",
                "home": "Arsenal", "away": "Chelsea",
                "home_goals": 0, "away_goals": 0,
                "referee": "Michael Oliver"}
        self.booster.process_finished_match(bare)
        self.booster.process_finished_match(copy.deepcopy(MATCH_1))
        ref = self.booster.get_referee_stats("Michael Oliver")
        self.assertEqual(ref["n"], 2)
        # Chỉ 1 trận có thẻ/phạm lỗi: mẫu số là 1, không pha loãng bằng 0.
        self.assertEqual((ref["n_cards"], ref["avg_cards"]), (1, 7.0))
        self.assertEqual((ref["n_fouls"], ref["avg_fouls"]), (1, 24.0))
        h2h = self.booster.get_h2h("Arsenal", "Chelsea")
        self.assertEqual(h2h["n"], 2)
        self.assertEqual(h2h["n_corners"], 1)
        self.assertEqual(h2h["home_corners"], 6.0)

    def test_card_points_only_and_yellow_only(self):
        # Nguồn cấp thẳng card points: avg_cards có, vàng/đỏ để None.
        self.booster.process_finished_match({
            "match_id": "cp", "date": "2026-09-02", "home": "A FC",
            "away": "B FC", "home_goals": 1, "away_goals": 0,
            "referee": "Ref Points", "home_card_points": 3,
            "away_card_points": 2})
        ref = self.booster.get_referee_stats("Ref Points")
        self.assertEqual(ref["avg_cards"], 5.0)
        self.assertIsNone(ref["avg_yellow"])
        self.assertIsNone(ref["avg_fouls"])
        # Chỉ có vàng, không đỏ: không tự suy đỏ = 0 nên chưa có điểm thẻ.
        self.booster.process_finished_match({
            "match_id": "y", "date": "2026-09-03", "home": "A FC",
            "away": "B FC", "home_goals": 1, "away_goals": 0,
            "referee": "Ref Yellow", "home_yellow": 2, "away_yellow": 1})
        ref = self.booster.get_referee_stats("Ref Yellow")
        self.assertEqual(ref["avg_yellow"], 3.0)
        self.assertIsNone(ref["avg_cards"])
        self.assertEqual(ref["n_cards"], 0)

    def test_h2h_orientation_wins_and_engine_shapes(self):
        self.booster.process_finished_match(copy.deepcopy(MATCH_1))
        self.booster.process_finished_match(copy.deepcopy(MATCH_2))
        h2h = self.booster.get_h2h("Arsenal", "Chelsea")
        self.assertEqual(h2h["n"], 2)
        # Arsenal thắng 1 (sân nhà), hòa 1 (sân khách), chưa thua.
        self.assertEqual((h2h["home_wins"], h2h["draws"],
                          h2h["away_wins"]), (1, 1, 0))
        self.assertEqual((h2h["home_gf"], h2h["away_gf"]), (1.5, 1.0))
        # Điểm thẻ Arsenal: 2 rồi 2; Chelsea: 5 rồi 3.
        self.assertEqual((h2h["home_cf"], h2h["away_cf"]), (2.0, 4.0))
        # Góc Arsenal: 6 rồi 7; Chelsea: 4 rồi 5.
        self.assertEqual((h2h["home_corners"], h2h["away_corners"]),
                         (6.5, 4.5))
        self.assertEqual(h2h["goals"],
                         {"home_gf": 1.5, "away_gf": 1.0, "n": 2})
        self.assertEqual(h2h["cards"],
                         {"home_cf": 2.0, "away_cf": 4.0, "n": 2})
        self.assertEqual(h2h["corners"],
                         {"home_cf": 6.5, "away_cf": 4.5, "n": 2})
        # matches mới nhất trước, giữ nguyên sân gốc.
        self.assertEqual([m["match_id"] for m in h2h["matches"]],
                         ["m2", "m1"])
        self.assertEqual(h2h["matches"][0]["home"], "Chelsea")
        # Hỏi đảo phía thì mọi chỉ số đảo theo.
        rev = self.booster.get_h2h("Chelsea", "Arsenal")
        self.assertEqual((rev["home_wins"], rev["away_wins"]), (0, 1))
        self.assertEqual((rev["home_gf"], rev["away_gf"]), (1.0, 1.5))
        self.assertEqual(self.booster.get_head_to_head(
            "Arsenal", "Chelsea", league="eng.2")["n"], 0)
        self.assertEqual(len(self.booster.get_h2h(
            "Arsenal", "Chelsea", limit=1)["matches"]), 1)

    def test_h2h_empty_is_zero_not_fabricated(self):
        h2h = self.booster.get_h2h("Arsenal", "Chelsea")
        self.assertEqual(h2h["n"], 0)
        self.assertEqual(h2h["matches"], [])
        self.assertIsNone(h2h["home_gf"])
        self.assertEqual(h2h["goals"]["n"], 0)
        with self.assertRaises(ValueError):
            self.booster.get_h2h("Arsenal", "arsenal")

    def test_backend_shaped_input_aliases(self):
        # Shape kiểu snapshot/backend: fixture + camelCase + referee dict.
        inserted = self.booster.process_finished_match({
            "fixture": {"id": "espn:9", "date": "2026-10-01T19:00Z",
                        "home": {"name": "Sunderland"},
                        "away": {"name": "Hull City"},
                        "status": "STATUS_FULL_TIME"},
            "info": {"league": "eng.2", "referee": "Samuel Barrott",
                     "homeScore": 3, "awayScore": 2},
            "stats": {"home": {"yellow": 1, "red": 0, "fouls": 9,
                               "corners": 8},
                      "away": {"yellow": 4, "red": 0, "fouls": 13,
                               "corners": 3}}})
        self.assertTrue(inserted)
        ref = self.booster.get_referee_stats("Samuel Barrott")
        self.assertEqual((ref["avg_cards"], ref["avg_fouls"]), (5.0, 22.0))
        h2h = self.booster.get_h2h("Hull City", "Sunderland")
        self.assertEqual((h2h["home_gf"], h2h["away_gf"]), (2.0, 3.0))
        self.assertEqual(h2h["matches"][0]["match_id"], "espn:9")

    def test_validation_rejects_and_writes_nothing(self):
        bad_matches = [
            None,
            {**MATCH_1, "match_id": "x1", "home_goals": None},
            {**MATCH_1, "match_id": "x2", "away": "Arsenal"},
            {**MATCH_1, "match_id": "x3", "home_yellow": -1},
            {**MATCH_1, "match_id": "x4", "home_fouls": 1.5},
            {**MATCH_1, "match_id": "x5", "status": "STATUS_SCHEDULED"},
            {k: v for k, v in MATCH_1.items()
             if k not in ("match_id", "date")},
            {**MATCH_1, "match_id": "x6", "home": ""},
        ]
        for bad in bad_matches:
            with self.assertRaises(ValueError, msg=repr(bad)):
                self.booster.process_finished_match(copy.deepcopy(bad))
        self.assertIsNone(self.booster.get_referee_stats("Michael Oliver"))
        self.assertEqual(self.booster.get_h2h("Arsenal", "Chelsea")["n"], 0)

    def test_memory_db(self):
        with DataBooster(db_path=":memory:") as booster:
            self.assertTrue(booster.process_finished_match(
                copy.deepcopy(MATCH_1)))
            self.assertFalse(booster.process_finished_match(
                copy.deepcopy(MATCH_1)))
            self.assertEqual(
                booster.get_referee_stats("Michael Oliver")["n"], 1)


if __name__ == "__main__":
    unittest.main()
