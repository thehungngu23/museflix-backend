"""Test MusePredictionPipeline (bản Sếp gửi 23:01 01/01/2027).

Ba cơ chế bảo vệ UX: SWR giữ kèo khi odds khóa, min_switch_delta chống
nhảy kèo, tự dọn kèo H1 phút 43+/HT. Chạy từ gốc muse-prediction-engine:
python3 -m unittest tests.test_pipeline -v
"""
import copy
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.pipeline import MusePredictionPipeline  # noqa: E402

BASE_CTX = {
    "phase": "LINEUP_CONFIRMED",
    "official_lineup": True,
    "league": {"home_goals": 1.52, "away_goals": 1.22,
               "home_corners": 5.4, "away_corners": 4.4, "crosses": 18.0,
               "shots_blocked": 3.3, "home_cards": 1.85, "away_cards": 2.05,
               "fouls": 11.0},
    "home": {
        "season": {"gf": 1.75, "ga": 1.10, "xgf": 1.82, "xga": 1.05,
                   "cf": 5.8, "ca": 4.2, "ff": 11.5, "n": 22},
        "venue": {"gf": 2.00, "ga": 0.90, "xgf": 2.05, "xga": 0.92,
                  "cf": 6.4, "ca": 3.9, "ff": 11.2, "n": 11},
        "recent": {"gf": 1.80, "ga": 1.00, "xgf": 1.90, "xga": 0.95,
                   "cf": 6.2, "ca": 4.0, "ff": 12.4, "n": 5},
        "elo": 1640.0, "possession": 58.0, "ppda": 9.4,
        "xi_corner_boost": 0.75, "xi_card_risk": 0.60},
    "away": {
        "season": {"gf": 1.15, "ga": 1.55, "xgf": 1.10, "xga": 1.60,
                   "cf": 4.5, "ca": 5.3, "ff": 12.6, "n": 22},
        "venue": {"gf": 0.95, "ga": 1.75, "xgf": 0.92, "xga": 1.78,
                  "cf": 4.1, "ca": 5.7, "ff": 13.1, "n": 11},
        "recent": {"gf": 1.00, "ga": 1.60, "xgf": 1.05, "xga": 1.65,
                   "cf": 4.3, "ca": 5.5, "ff": 13.5, "n": 5},
        "elo": 1510.0, "possession": 42.0, "ppda": 12.1,
        "xi_corner_boost": 0.55, "xi_card_risk": 0.72},
    "referee": {"avg_cards": 4.4, "avg_fouls": 23.5, "n": 18},
    "weather": {"rain": True, "wind_kmh": 17.0, "bad_weather": True},
    "market": {"total_goals_line": 2.5, "goal_hdc_line": -0.75,
               "total_corners_line": 9.5, "total_cards_line": 4.5},
}
ODDS = [
    {"market_group": "CORNERS", "sub_type": "CORNERS_OU", "period": "FT",
     "side": "OVER", "line": 9.5, "selection_name": "Tài Góc 9.5 Cả Trận",
     "odds": 1.88, "opposite_odds": [1.92], "opening_odds": 1.95},
    {"market_group": "HDC", "sub_type": "HDC", "period": "FT", "side": "HOME",
     "line": -0.75, "selection_name": "Norwich chấp -0.75 Cả Trận",
     "odds": 1.92, "opposite_odds": [1.90], "opening_odds": 2.00},
    {"market_group": "CARDS", "sub_type": "CARDS_OU", "period": "FT",
     "side": "OVER", "line": 4.5, "selection_name": "Tài Thẻ 4.5 Cả Trận",
     "odds": 1.94, "opposite_odds": [1.86], "opening_odds": 1.96},
]


class TestPipelineUX(unittest.TestCase):
    def test_demo_lineup_top_picks_from_three_engines(self):
        pipe = MusePredictionPipeline(max_picks=2)
        res = pipe.run_match("m1", copy.deepcopy(BASE_CTX), copy.deepcopy(ODDS))
        self.assertFalse(res["odds_suspended"])
        self.assertEqual(res["ui_status"]["status_label"], "Đã chốt đội hình")
        self.assertEqual(len(res["top_picks"]), 2)
        self.assertEqual(res["engines_meta"]["total_candidates_evaluated"], 3)
        for pick in res["top_picks"]:
            self.assertIn(pick["engine"], ("goals", "corners", "cards"))
            self.assertEqual(pick["source_phase"], "LINEUP_CONFIRMED")
            self.assertEqual(pick["alpha"], 0.45)  # alpha LINEUP lane D
            # Calibration kéo p thô về thị trường: p_cal giữa p_raw và implied.
            lo = min(pick["p_raw_model"], pick["implied_prob"])
            hi = max(pick["p_raw_model"], pick["implied_prob"])
            self.assertTrue(lo - 0.001 <= pick["p_calibrated"] <= hi + 0.001)
        # cf/ca ctx chung là góc, không được thành số thẻ: mu thẻ hợp lý.
        self.assertLess(res["engines_meta"]["cards"]["mu"]["total_ft"], 6.0)
        # Không hai kèo cùng market_group_period.
        keys = [(p["market_group"], p["period"]) for p in res["top_picks"]]
        self.assertEqual(len(keys), len(set(keys)))

    def test_swr_keeps_picks_when_odds_locked_minute14(self):
        pipe = MusePredictionPipeline(max_picks=2)
        first = pipe.run_match("m1", copy.deepcopy(BASE_CTX),
                               copy.deepcopy(ODDS))
        live = {**copy.deepcopy(BASE_CTX), "phase": "IN_PLAY",
                "live": {"minute": 14, "home_score": 0, "away_score": 0}}
        res = pipe.run_match("m1", live, odds_feed=None,
                             is_odds_suspended=True)
        self.assertTrue(res["odds_suspended"])
        self.assertTrue(res["ui_status"]["is_updating"])
        self.assertIn("Đang cập nhật", res["ui_status"]["status_label"])
        self.assertEqual([p["selection"] for p in res["top_picks"]],
                         [p["selection"] for p in first["top_picks"]])
        self.assertEqual(res["updated_at"], first["updated_at"])

    def test_swr_empty_feed_no_history_does_not_fabricate(self):
        pipe = MusePredictionPipeline()
        res = pipe.run_match("new", {"phase": "IN_PLAY",
                                     "live": {"minute": 14}},
                             odds_feed=[], is_odds_suspended=False)
        self.assertEqual(res["top_picks"], [])
        self.assertTrue(res["odds_suspended"])
        self.assertIn("không bịa kèo", res["ui_status"]["note"])

    def test_min_switch_delta_keeps_previous_unless_clearly_better(self):
        pipe = MusePredictionPipeline(min_switch_delta=4.5)
        prev = [{"selection": "cũ", "period": "FT", "confidence_score": 60.0}]
        close = [{"selection": "mới", "period": "FT",
                  "confidence_score": 64.4}]
        clear = [{"selection": "mới", "period": "FT",
                  "confidence_score": 64.5}]
        self.assertTrue(pipe._should_keep_previous_picks(prev, close,
                                                         "IN_PLAY"))
        self.assertFalse(pipe._should_keep_previous_picks(prev, clear,
                                                          "IN_PLAY"))
        # HALF_TIME luôn làm mới dù điểm sát nhau.
        self.assertFalse(pipe._should_keep_previous_picks(prev, close,
                                                          "HALF_TIME"))
        # Kèo cũ H1 khi đang đá: bắt buộc thay.
        prev_h1 = [{"selection": "h1", "period": "H1",
                    "confidence_score": 90.0}]
        self.assertFalse(pipe._should_keep_previous_picks(prev_h1, close,
                                                          "IN_PLAY"))

    def test_h1_picks_cleaned_at_minute43_and_half_time(self):
        # Lỗi 1 (Sếp chốt 23:23): không xóa kèo H1 trước khi có kèo
        # mới thay thế, khung không được trống lúc nghỉ giữa hiệp.
        pipe = MusePredictionPipeline(max_picks=2)
        h1_odds = [{"market_group": "OU", "sub_type": "OU", "period": "H1",
                    "side": "OVER", "line": 1.0,
                    "selection_name": "Tài 1.0 Hiệp 1", "odds": 1.86,
                    "opposite_odds": [2.02], "opening_odds": 1.90},
                   {"market_group": "HDC", "sub_type": "HDC", "period": "H1",
                    "side": "HOME", "line": -0.25,
                    "selection_name": "Norwich -0.25 Hiệp 1", "odds": 1.91,
                    "opposite_odds": [1.93], "opening_odds": 1.95}]
        ctx = {**copy.deepcopy(BASE_CTX), "phase": "IN_PLAY",
               "live": {"minute": 20, "home_score": 0, "away_score": 0}}
        first = pipe.run_match("m1", ctx, copy.deepcopy(h1_odds))
        self.assertTrue(first["top_picks"])
        self.assertTrue(all(p["period"] == "H1"
                            for p in first["top_picks"]))
        # Phút 44 odds khóa: giữ nguyên kèo H1 giữ khung, không rỗng.
        ctx44 = {**copy.deepcopy(BASE_CTX), "phase": "IN_PLAY",
                 "live": {"minute": 44, "home_score": 0, "away_score": 0}}
        res = pipe.run_match("m1", ctx44, odds_feed=None,
                             is_odds_suspended=True)
        self.assertEqual([p["selection"] for p in res["top_picks"]],
                         [p["selection"] for p in first["top_picks"]])
        self.assertTrue(res["h1_picks_settled"])
        self.assertIn("Đang chốt kèo Hiệp 2",
                      res["ui_status"]["status_label"])
        # HT odds vẫn khóa chờ lên kèo H2: vẫn giữ kèo H1 đã chốt,
        # nhãn đúng "Hết hiệp 1 — Đang chốt kèo Hiệp 2", không báo
        # "Chưa có kèo nào được tính".
        ht_locked = {**copy.deepcopy(BASE_CTX), "phase": "HALF_TIME",
                     "live": {"minute": 45, "home_score": 1,
                              "away_score": 0, "ht_home_score": 1,
                              "ht_away_score": 0}}
        res_locked = pipe.run_match("m1", ht_locked, odds_feed=None,
                                    is_odds_suspended=True)
        self.assertEqual(len(res_locked["top_picks"]),
                         len(first["top_picks"]))
        self.assertTrue(all(p["settled"]
                            for p in res_locked["top_picks"]))
        self.assertEqual(res_locked["ui_status"]["status_label"],
                         "Hết hiệp 1 — Đang chốt kèo Hiệp 2")
        self.assertNotIn("Chưa có kèo nào",
                         res_locked["ui_status"]["note"])
        # HT có odds FT: lúc này mới dọn H1, kèo mới FT thay thế.
        ht = {**copy.deepcopy(BASE_CTX), "phase": "HALF_TIME",
              "live": {"minute": 45, "home_score": 1, "away_score": 0,
                       "ht_home_score": 1, "ht_away_score": 0,
                       "h1_home_xg": 0.8, "h1_away_xg": 0.3}}
        res_ht = pipe.run_match("m1", ht, copy.deepcopy(ODDS))
        self.assertTrue(res_ht["top_picks"])
        self.assertTrue(all(p["period"] != "H1"
                            for p in res_ht["top_picks"]))
        self.assertEqual(res_ht["ui_status"]["status_label"],
                         "Kèo Hiệp 2 (HT)")

    def test_missing_opening_odds_not_faked_stable(self):
        # Đường chết _dict_to_candidate đã xóa 23:20; opening thiếu
        # được giữ None ở adapter và run_match không tự bịa odds ổn định.
        from src.adapter import build_engine_inputs
        _, odds, suspended = build_engine_inputs(
            {"status": "NS"}, [{"market_group": "CORNERS",
                                "sub_type": "CORNERS_OU", "period": "FT",
                                "side": "OVER", "line": 9.5,
                                "selection_name": "Tài Góc 9.5",
                                "odds": 1.88, "opposite_odds": [1.92]}])
        self.assertFalse(suspended)
        self.assertIsNone(odds[0]["opening_odds"])

    def test_no_phase_regression(self):
        pipe = MusePredictionPipeline(max_picks=2)
        ht = {**copy.deepcopy(BASE_CTX), "phase": "HALF_TIME",
              "live": {"minute": 45, "home_score": 1, "away_score": 0,
                       "ht_home_score": 1, "ht_away_score": 0}}
        pipe.run_match("m1", ht, copy.deepcopy(ODDS))
        back = pipe.run_match("m1", copy.deepcopy(BASE_CTX),
                              copy.deepcopy(ODDS))
        self.assertEqual(back["phase"], "HALF_TIME")
        self.assertIn("Không lùi pha", back["ui_status"]["note"])


if __name__ == "__main__":
    unittest.main()
