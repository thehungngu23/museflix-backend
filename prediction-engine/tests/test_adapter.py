"""Test src/adapter.py (bản Sếp gửi 23:04 01/01/2027).

Chạy từ gốc muse-prediction-engine:
python3 -m unittest tests.test_adapter -v
"""
import copy
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.adapter import build_engine_inputs, detect_match_phase  # noqa: E402
from src.pipeline import MusePredictionPipeline  # noqa: E402

RAW_MATCH = {
    "status": "NS", "has_lineup": True,
    "league": {"avg_home_goals": 1.52, "avg_away_goals": 1.22},
    "home": {
        "season": {"gf": 1.75, "ga": 1.10, "xgf": 1.82, "xga": 1.05,
                   "cf": 5.8, "ca": 4.2, "ff": 11.5, "n": 22},
        "venue": {"gf": 2.00, "ga": 0.90, "xgf": 2.05, "xga": 0.92,
                  "cf": 6.4, "ca": 3.9, "ff": 11.2, "n": 11},
        "recent": {"gf": 1.80, "ga": 1.00, "xgf": 1.90, "xga": 0.95,
                   "cf": 6.2, "ca": 4.0, "ff": 12.4, "n": 5},
        "elo": 1640.0, "possession": 58.0, "ppda": 9.4,
        "att_shock": 0.0, "def_shock": 0.0,
        "xi_corner_boost": 0.75, "xi_card_risk": 0.60},
    "away": {
        "season": {"gf": 1.15, "ga": 1.55, "xgf": 1.10, "xga": 1.60,
                   "cf": 4.5, "ca": 5.3, "ff": 12.6, "n": 22},
        "venue": {"gf": 0.95, "ga": 1.75, "xgf": 0.92, "xga": 1.78,
                  "cf": 4.1, "ca": 5.7, "ff": 13.1, "n": 11},
        "recent": {"gf": 1.00, "ga": 1.60, "xgf": 1.05, "xga": 1.65,
                   "cf": 4.3, "ca": 5.5, "ff": 13.5, "n": 5},
        "elo": 1510.0, "possession": 42.0, "ppda": 12.1,
        "att_shock": 0.12, "def_shock": 0.10,
        "xi_corner_boost": 0.55, "xi_card_risk": 0.72},
    "referee": {"avg_cards": 4.4, "avg_fouls": 23.5, "n": 18},
    "weather": {"condition": "Mưa phùn", "windKmh": 17.0,
                "rainChance": 70},
    "market_lines": {"total_goals_line": 2.5, "goal_hdc_line": -0.75,
                     "total_corners_line": 9.5, "total_cards_line": 4.5},
}
RAW_ODDS = [
    {"market_group": "corners", "sub_type": "corners_ou", "period": "ft",
     "side": "over", "line": 9.5, "selection_name": "Tài Góc 9.5 Cả Trận",
     "odds": 1.88, "opposite_odds": [1.92, 1.0], "opening_odds": 1.95},
    {"market_group": "HDC", "sub_type": "HDC", "period": "FT",
     "side": "HOME", "line": -0.75,
     "selection_name": "Norwich chấp -0.75 Cả Trận",
     "odds": 1.92, "opposite_odds": [1.90]},  # thiếu opening -> None
    {"market_group": "CARDS", "sub_type": "CARDS_OU", "period": "FT",
     "side": "OVER", "line": 4.5, "selection_name": "Tài Thẻ 4.5 Cả Trận",
     "odds": 1.94, "opposite_odds": [1.86], "opening_odds": 1.96,
     "suspended": True},  # bị khóa -> loại
    {"odds": 1.90},  # thiếu khóa bắt buộc -> bỏ, không KeyError
]


class TestAdapter(unittest.TestCase):
    def test_detect_phase_four_states(self):
        self.assertEqual(detect_match_phase({"status": "NS"}), "EARLY")
        self.assertEqual(detect_match_phase(
            {"status": "NS", "has_lineup": True}), "LINEUP_CONFIRMED")
        self.assertEqual(detect_match_phase(
            {"status": "LIVE", "minute": 14}), "IN_PLAY")
        self.assertEqual(detect_match_phase({"status": "HT"}), "HALF_TIME")
        self.assertEqual(detect_match_phase(
            {"status": "LIVE", "minute": 45, "is_halftime": True}),
            "HALF_TIME")

    def test_weather_rain_wind_aliases(self):
        ctx, _, _ = build_engine_inputs(copy.deepcopy(RAW_MATCH), RAW_ODDS)
        self.assertTrue(ctx["weather"]["rain"])
        self.assertFalse(ctx["weather"]["heavy_rain"])
        self.assertEqual(ctx["weather"]["wind_kmh"], 17.0)
        self.assertTrue(ctx["weather"]["bad_weather"])

    def test_missing_fields_not_fabricated_zero_kept(self):
        ctx, _, _ = build_engine_inputs({"status": "NS"}, [])
        for side in ("home", "away"):
            for field in ("elo", "possession", "ppda", "att_shock",
                          "def_shock", "xi_corner_boost", "xi_card_risk"):
                self.assertNotIn(field, ctx[side])
        self.assertEqual(ctx["referee"], {})
        self.assertNotIn("importance", ctx)
        ctx2, _, _ = build_engine_inputs(copy.deepcopy(RAW_MATCH), RAW_ODDS)
        self.assertEqual(ctx2["home"]["att_shock"], 0.0)  # 0 thật giữ nguyên
        self.assertEqual(ctx2["home"]["elo"], 1640.0)

    def test_odds_normalized_suspended_and_opening_none(self):
        _, feed, suspended = build_engine_inputs(
            copy.deepcopy(RAW_MATCH), copy.deepcopy(RAW_ODDS))
        self.assertFalse(suspended)
        self.assertEqual(len(feed), 2)
        self.assertEqual(feed[0]["market_group"], "CORNERS")
        self.assertEqual(feed[0]["opposite_odds"], [1.92])
        self.assertEqual(feed[0]["opening_odds"], 1.95)
        self.assertIsNone(feed[1]["opening_odds"])

    def test_all_suspended_or_empty_feed_flag(self):
        _, feed, suspended = build_engine_inputs(
            copy.deepcopy(RAW_MATCH),
            [{"market_group": "OU", "side": "OVER",
              "selection_name": "Tài 2.5", "odds": 1.9,
              "suspended": True}])
        self.assertEqual(feed, [])
        self.assertTrue(suspended)
        _, _, suspended2 = build_engine_inputs(copy.deepcopy(RAW_MATCH), [])
        self.assertTrue(suspended2)

    def test_adapter_feeds_pipeline_and_swr(self):
        ctx, feed, suspended = build_engine_inputs(
            copy.deepcopy(RAW_MATCH), copy.deepcopy(RAW_ODDS))
        self.assertEqual(ctx["phase"], "LINEUP_CONFIRMED")
        pipe = MusePredictionPipeline(max_picks=2)
        res = pipe.run_match("norwich_lincoln", ctx, feed,
                             is_odds_suspended=suspended)
        self.assertEqual(len(res["top_picks"]), 2)
        self.assertEqual(res["engines_meta"]["total_candidates_evaluated"], 2)
        # Phút 14 khóa odds: adapter báo suspended, pipeline giữ kèo cũ.
        live_raw = {**copy.deepcopy(RAW_MATCH), "status": "LIVE",
                    "minute": 14, "home_score": 0, "away_score": 0}
        ctx2, feed2, susp2 = build_engine_inputs(live_raw, [])
        self.assertEqual(ctx2["phase"], "IN_PLAY")
        self.assertTrue(susp2)
        res2 = pipe.run_match("norwich_lincoln", ctx2, feed2,
                              is_odds_suspended=susp2)
        self.assertTrue(res2["odds_suspended"])
        self.assertEqual(res2["top_picks"], res["top_picks"])



class TestLeagueCodeString(unittest.TestCase):
    def test_league_code_string_not_crash(self):
        # Cron fixtures gắn league="eng.1" (chuỗi): adapter phải coi
        # như thiếu thông số giải, không AttributeError 422.
        raw = copy.deepcopy(RAW_MATCH)
        raw["league"] = "eng.1"
        raw["weather"] = "nắng"
        raw["referee"] = "Paul Tierney"
        ctx, feed, suspended = build_engine_inputs(raw, RAW_ODDS)
        self.assertEqual(ctx["league"]["home_goals"], 1.50)
        self.assertEqual(ctx["referee"], {"name": "Paul Tierney"})


if __name__ == "__main__":
    unittest.main()
