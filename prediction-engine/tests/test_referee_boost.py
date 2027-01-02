import json
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.adapter import build_engine_inputs
from src.collectors.data_booster import DataBooster
from src.collectors.pre_match_api import extract_referee, normalize_item
from src.pipeline import MusePredictionPipeline
from src.worker import build_payload


class FakeSupabase:
    status = "connected"

    def get_referee_stats(self, referee_key, league_key=None):
        if referee_key == "lewis smith":
            return {"name": "Lewis Smith", "league": "eng.1",
                    "season": "2026/27", "n": 2, "matches": 2,
                    "avg_cards": 4.0, "avg_yellow": 4.0,
                    "avg_red": 0.0, "avg_fouls": 16.0,
                    "source": "supabase referee_stats"}
        return None


class TestRefereeBoost(unittest.TestCase):
    def setUp(self):
        self.booster = DataBooster(":memory:", supabase=False)

    def test_seed_has_30_and_lewis_smith(self):
        path = os.path.join(os.path.dirname(__file__), "..", "data",
                            "referees.json")
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        self.assertEqual(len(data["referees"]), 30)
        stats = self.booster.lookup_referee_stats("Lewis Smith", "eng.1")
        self.assertEqual(stats["avg_cards"], 4.0)
        self.assertEqual(stats["avg_fouls"], 16.0)
        self.assertEqual(stats["n"], 2)

    def test_extract_espn_fotmob_365_shapes(self):
        self.assertEqual(extract_referee(
            {"officials": [{"fullName": "Lewis Smith"}]})["name"],
            "Lewis Smith")
        self.assertEqual(extract_referee(
            {"general": {"referee": "Lewis Smith"}})["name"],
            "Lewis Smith")
        self.assertEqual(extract_referee(
            {"supplement": {"general": {"referee": {
                "fullName": "Lewis Smith"}}}})["name"], "Lewis Smith")
        self.assertEqual(DataBooster.extract_referee_name(
            {"officials": [{"fullName": "Assistant", "role": "assistant"},
                           {"fullName": "Lewis Smith",
                            "role": "referee"}]}), "Lewis Smith")

    def test_boost_dict_and_match_context(self):
        ctx = {"league_slug": "eng.1",
               "officials": [{"fullName": "Lewis Smith"}]}
        self.booster.boost_context(ctx)
        self.assertEqual(ctx["referee"]["name"], "Lewis Smith")
        self.assertEqual(ctx["referee"]["avg_cards"], 4.0)
        self.assertEqual(ctx["referee"]["stats"]["avgCardPoints"], 4.0)

        item = {"fixture": {"id": "x", "home": {"name": "Brentford"},
                            "away": {"name": "Crystal Palace"}},
                "info": {"league": "eng.1",
                         "general": {"referee": "Lewis Smith"}},
                "odds": {"markets": []}}
        mctx = normalize_item(item)
        self.assertEqual(mctx.referee["name"], "Lewis Smith")
        self.booster.boost_context(mctx)
        self.assertEqual(mctx.referee["avg_cards"], 4.0)
        self.assertNotIn("referee_stats", mctx.inventory["missing"])

    def test_supabase_referee_stats_lookup(self):
        booster = DataBooster(":memory:", supabase=FakeSupabase())
        stats = booster.lookup_referee_stats("L. Smith", "eng.1")
        self.assertEqual(stats["name"], "Lewis Smith")
        self.assertEqual(stats["source"], "supabase referee_stats")

    def test_adapter_worker_pipeline_keep_referee(self):
        raw = {"league": "eng.1", "status": "LIVE", "minute": 30,
               "home": {"name": "Brentford"},
               "away": {"name": "Crystal Palace"},
               "officials": [{"fullName": "Lewis Smith"}]}
        ctx, _, _ = build_engine_inputs(raw, [])
        self.assertEqual(ctx["referee"]["name"], "Lewis Smith")

        payload = build_payload(
            {"web_match_id": "espn_eng_1_test", "home": "Brentford",
             "away": "Crystal Palace", "league": "eng.1",
             "kickoff": "2027-01-02T15:00:00Z",
             "match_data": dict(raw),
             "odds_data": [{"market_group": "CARDS", "side": "OVER",
                            "selection_name": "Tài 3.5", "odds": 1.9,
                            "period": "FT", "line": 3.5,
                            "opposite_odds": [1.9]}]}, "EARLY")
        self.assertEqual(payload["match_data"]["referee"]["avg_cards"], 4.0)

        pipe = MusePredictionPipeline(booster=self.booster)
        ctx["phase"] = "EARLY"
        ctx["live"] = {}
        result = pipe.run_match("espn_eng_1_test", ctx, odds_feed=[
            {"market_group": "CARDS_OU", "sub_type": "CARDS_OU",
             "period": "FT", "side": "OVER",
             "selection_name": "Tài 3.5 thẻ", "odds": 1.9,
             "line": 3.5, "opposite_odds": [1.9]}])
        self.assertNotIn("referee_stats", result["missing_fields"])
        self.assertEqual(result["data_quality"]["referee"]["name"],
                         "Lewis Smith")


if __name__ == "__main__":
    unittest.main()
